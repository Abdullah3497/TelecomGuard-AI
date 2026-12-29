"""Prediction reliability: "should we trust THIS prediction?"      Run with:  python -m src.reliability

Three independent checks (none of them changes the model's prediction):

1. CONFORMAL PREDICTION (Vovk et al., 2005; Angelopoulos & Bates, 2023)
   For each possible label (stay / churn) we ask: "how unusual would this customer be among past
   customers who really had that label?"  The answer is a p-value; labels with p-value > alpha stay in the
   prediction set.   {churn} or {stay} = confident,  {stay, churn} = uncertain,  {} = fits neither.
   It is label-conditional (Mondrian), so the target coverage applies to churners and stayers separately -
   important because only 26.5% of customers churn.
   The past scores are the OUT-OF-FOLD training predictions, so the test set is not used to build it.
   (Out-of-fold scores + a model refitted on all training rows make the guarantee approximate, so
   coverage is measured on the untouched test set rather than assumed.)

2. UNUSUAL INPUT (k-nearest-neighbour distance)
   Mean distance to the 10 most similar training customers. Above the 99th percentile of the
   training customers' own distances = the model has seen hardly anyone like this customer.

3. MODEL AGREEMENT
   How many of the five trained models give the same churn flag.
"""
import json

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.neighbors import NearestNeighbors

from src import config
from src.model_io import load_model, model_fingerprint

ARTEFACT = config.PREPROC_DIR / "reliability.joblib"
REPORT = config.REPORTS_DIR / "reliability_evaluation.json"
K_NEIGHBOURS = 10
UNUSUAL_PERCENTILE = 99
DEFAULT_CONFIDENCE = 0.90
CONFIDENCE_LEVELS = [0.80, 0.90, 0.95]
MIN_AGREEMENT = 4            # of 5 models
LABELS = {0: "Stay", 1: "Churn"}


# ------------------------------------------------------------ 1. conformal
def conformal_p_values(raw_proba, oof_raw, y_train) -> np.ndarray:
    """p-values [n, 2] for the labels (0 = stay, 1 = churn).

    Nonconformity of label y = 1 - P(y).  p-value = share of past customers WITH THAT LABEL whose
    nonconformity was at least as large (the +1 terms are the standard finite-sample correction).
    """
    raw_proba, oof_raw, y_train = map(np.asarray, (raw_proba, oof_raw, y_train))
    out = np.empty((len(raw_proba), 2))
    for label in (0, 1):
        past = oof_raw[y_train == label]
        past_score = np.sort(past if label == 0 else 1 - past)
        score = raw_proba if label == 0 else 1 - raw_proba
        n_at_least = len(past_score) - np.searchsorted(past_score, score, side="left")
        out[:, label] = (n_at_least + 1) / (len(past_score) + 1)
    return out


def set_name(in_stay: bool, in_churn: bool) -> str:
    return {(True, False): "Stay", (False, True): "Churn",
            (True, True): "Uncertain", (False, False): "Neither"}[(bool(in_stay), bool(in_churn))]


# ------------------------------------------------------ 2. unusual inputs
def mean_neighbour_distance(nn: NearestNeighbors, Xt) -> np.ndarray:
    return nn.kneighbors(Xt)[0].mean(axis=1)


# ------------------------------------------------------------- verdict
def verdict(conformal: str, flag: int, agreement: int, unusual: bool) -> str:
    """High = every check supports the prediction, Low = unusual input or two failed checks."""
    confident = conformal == LABELS[int(flag)]
    agrees = agreement >= MIN_AGREEMENT
    if unusual or (not confident and not agrees):
        return "Low"
    return "High" if confident and agrees else "Moderate"


class ReliabilityChecker:
    """Holds what the three checks need: out-of-fold scores, training neighbours, all five models."""

    def __init__(self, artefact: dict, models: dict, calibrators: dict, thresholds: dict):
        self.a, self.models, self.calibrators, self.thresholds = artefact, models, calibrators, thresholds

    def assess(self, X: pd.DataFrame, model_name: str, threshold: float = None,
               confidence: float = DEFAULT_CONFIDENCE) -> pd.DataFrame:
        """One row of reliability results per customer in X."""
        X = X[config.RAW_FEATURES]
        thresholds = {**self.thresholds}
        if threshold is not None:
            thresholds[model_name] = threshold
        raw = {n: m.predict_proba(X)[:, 1] for n, m in self.models.items()}
        proba = {n: self.calibrators[n].predict(r) for n, r in raw.items()}
        flags = pd.DataFrame({n: (proba[n] >= thresholds[n]).astype(int) for n in self.models})
        flag = flags[model_name].to_numpy()
        agreement = flags.eq(flag, axis=0).sum(axis=1).to_numpy()

        p = conformal_p_values(raw[model_name], self.a["oof_raw"][model_name], self.a["y_train"])
        alpha = 1 - confidence
        sets = [set_name(a > alpha, b > alpha) for a, b in p]

        dist = mean_neighbour_distance(self.a["nn"], self.a["prep"].transform(X))
        unusual = dist > self.a["distance_limit"]
        out = pd.DataFrame({"probability": proba[model_name], "flag": flag, "p_stay": p[:, 0], "p_churn": p[:, 1],
                            "conformal": sets, "agreement": agreement, "distance": dist, "unusual": unusual})
        out["reliability"] = [verdict(s, f, g, u) for s, f, g, u in zip(sets, flag, agreement, unusual)]
        for n in self.models:
            out[f"p[{n}]"] = proba[n]
            out[f"flag[{n}]"] = flags[n]
        return out

    def similar_customers(self, X: pd.DataFrame) -> pd.DataFrame:
        """The nearest training customers of ONE customer, with their real outcomes."""
        dist, idx = self.a["nn"].kneighbors(self.a["prep"].transform(X[config.RAW_FEATURES]))
        near = self.a["train_ids"].iloc[idx[0]].reset_index(drop=True)
        near["distance"] = dist[0]
        return near


# --------------------------------------------------------- build + load
def _config() -> dict:
    return json.loads((config.PREPROC_DIR / "decision_config.json").read_text())


def _train_test():
    from src.data_loader import load_clean
    from src.preprocessing import split_data
    df = load_clean()
    X_train, X_test, y_train, y_test = split_data(df)
    return df, X_train, X_test, y_train, y_test


def build(oof_raw: dict = None) -> dict:
    """Create the artefact from TRAINING rows only. train.py passes its out-of-fold scores to save time."""
    cfg = _config()
    df, X_train, _, y_train, _ = _train_test()
    if oof_raw is None:
        cv = StratifiedKFold(n_splits=config.CV_FOLDS, shuffle=True, random_state=config.RANDOM_STATE)
        oof_raw = {n: cross_val_predict(clone(load_model(s)), X_train, y_train, cv=cv, method="predict_proba",
                                        n_jobs=-1)[:, 1] for n, s in cfg["slugs"].items()}
    prep = joblib.load(config.PREPROC_DIR / "preprocessor.joblib")
    nn = NearestNeighbors(n_neighbors=K_NEIGHBOURS).fit(prep.transform(X_train))
    # kneighbors() without data excludes each customer itself, so distances are comparable to new customers'
    own = nn.kneighbors()[0].mean(axis=1)
    artefact = {"oof_raw": oof_raw, "y_train": y_train.to_numpy(), "prep": prep, "nn": nn,
                "train_ids": df.loc[X_train.index, [config.ID_COL, "tenure", "Contract", "InternetService",
                                                    "MonthlyCharges", config.TARGET]].reset_index(drop=True),
                "distance_limit": float(np.percentile(own, UNUSUAL_PERCENTILE)),
                "distance_typical": float(np.median(own)),
                "fingerprint": {n: model_fingerprint(s) for n, s in cfg["slugs"].items()}}
    joblib.dump(artefact, ARTEFACT)
    return artefact


def load_checker() -> ReliabilityChecker:
    """Load the artefact; rebuild it if it is missing or belongs to older model files."""
    cfg = _config()
    current = {n: model_fingerprint(s) for n, s in cfg["slugs"].items()}
    artefact = joblib.load(ARTEFACT) if ARTEFACT.exists() else None
    if artefact is None or artefact["fingerprint"] != current:
        artefact = build()
    return ReliabilityChecker(artefact, {n: load_model(s) for n, s in cfg["slugs"].items()},
                              joblib.load(config.PREPROC_DIR / "calibrators.joblib"), cfg["all_thresholds"])


# ----------------------------------------------------------- evaluation
def unusual_examples(X_test: pd.DataFrame, seed: int = config.RANDOM_STATE) -> dict:
    """Artificial inputs that SHOULD be recognised as unusual (used for evaluation only, never for training)."""
    rng = np.random.default_rng(seed)
    extreme = X_test.copy()
    extreme["tenure"] = rng.integers(90, 121, len(extreme))
    extreme["MonthlyCharges"] = rng.uniform(150, 300, len(extreme)).round(2)
    extreme["TotalCharges"] = (extreme["tenure"] * extreme["MonthlyCharges"]).round(2)
    shuffled = X_test.copy()                       # real values, unrealistic combinations
    for c in shuffled.columns:
        shuffled[c] = rng.permutation(shuffled[c].to_numpy())
    return {"extreme_values": extreme, "shuffled_attributes": shuffled}


def evaluate() -> dict:
    """Is the reliability information useful?  Measured on the held-out test set."""
    checker, cfg = load_checker(), _config()
    _, _, X_test, _, y_test = _train_test()
    y = y_test.to_numpy()
    res = {"n_test": len(y), "final_model": cfg["final_model"], "conformal": {}, "verdict": {}, "agreement": []}
    for name in checker.models:
        rows = []
        for conf in CONFIDENCE_LEVELS:
            r = checker.assess(X_test, name, confidence=conf)
            covered = np.where(y == 1, r["p_churn"], r["p_stay"]) > 1 - conf
            single = r["conformal"].isin(["Stay", "Churn"]).to_numpy()
            pred = (r["conformal"] == "Churn").to_numpy().astype(int)
            rows.append({"confidence": conf, "coverage": covered.mean(),
                         "coverage_churners": covered[y == 1].mean(), "coverage_stayers": covered[y == 0].mean(),
                         "share_confident": single.mean(),
                         "accuracy_when_confident": accuracy_score(y[single], pred[single]) if single.any() else None,
                         "model_accuracy_when_not_confident":
                             accuracy_score(y[~single], r["flag"][~single]) if (~single).any() else None})
        res["conformal"][name] = rows
        r = checker.assess(X_test, name)
        ok = r["flag"].to_numpy() == y
        res["verdict"][name] = [{"reliability": v, "customers": int((r["reliability"] == v).sum()),
                                 "accuracy": float(ok[r["reliability"] == v].mean()) if (r["reliability"] == v).any() else None}
                                for v in ("High", "Moderate", "Low")] + [
                                {"reliability": "All", "customers": len(y), "accuracy": float(ok.mean())}]
        if name == cfg["final_model"]:
            for k in sorted(r["agreement"].unique()):
                m = (r["agreement"] == k).to_numpy()
                res["agreement"].append({"models_agreeing": int(k), "customers": int(m.sum()), "accuracy": float(ok[m].mean())})
            normal = r["distance"].to_numpy()
    limit = checker.a["distance_limit"]
    res["unusual_input"] = {"false_alarm_rate_on_real_test_customers": float((normal > limit).mean())}
    for label, X in unusual_examples(X_test).items():
        d = mean_neighbour_distance(checker.a["nn"], checker.a["prep"].transform(X))
        res["unusual_input"][label] = {"detected": float((d > limit).mean()),
                                       "roc_auc_vs_real": float(roc_auc_score(np.r_[np.zeros(len(normal)), np.ones(len(d))],
                                                                              np.r_[normal, d]))}
    REPORT.write_text(json.dumps(res, indent=2))
    return res


if __name__ == "__main__":
    build()
    print(json.dumps(evaluate(), indent=2))
