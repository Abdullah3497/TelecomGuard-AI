"""SHAP-based explainability for the selected churn model.

How SHAP works (viva summary)
-----------------------------
SHAP assigns each feature a Shapley value: its average marginal contribution to the
prediction over all possible orders in which features could be "added" to the model.
For one customer:   model output = base value + sum(SHAP values of every feature).
Positive values push towards churn, negative values push towards staying.

Which explainer?
  * Random Forest / Decision Tree / XGBoost -> shap.TreeExplainer  (exact, fast)
  * Logistic Regression                     -> shap.LinearExplainer (exact)
  * SVM (RBF)                               -> shap.KernelExplainer (model-agnostic, slow)

SHAP explains the model's RAW output on the *transformed* feature matrix
(scaled numbers + one-hot columns).  For logistic regression / XGBoost that output is
log-odds; for forests it is the raw probability.  The app shows the calibrated
probability next to it; calibration is a monotonic mapping so the ranking of
features does not change.  One-hot columns are mapped back to readable names such
as "Contract = Month-to-month".
"""
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import shap
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

from src import config
from src.inference import ModelBundle, load_bundle
from src.model_io import model_fingerprint
from src.preprocessing import original_feature_of, pretty_feature_name

CACHE_FILE = config.PREPROC_DIR / "shap_global.joblib"       # selected final model
KERNEL_ROWS = 100       # KernelExplainer (SVM) is slow, so fewer customers are explained


def cache_file(bundle: ModelBundle):
    """Each model has its own SHAP cache; the final model keeps the plain file name."""
    if bundle.name == bundle.decision_config["final_model"]:
        return CACHE_FILE
    return config.PREPROC_DIR / f"shap_global_{bundle.decision_config['slugs'][bundle.name]}.joblib"


def summary_plot_file(bundle: ModelBundle):
    return config.FIGURES_DIR / cache_file(bundle).name.replace("shap_global", "shap_summary").replace(".joblib", ".png")


class ChurnExplainer:
    """Wraps the right SHAP explainer for the selected pipeline."""

    def __init__(self, bundle: ModelBundle, background_raw: pd.DataFrame, n_background: int = 200):
        self.bundle = bundle
        self.prep = bundle.pipeline[:-1]          # feature engineering + scaler/encoder
        self.clf = bundle.pipeline[-1]
        self.feature_names = list(self.prep.get_feature_names_out())
        self.display_names = [pretty_feature_name(n) for n in self.feature_names]
        self.groups = [original_feature_of(n) for n in self.feature_names]

        bg = background_raw[config.RAW_FEATURES]
        bg = bg.sample(n=min(n_background, len(bg)), random_state=config.RANDOM_STATE)
        self.background_t = self.prep.transform(bg)

        clf = self.clf
        if isinstance(clf, (RandomForestClassifier, DecisionTreeClassifier, XGBClassifier)):
            self.explainer = shap.TreeExplainer(clf)
            self.kind = "tree"
        elif isinstance(clf, LogisticRegression):
            self.explainer = shap.LinearExplainer(clf, self.background_t)
            self.kind = "linear"
        elif isinstance(clf, SVC):
            small = shap.kmeans(self.background_t, 25)
            self.explainer = shap.KernelExplainer(lambda z: clf.predict_proba(z)[:, 1], small)
            self.kind = "kernel"
        else:
            raise TypeError(f"No SHAP explainer configured for {type(clf).__name__}")
        self.unit = "log-odds" if (self.kind == "linear" or isinstance(clf, XGBClassifier)) else "probability"

    # ------------------------------------------------------------ core
    def transform(self, X_raw: pd.DataFrame) -> np.ndarray:
        return self.prep.transform(X_raw[config.RAW_FEATURES])

    def model_output(self, Xt: np.ndarray) -> np.ndarray:
        """The quantity SHAP decomposes (log-odds or raw probability of churn)."""
        clf = self.clf
        if self.unit == "log-odds":
            return (clf.decision_function(Xt) if self.kind == "linear"
                    else clf.predict(Xt, output_margin=True))
        return clf.predict_proba(Xt)[:, 1]

    def shap_values(self, X_raw: pd.DataFrame):
        """Return (values [n, features], base_value) for the churn class."""
        Xt = self.transform(X_raw)
        if self.kind == "kernel":
            # slow, so many customers are split over the CPU cores; the seed makes the sampling repeatable
            def explain(chunk):
                np.random.seed(config.RANDOM_STATE)
                return self.explainer.shap_values(chunk, nsamples=200, silent=True)
            n_parts = max(1, len(Xt) // 5)
            vals = (explain(Xt) if n_parts == 1 else
                    np.vstack(joblib.Parallel(n_jobs=-1)(joblib.delayed(explain)(c) for c in np.array_split(Xt, n_parts))))
        elif self.kind == "tree":
            vals = self.explainer.shap_values(Xt, check_additivity=False)
        else:
            vals = self.explainer.shap_values(Xt)
        base = self.explainer.expected_value
        if isinstance(vals, list):                     # older shap: [class0, class1]
            vals, base = vals[1], np.atleast_1d(base)[1]
        elif np.ndim(vals) == 3:                       # newer shap: (n, features, classes)
            vals, base = vals[:, :, 1], np.atleast_1d(base)[1]
        else:
            base = float(np.atleast_1d(base)[0])
        return np.asarray(vals), float(base), Xt

    # ------------------------------------------------------- one customer
    def explain_customer(self, row_raw: pd.DataFrame) -> dict:
        """Per-feature contributions for a single customer (1-row DataFrame)."""
        vals, base, Xt = self.shap_values(row_raw)
        out = float(self.model_output(Xt)[0])
        # A one-hot column that is 0 means the customer does NOT have that category, so say so: "Contract: not Two year"
        labels = [d.replace(" = ", ": not ", 1) if " = " in d and v < 0.5 else d
                  for d, v in zip(self.display_names, Xt[0])]
        df = pd.DataFrame({
            "feature": labels,
            "group": self.groups,
            "value": Xt[0],
            "shap": vals[0],
        })
        df["abs"] = df["shap"].abs()
        df = df.sort_values("abs", ascending=False).drop(columns="abs").reset_index(drop=True)
        # SHAP values add up, so the one-hot columns of an attribute can be summed: one line per attribute,
        # labelled with the value the customer really has.
        raw = row_raw.iloc[0]
        by_attr = df.groupby("group", sort=False)["shap"].sum()
        grouped = pd.DataFrame({
            "feature": [f"{g} = {raw[g]}" if g in config.CATEGORICAL_FEATURES else pretty_feature_name(g) for g in by_attr.index],
            "group": by_attr.index, "shap": by_attr.to_numpy()})
        grouped = grouped.sort_values("shap", key=np.abs, ascending=False).reset_index(drop=True)
        return {"table": df, "grouped": grouped, "base_value": base, "model_output": out, "unit": self.unit,
                "additivity_error": float(abs(base + vals[0].sum() - out))}

    def group_contributions(self, explanation: dict) -> dict:
        """Sum SHAP values of one-hot columns back to each original feature."""
        t = explanation["table"]
        groups = t.groupby("group")["shap"].sum()
        # engineered count feature belongs with the add-on services as a whole
        return groups.to_dict()

    # ----------------------------------------------------------- global
    def global_importance(self, vals: np.ndarray) -> pd.DataFrame:
        """Mean |SHAP| per transformed feature and per original feature."""
        per_col = pd.DataFrame({"feature": self.display_names, "group": self.groups,
                                "mean_abs_shap": np.abs(vals).mean(axis=0)})
        per_group = (per_col.groupby("group")["mean_abs_shap"].sum()
                     .sort_values(ascending=False).reset_index())
        # |sum| per group is more faithful than sum of |.|: recompute from raw values
        gv = pd.DataFrame(vals, columns=self.groups).T.groupby(level=0).sum().T
        per_group["mean_abs_shap"] = per_group["group"].map(gv.abs().mean())
        per_group = per_group.sort_values("mean_abs_shap", ascending=False).reset_index(drop=True)
        return per_col.sort_values("mean_abs_shap", ascending=False).reset_index(drop=True), per_group


# ----------------------------------------------------------------- caching
def build_global_cache(bundle: ModelBundle = None, max_rows: int = 1000) -> dict:
    """Compute SHAP values for a sample of TEST customers and cache them to disk."""
    from src.data_loader import load_clean
    bundle = bundle or load_bundle()
    df = load_clean()
    split = pd.read_csv(config.SPLIT_FILE)
    train_ids = set(split.loc[split["split"] == "train", config.ID_COL])
    test_df = df[~df[config.ID_COL].isin(train_ids)]
    train_df = df[df[config.ID_COL].isin(train_ids)]
    expl = ChurnExplainer(bundle, train_df)
    if expl.kind == "kernel":
        max_rows = min(max_rows, KERNEL_ROWS)
    sample = test_df.sample(n=min(max_rows, len(test_df)), random_state=config.RANDOM_STATE)
    vals, base, Xt = expl.shap_values(sample)
    cache = {"values": vals, "base": base, "Xt": Xt, "ids": sample[config.ID_COL].tolist(),
             "feature_names": expl.feature_names, "display_names": expl.display_names,
             "groups": expl.groups, "unit": expl.unit, "model": bundle.name,
             "fingerprint": model_fingerprint(bundle.decision_config["slugs"][bundle.name]),
             "additivity_max_error": float(np.abs(base + vals.sum(axis=1) - expl.model_output(Xt)).max())}
    joblib.dump(cache, cache_file(bundle))
    make_summary_plot(cache, summary_plot_file(bundle))
    return cache


def load_global_cache(bundle: ModelBundle = None) -> dict:
    """Load the cached SHAP values; rebuild them if missing or computed from an older model file."""
    bundle = bundle or load_bundle()
    path = cache_file(bundle)
    if path.exists():
        c = joblib.load(path)
        if c.get("fingerprint") == model_fingerprint(bundle.decision_config["slugs"][bundle.name]):
            return c
    return build_global_cache(bundle)


def make_summary_plot(cache: dict, path=None, max_display: int = 15):
    """Real SHAP beeswarm summary plot (matplotlib) saved to reports/figures."""
    path = path or (config.FIGURES_DIR / "shap_summary.png")
    fig = plt.figure(figsize=(9, 6.5))
    shap.summary_plot(cache["values"], cache["Xt"], feature_names=cache["display_names"],
                      max_display=max_display, show=False, plot_size=None)
    plt.title(f"SHAP summary plot ({cache['model']}) - impact on churn ({cache['unit']})")
    plt.xlabel("SHAP value (positive = pushes towards churn)")
    fig.savefig(path, dpi=140, bbox_inches="tight")
    plt.close("all")
    return path


def global_effect_summary(cache: dict) -> dict:
    """Plain-language, data-driven description of how key variables move the prediction."""
    vals = cache["values"]
    Xt = cache["Xt"]
    names = cache["feature_names"]
    idx = {n: i for i, n in enumerate(names)}
    lines = {}

    def num_effect(col, label, unit_txt):
        i = idx[col]
        r = np.corrcoef(Xt[:, i], vals[:, i])[0, 1]
        direction = "higher" if r > 0 else "lower"
        lines[col] = (f"{label}: higher values push predictions towards "
                      f"{'churn' if r > 0 else 'staying'} (correlation between value and SHAP = {r:+.2f}); "
                      f"on average this feature moves the output by {np.abs(vals[:, i]).mean():.3f} {unit_txt}.")

    for col, label in (("tenure", "Tenure"), ("MonthlyCharges", "Monthly charges"),
                       ("TotalCharges", "Total charges"), ("n_addon_services", "Number of add-on services")):
        if col in idx:
            num_effect(col, label, cache["unit"])

    for col in ("Contract", "InternetService", "PaymentMethod"):
        parts = []
        for n in names:
            if n.startswith(col + "_"):
                i = idx[n]
                active = Xt[:, i] > 0.5
                if active.sum() >= 5:
                    parts.append((n[len(col) + 1:], float(vals[active, i].mean())))
        parts.sort(key=lambda t: -t[1])
        lines[col] = f"{col}: " + "; ".join(f"{lab} {v:+.3f}" for lab, v in parts) + \
                     f" (mean SHAP when the category applies, {cache['unit']})."
    return lines


# ----------------------------------------------------------- plotly figures
def waterfall_figure(explanation: dict, top_n: int = 10) -> go.Figure:
    """Waterfall: base value -> top contributions -> model output."""
    t = explanation["grouped"]
    top = t.head(top_n)
    rest = t.iloc[top_n:]["shap"].sum()
    labels = [f"{r.feature}" for r in top.itertuples()]
    values = top["shap"].tolist()
    if len(t) > top_n:
        labels.append(f"Other {len(t) - top_n} features")
        values.append(float(rest))
    unit = explanation["unit"]
    fig = go.Figure(go.Waterfall(
        orientation="h",
        measure=["relative"] * len(values) + ["total"],
        y=labels + ["Model output"],
        x=values + [explanation["model_output"] - explanation["base_value"]],
        base=explanation["base_value"],
        increasing={"marker": {"color": config.COLOR_CHURNED}},
        decreasing={"marker": {"color": config.COLOR_RETAINED}},
        totals={"marker": {"color": "#666666"}},
        connector={"line": {"color": "#c2c2c2", "width": 1}},
        text=[f"{v:+.3f}" for v in values] + [f"{explanation['model_output']:.3f}"],
        textposition="outside", cliponaxis=False,
    ))
    path = np.cumsum([explanation["base_value"], *values])
    pad = 0.18 * max(path.max() - path.min(), 1e-6)
    fig.update_xaxes(range=[path.min() - pad, path.max() + pad])       # room for the value labels
    fig.update_yaxes(autorange="reversed")
    fig.update_layout(
        title=f"Individual explanation: base value {explanation['base_value']:.3f} "
              f"-> model output {explanation['model_output']:.3f} ({unit})",
        xaxis_title=f"{unit} (orange = churn, blue = stay)",
        yaxis_title="Feature", showlegend=False, height=470,
        margin=dict(l=10, r=30, t=60, b=40))
    return fig


def importance_figure(per_group: pd.DataFrame, top_n: int = 12) -> go.Figure:
    d = per_group.head(top_n).iloc[::-1]
    fig = go.Figure(go.Bar(x=d["mean_abs_shap"], y=d["group"], orientation="h",
                           marker_color=config.COLOR_RETAINED,
                           hovertemplate="%{y}: %{x:.4f}<extra></extra>"))
    fig.update_layout(title="Global feature importance (mean |SHAP|)",
                      xaxis_title="Mean |SHAP value| (one-hot columns summed per original feature)", yaxis_title="Feature",
                      height=430, margin=dict(l=10, r=20, t=60, b=40))
    return fig


if __name__ == "__main__":
    import sys
    names = sys.argv[1:] or list(load_bundle().decision_config["slugs"])   # default: all five models
    for name in names:
        c = build_global_cache(load_bundle(name))
        print("model:", c["model"], "| rows:", len(c["ids"]), "| max additivity error:", c["additivity_max_error"])
    c = load_global_cache()
    print("model:", c["model"], "| rows:", len(c["ids"]), "| max additivity error:", c["additivity_max_error"])
    for k, v in global_effect_summary(c).items():
        print("-", v)
