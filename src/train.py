"""Train, tune, compare and save all models.   Run with:  python -m src.train

Workflow (the test set is touched exactly once, at the very end):
  1. Stratified 80/20 split with a fixed seed.
  2. For each of 5 algorithms: GridSearchCV (5-fold, stratified) on TRAIN only.
     Class weighting (none vs balanced) is one of the searched settings, and is
     also compared explicitly with and without threshold tuning.
  3. Out-of-fold (OOF) predictions on TRAIN -> Platt calibration + F1-optimal
     decision threshold per model.  Models are ranked on these OOF scores.
  4. The selected model is the one with the best balance of recall, precision,
     F1 and ROC-AUC on the cross-validated (OOF) results - never accuracy alone.
  5. All models are finally evaluated once on the untouched test set.
"""
import json
import time
import warnings

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_val_predict
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

from src import config, data_loader, eda
from src import evaluate as ev
from src.calibration import PlattCalibrator, expected_calibration_error
from src.counterfactual import compute_training_stats
from src.preprocessing import build_pipeline, save_split_ids, split_data
from sklearn.metrics import brier_score_loss

warnings.filterwarnings("ignore")

SLUG = {"Logistic Regression": "logistic_regression", "Decision Tree": "decision_tree",
        "Random Forest": "random_forest", "SVM": "svm", "XGBoost": "xgboost"}


def model_specs(pos_weight: float) -> dict:
    """The five algorithms with their (small, explainable) search grids.

    weight_param is the setting that handles class imbalance for that algorithm;
    its 'off' value is the first entry of the list.
    """
    rs = config.RANDOM_STATE
    return {
        "Logistic Regression": dict(
            estimator=LogisticRegression(max_iter=3000, random_state=rs),
            grid={"clf__C": [0.01, 0.1, 1, 10], "clf__class_weight": [None, "balanced"]},
            weight_param="clf__class_weight"),
        "Decision Tree": dict(
            estimator=DecisionTreeClassifier(random_state=rs),
            grid={"clf__max_depth": [3, 5, 7, 10], "clf__min_samples_leaf": [5, 20, 50],
                  "clf__class_weight": [None, "balanced"]},
            weight_param="clf__class_weight"),
        "Random Forest": dict(
            estimator=RandomForestClassifier(n_estimators=300, random_state=rs, n_jobs=1),
            grid={"clf__max_depth": [6, 10, None], "clf__min_samples_leaf": [3, 10],
                  "clf__class_weight": [None, "balanced_subsample"]},
            weight_param="clf__class_weight"),
        "SVM": dict(
            estimator=SVC(kernel="rbf", probability=False, random_state=rs),
            grid={"clf__C": [0.5, 1, 3], "clf__gamma": ["scale", 0.01],
                  "clf__class_weight": [None, "balanced"]},
            weight_param="clf__class_weight"),
        "XGBoost": dict(
            estimator=XGBClassifier(n_estimators=300, learning_rate=0.05, subsample=0.8,
                                    eval_metric="logloss", tree_method="hist",
                                    random_state=rs, n_jobs=1),
            grid={"clf__max_depth": [2, 3, 4], "clf__min_child_weight": [1, 5],
                  "clf__scale_pos_weight": [1.0, round(pos_weight, 3)]},
            weight_param="clf__scale_pos_weight"),
    }


def _is_weighted(value) -> bool:
    return value not in (None, 1.0, 1)


def _best_params_for(cv_results: pd.DataFrame, weight_param: str, weighted: bool) -> dict:
    """Best-ROC-AUC parameter set among those with / without class weighting."""
    # read the original params dict (the param_* columns turn None into NaN)
    mask = cv_results["params"].apply(lambda p: _is_weighted(p[weight_param]) == weighted)
    sub = cv_results[mask]
    row = sub.loc[sub["mean_test_roc_auc"].idxmax()]
    return dict(row["params"]), float(row["mean_test_roc_auc"])


def _oof_proba(pipe, X, y, cv):
    """Out-of-fold P(churn) for every training customer."""
    p = clone(pipe)
    if "probability" in p.get_params().get("clf", p).get_params():
        p.set_params(clf__probability=True)
    return cross_val_predict(p, X, y, cv=cv, method="predict_proba", n_jobs=-1)[:, 1]


def risk_thresholds(oof_cal: np.ndarray, y: np.ndarray, t_decision: float) -> dict:
    """Risk-band cut-offs on the calibrated probability scale.

    base rate = observed churn rate of the training data.
    Low    : p <  LOW_BAND_RELATIVE_RISK  x base rate
    High   : p >= HIGH_BAND_RELATIVE_RISK x base rate
    Medium : in between.
    These are policy choices anchored to the base rate (documented in the README);
    they are later *checked* on the untouched test set, which is evidence, not proof.
    """
    base = float(np.mean(y))
    t_low = round(config.LOW_BAND_RELATIVE_RISK * base, 3)
    t_high = round(config.HIGH_BAND_RELATIVE_RISK * base, 3)
    return {"t_low": t_low, "t_high": t_high, "base_rate": base}


def assign_band(p, t_low, t_high):
    p = np.asarray(p)
    return np.where(p >= t_high, "High Risk", np.where(p >= t_low, "Medium Risk", "Low Risk"))


def main():
    t0 = time.time()
    for d in (config.MODELS_DIR, config.PREPROC_DIR, config.FIGURES_DIR):
        d.mkdir(parents=True, exist_ok=True)

    print("1/6  Loading + cleaning dataset ...")
    raw = data_loader.load_raw()
    df = data_loader.build_clean_dataset(save=True)
    assert len(df) == len(raw) == 7043, "unexpected row count"
    X_train, X_test, y_train, y_test = split_data(df)
    save_split_ids(df, X_train, X_test)
    print(f"     train={len(X_train)}  test={len(X_test)}  churn rate train={y_train.mean():.3f} test={y_test.mean():.3f}")

    print("2/6  EDA figures ...")
    eda.run_eda(df)

    cv = StratifiedKFold(n_splits=config.CV_FOLDS, shuffle=True, random_state=config.RANDOM_STATE)
    pos_weight = float((y_train == 0).sum() / (y_train == 1).sum())
    specs = model_specs(pos_weight)
    scoring = {"roc_auc": "roc_auc", "f1": "f1", "recall": "recall", "precision": "precision"}

    results, imb_rows, best_params, cv_rows = {}, [], {}, []
    print("3/6  Tuning models with 5-fold CV on the training set ...")
    for name, spec in specs.items():
        ts = time.time()
        gs = GridSearchCV(build_pipeline(spec["estimator"]), spec["grid"], scoring=scoring,
                          refit="roc_auc", cv=cv, n_jobs=-1)
        gs.fit(X_train, y_train)
        cvr = pd.DataFrame(gs.cv_results_)
        cvr.insert(0, "Model", name)
        cv_rows.append(cvr[["Model", "params", "mean_test_roc_auc", "mean_test_f1",
                            "mean_test_recall", "mean_test_precision"]])

        # compare "no weighting" vs "class weighting", each with its best other settings
        options = {}
        for weighted in (False, True):
            params, auc = _best_params_for(cvr, spec["weight_param"], weighted)
            pipe = build_pipeline(clone(spec["estimator"])).set_params(**params)
            oof = _oof_proba(pipe, X_train, y_train, cv)
            f1_default = ev.compute_metrics(y_train, oof, 0.5)
            t_best = ev.best_f1_threshold(y_train, oof)
            f1_tuned = ev.compute_metrics(y_train, oof, t_best)
            label = "class weighting" if weighted else "no weighting"
            imb_rows.append({"Model": name, "Imbalance strategy": label, "CV ROC_AUC": auc,
                             "F1 @0.5": f1_default["F1"], "Recall @0.5": f1_default["Recall"],
                             "Precision @0.5": f1_default["Precision"],
                             "Tuned threshold": t_best, "F1 @tuned": f1_tuned["F1"],
                             "Recall @tuned": f1_tuned["Recall"], "Precision @tuned": f1_tuned["Precision"]})
            options[weighted] = (params, auc, oof, pipe)
        # keep the option with the better cross-validated ROC-AUC
        chosen_weighted = options[True][1] > options[False][1]
        params, auc, oof, pipe = options[chosen_weighted]
        best_params[name] = {k.replace("clf__", ""): v for k, v in params.items()}
        best_params[name]["_imbalance_strategy"] = "class weighting" if chosen_weighted else "no weighting"
        results[name] = {"pipe": pipe, "oof_raw": oof, "cv_auc": auc}
        print(f"     {name:<20s} CV AUC={auc:.4f}  "
              f"[{'weighted' if chosen_weighted else 'unweighted'}]  ({time.time() - ts:.0f}s)")

    print("4/6  Calibrating, tuning thresholds, fitting final models ...")
    calibrators, thresholds, oof_rows, test_rows = {}, {}, [], []
    test_proba_cal, test_proba_raw, test_aucs = {}, {}, {}
    y_tr, y_te = y_train.to_numpy(), y_test.to_numpy()
    for name, r in results.items():
        pipe = r["pipe"]
        if "probability" in pipe.named_steps["clf"].get_params():
            pipe.set_params(clf__probability=True)
        # calibration + threshold are learned from OOF *training* predictions only
        cal = PlattCalibrator().fit(r["oof_raw"], y_tr)
        oof_cal = cal.predict(r["oof_raw"])
        t = ev.best_f1_threshold(y_tr, oof_cal)
        calibrators[name], thresholds[name] = cal, t
        oof_m = ev.compute_metrics(y_tr, oof_cal, t)
        oof_rows.append({"Model": name, **oof_m,
                         "Balance score": np.mean([oof_m["Recall"], oof_m["Precision"], oof_m["F1"], oof_m["ROC_AUC"]])})
        pipe.fit(X_train, y_train)
        joblib.dump(pipe, config.MODELS_DIR / f"{SLUG[name]}.joblib")
        # ---- test set: first and only use ----
        raw_te = pipe.predict_proba(X_test)[:, 1]
        cal_te = cal.predict(raw_te)
        test_proba_raw[name], test_proba_cal[name] = raw_te, cal_te
        m_tuned = ev.compute_metrics(y_te, cal_te, t)
        m_def = ev.compute_metrics(y_te, raw_te, 0.5)
        test_aucs[name] = m_tuned["ROC_AUC"]
        test_rows.append({"Model": name, **m_tuned,
                          "Accuracy@0.5": m_def["Accuracy"], "Precision@0.5": m_def["Precision"],
                          "Recall@0.5": m_def["Recall"], "F1@0.5": m_def["F1"],
                          "Brier": brier_score_loss(y_te, cal_te),
                          "ECE": expected_calibration_error(y_te, cal_te)})

    oof_table = pd.DataFrame(oof_rows).sort_values("Balance score", ascending=False).reset_index(drop=True)
    final_name = oof_table.loc[0, "Model"]
    test_table = pd.DataFrame(test_rows)
    test_table["CV Balance score"] = test_table["Model"].map(oof_table.set_index("Model")["Balance score"])
    test_table["Selected"] = test_table["Model"].eq(final_name)
    test_table = test_table.sort_values("CV Balance score", ascending=False).reset_index(drop=True)

    print("5/6  Saving reports, figures and artefacts ...")
    config.REPORTS_DIR.mkdir(exist_ok=True)
    test_table.to_csv(config.REPORTS_DIR / "model_comparison.csv", index=False)
    oof_table.to_csv(config.REPORTS_DIR / "cv_oof_metrics.csv", index=False)
    pd.DataFrame(imb_rows).to_csv(config.REPORTS_DIR / "imbalance_comparison.csv", index=False)
    pd.concat(cv_rows).to_csv(config.REPORTS_DIR / "cv_grid_results.csv", index=False)
    (config.REPORTS_DIR / "best_params.json").write_text(json.dumps(best_params, indent=2, default=str))

    reports = []
    for name in test_table["Model"]:
        reports.append(f"=== {name} (threshold {thresholds[name]:.2f}, calibrated probabilities, test set) ===\n"
                       + ev.text_report(y_te, test_proba_cal[name], thresholds[name]))
    (config.REPORTS_DIR / "classification_reports.txt").write_text("\n".join(reports))

    ev.plot_metric_bars(test_table)
    ev.plot_roc(y_te, test_proba_cal, test_aucs)
    ev.plot_confusions(test_table)

    # ---- final model: calibration, risk bands, artefacts -------------------
    final_pipe = results[final_name]["pipe"]
    cal_final = calibrators[final_name]
    oof_cal_final = cal_final.predict(results[final_name]["oof_raw"])
    rt = risk_thresholds(oof_cal_final, y_tr, thresholds[final_name])
    test_band = assign_band(test_proba_cal[final_name], rt["t_low"], rt["t_high"])
    band_table = (pd.DataFrame({"band": test_band, "y": y_te}).groupby("band")["y"]
                  .agg(customers="size", observed_churn_rate="mean")
                  .reindex(["Low Risk", "Medium Risk", "High Risk"]))
    band_table.to_csv(config.REPORTS_DIR / "risk_band_validation.csv")
    ev.plot_calibration(y_te, test_proba_raw[final_name], test_proba_cal[final_name], final_name)
    ev.plot_risk_bands(band_table)

    pd.DataFrame({
        config.ID_COL: df.loc[X_test.index, config.ID_COL].values,
        "actual_churn": y_te,
        "raw_probability": test_proba_raw[final_name],
        "churn_probability": test_proba_cal[final_name],
        "predicted_churn": (test_proba_cal[final_name] >= thresholds[final_name]).astype(int),
        "risk_category": test_band,
    }).to_csv(config.REPORTS_DIR / "test_predictions.csv", index=False)

    joblib.dump(calibrators, config.PREPROC_DIR / "calibrators.joblib")
    joblib.dump(final_pipe[:-1], config.PREPROC_DIR / "preprocessor.joblib")  # fitted on train only
    stats = compute_training_stats(df.loc[X_train.index])
    (config.PREPROC_DIR / "training_stats.json").write_text(json.dumps(stats, indent=2))
    decision = {
        "final_model": final_name, "model_file": f"{SLUG[final_name]}.joblib",
        "decision_threshold": thresholds[final_name], "t_low": rt["t_low"], "t_high": rt["t_high"],
        "all_thresholds": thresholds, "random_state": config.RANDOM_STATE,
        "selection_rule": "highest mean of Recall, Precision, F1 and ROC-AUC on 5-fold out-of-fold "
                          "training predictions (threshold tuned for F1); test set not used for selection",
        "slugs": SLUG,
    }
    (config.PREPROC_DIR / "decision_config.json").write_text(json.dumps(decision, indent=2))

    # out-of-fold scores also calibrate the reliability checks (conformal prediction, unusual inputs)
    from src import reliability
    reliability.build({n: r["oof_raw"] for n, r in results.items()})
    reliability.evaluate()

    print("6/6  Done in %.0fs\n" % (time.time() - t0))
    pd.set_option("display.width", 220)
    print("CV (out-of-fold, training data) ranking:")
    print(oof_table[["Model", "Precision", "Recall", "F1", "ROC_AUC", "Threshold", "Balance score"]].round(4).to_string(index=False))
    print("\nTEST set results (tuned threshold):")
    print(test_table[["Model", "Accuracy", "Precision", "Recall", "F1", "ROC_AUC", "Threshold", "Selected"]].round(4).to_string(index=False))
    print(f"\nFinal model: {final_name}   risk thresholds: {rt}")
    print(band_table.round(3))


if __name__ == "__main__":
    main()
