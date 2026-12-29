"""Tests for saved models, predictions, SHAP and counterfactuals."""
import joblib
import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import roc_auc_score

from src import config
from src.counterfactual import (ACTIONABLE, IMMUTABLE, generate_counterfactuals, plausibility_issues,
                                simulate)
from src.explainability import ChurnExplainer
from src.inference import customer_frame, predict_customer, validate_customer
from src.preprocessing import split_data

MODEL_FILES = ["logistic_regression", "decision_tree", "random_forest", "svm", "xgboost"]


def test_all_five_models_are_saved_and_load():
    for slug in MODEL_FILES:
        path = config.MODELS_DIR / f"{slug}.joblib"
        assert path.exists(), path
        pipe = joblib.load(path)
        assert hasattr(pipe, "predict_proba")
    assert (config.PREPROC_DIR / "preprocessor.joblib").exists()
    assert (config.PREPROC_DIR / "calibrators.joblib").exists()


def test_probabilities_are_valid_and_churn_profile_scores_higher(bundle, churn_like, loyal):
    hi = predict_customer(bundle, churn_like)
    lo = predict_customer(bundle, loyal)
    for r in (hi, lo):
        assert 0.0 <= r["probability"] <= 1.0
    assert hi["probability"] > lo["probability"] + 0.3
    assert hi["prediction"] == 1 and lo["prediction"] == 0       # both outcomes are produced
    assert hi["risk"] == "High Risk" and lo["risk"] == "Low Risk"


def test_risk_categories_follow_thresholds(bundle):
    assert bundle.t_low < bundle.decision_threshold < bundle.t_high
    assert bundle.risk_category(0.01) == "Low Risk"
    assert bundle.risk_category((bundle.t_low + bundle.t_high) / 2) == "Medium Risk"
    assert bundle.risk_category(0.99) == "High Risk"


def test_saved_test_metrics_are_reproducible(bundle, clean_df):
    """The ROC-AUC in reports/model_comparison.csv must match a fresh evaluation."""
    _, X_test, _, y_test = split_data(clean_df)
    auc = roc_auc_score(y_test, bundle.predict_proba(X_test))
    table = pd.read_csv(config.REPORTS_DIR / "model_comparison.csv")
    saved = table.loc[table["Model"] == bundle.name, "ROC_AUC"].iloc[0]
    assert auc == pytest.approx(saved, abs=1e-6)
    assert auc > 0.80


def test_model_selection_did_not_use_accuracy():
    table = pd.read_csv(config.REPORTS_DIR / "model_comparison.csv")
    cv = pd.read_csv(config.REPORTS_DIR / "cv_oof_metrics.csv")
    assert cv.loc[0, "Balance score"] == pytest.approx(
        np.mean([cv.loc[0, c] for c in ("Recall", "Precision", "F1", "ROC_AUC")]))
    assert table["Selected"].sum() == 1


def test_validation_rejects_bad_input(churn_like):
    bad = {**churn_like, "tenure": -3}
    assert validate_customer(bad)[0]
    bad = {**churn_like, "InternetService": "No"}            # add-ons "No" -> inconsistent
    assert validate_customer(bad)[0]
    bad = {**churn_like, "Contract": "Weekly"}
    assert validate_customer(bad)[0]
    assert validate_customer(churn_like)[0] == []


def test_shap_values_add_up_to_model_output(bundle, clean_df, churn_like):
    df = clean_df
    split = pd.read_csv(config.SPLIT_FILE)
    train = df[df[config.ID_COL].isin(split.loc[split["split"] == "train", config.ID_COL])]
    expl = ChurnExplainer(bundle, train)
    e = expl.explain_customer(customer_frame(churn_like))
    assert e["additivity_error"] < 1e-6                      # base + sum(SHAP) == model output
    assert len(e["table"]) == len(expl.feature_names)
    # the explained output must be the same quantity the model predicts
    raw = bundle.predict_raw(customer_frame(churn_like))[0]
    if expl.unit == "probability":
        assert e["model_output"] == pytest.approx(raw, abs=1e-9)
    assert any(e["table"]["shap"] > 0) and any(e["table"]["shap"] < 0)


def test_counterfactuals_only_change_actionable_features(bundle, churn_like):
    cust = pd.Series(customer_frame(churn_like).iloc[0])
    res = generate_counterfactuals(cust, bundle.predict_proba, bundle.stats, bundle.decision_threshold)
    assert len(res) > 20
    assert res["only_actionable_changed"].all()
    for prof in res["_profile"].head(30):
        for col in IMMUTABLE:
            assert prof[col] == cust[col]
    best = res.iloc[0]
    assert best["new_probability"] < best["original_probability"]
    assert res["n_changes"].max() <= 3


def test_counterfactual_changes_reduce_probability_for_known_driver(bundle, churn_like):
    cust = pd.Series(customer_frame(churn_like).iloc[0])
    sim = simulate(cust, {"Contract": "Two year"}, bundle.predict_proba, bundle.stats, bundle.decision_threshold)
    assert sim["new_probability"] < sim["original_probability"]
    assert sim["changed_columns"] == ["Contract"]


def test_simulation_refuses_immutable_attributes(bundle, churn_like):
    cust = pd.Series(customer_frame(churn_like).iloc[0])
    with pytest.raises(ValueError):
        simulate(cust, {"tenure": 50}, bundle.predict_proba, bundle.stats, bundle.decision_threshold)


def test_adding_service_updates_price_and_stays_consistent(bundle, churn_like):
    cust = pd.Series(customer_frame(churn_like).iloc[0])
    sim = simulate(cust, {"TechSupport": "Yes"}, bundle.predict_proba, bundle.stats, bundle.decision_threshold)
    assert sim["simulated"]["MonthlyCharges"] > cust["MonthlyCharges"]
    assert plausibility_issues(sim["simulated"], bundle.stats) == []


def test_no_internet_customer_cannot_get_addons(bundle, churn_like):
    cust = pd.Series(customer_frame({**churn_like, "InternetService": "No",
                                     **{s: "No internet service" for s in config.ADDON_SERVICES},
                                     "MonthlyCharges": 25.0}).iloc[0])
    res = generate_counterfactuals(cust, bundle.predict_proba, bundle.stats, bundle.decision_threshold)
    assert not res["changes"].str.contains("Add ").any()
