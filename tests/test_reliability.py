"""Tests for the prediction-reliability checks, per-model loading and the Model Lab."""
import numpy as np
import pandas as pd
import pytest

from src import config
from src.explainability import ChurnExplainer
from src.inference import customer_frame, load_bundle
from src.model_lab import train_configuration
from src.preprocessing import split_data
from src.reliability import conformal_p_values, load_checker, verdict

MODELS = ["Logistic Regression", "Decision Tree", "Random Forest", "SVM", "XGBoost"]


@pytest.fixture(scope="module")
def checker():
    return load_checker()


def test_conformal_p_value_by_hand():
    # past churners scored .9 .8 .7 .2 ; a new score of .7 is matched or beaten in "strangeness" by .7 and .2
    p = conformal_p_values([0.7], [0.9, 0.8, 0.7, 0.2, 0.1, 0.3, 0.6], [1, 1, 1, 1, 0, 0, 0])
    assert p[0, 1] == pytest.approx((2 + 1) / (4 + 1))
    assert p[0, 0] == pytest.approx((0 + 1) / (3 + 1))        # no past stayer scored 0.7 or more


def test_conformal_coverage_on_test_set(checker, clean_df):
    _, X_test, _, y_test = split_data(clean_df)
    y = y_test.to_numpy()
    for name in MODELS:
        r = checker.assess(X_test, name)
        covered = np.where(y == 1, r["p_churn"], r["p_stay"]) > 0.10
        assert covered.mean() == pytest.approx(0.90, abs=0.03), name


def test_high_reliability_predictions_are_more_accurate(checker, clean_df):
    _, X_test, _, y_test = split_data(clean_df)
    for name in MODELS:
        r = checker.assess(X_test, name)
        ok = r["flag"].to_numpy() == y_test.to_numpy()
        high, low = ok[r["reliability"] == "High"].mean(), ok[r["reliability"] == "Low"].mean()
        assert high > ok.mean() > low, name


def test_unusual_customer_is_flagged_and_normal_one_is_not(checker, churn_like):
    odd = {**churn_like, "tenure": 120, "MonthlyCharges": 400.0, "TotalCharges": 48000.0}
    r = checker.assess(pd.concat([customer_frame(churn_like), customer_frame(odd)]), "Random Forest")
    assert not r["unusual"].iloc[0] and r["unusual"].iloc[1]
    assert r["reliability"].iloc[1] == "Low"


def test_verdict_rules():
    assert verdict("Churn", 1, 5, False) == "High"
    assert verdict("Stay", 1, 5, False) == "Moderate"         # set contradicts the flag
    assert verdict("Uncertain", 0, 3, False) == "Low"
    assert verdict("Churn", 1, 5, True) == "Low"


@pytest.mark.parametrize("name", MODELS)
def test_every_model_can_be_selected_and_explained(name, clean_df, churn_like):
    b = load_bundle(name)
    X_train, _, _, _ = split_data(clean_df)
    frame = customer_frame(churn_like)
    assert 0 <= b.predict_proba(frame)[0] <= 1
    assert ChurnExplainer(b, X_train).explain_customer(frame)["additivity_error"] < 1e-4


def test_model_lab_parameters_really_change_the_model(clean_df):
    X_train, _, y_train, _ = split_data(clean_df)
    a = train_configuration("Decision Tree", {"max_depth": 1}, X_train, y_train, n_jobs=1)
    b = train_configuration("Decision Tree", {"max_depth": 5, "min_samples_leaf": 50, "class_weight": "balanced"},
                            X_train, y_train, n_jobs=1)
    assert a["pipeline"][-1].get_depth() == 1
    assert b["metrics"]["ROC_AUC"] > a["metrics"]["ROC_AUC"]
    # the saved configuration must reproduce the saved cross-validation score
    saved = pd.read_csv(config.REPORTS_DIR / "cv_oof_metrics.csv").set_index("Model").loc["Decision Tree", "ROC_AUC"]
    assert b["metrics"]["ROC_AUC"] == pytest.approx(saved, abs=1e-6)


def test_explanation_never_claims_a_category_the_customer_does_not_have(clean_df, churn_like):
    X_train, _, _, _ = split_data(clean_df)
    e = ChurnExplainer(load_bundle(), X_train).explain_customer(customer_frame(churn_like))
    table, grouped = e["table"], e["grouped"]
    assert grouped["shap"].sum() == pytest.approx(table["shap"].sum()) and grouped["group"].is_unique
    for f in grouped["feature"][grouped["feature"].str.contains(" = ")]:
        assert churn_like[f.split(" = ")[0]] == f.split(" = ")[1]
    for f in table["feature"]:
        if " = " in f:
            col, value = f.split(" = ")
            assert churn_like[col] == value
        elif ": not " in f:
            col, value = f.split(": not ")
            assert churn_like[col] != value
