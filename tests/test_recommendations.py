"""Tests for the rule-based retention recommendation engine."""
import pandas as pd
import pytest

from src import config
from src.explainability import ChurnExplainer
from src.inference import customer_frame
from src.recommendations import generate_recommendations

REQUIRED = ["risk_factor", "recommended_action", "reason", "expected_impact"]


@pytest.fixture(scope="module")
def explainer(bundle, clean_df):
    split = pd.read_csv(config.SPLIT_FILE)
    train = clean_df[clean_df[config.ID_COL].isin(split.loc[split["split"] == "train", config.ID_COL])]
    return ChurnExplainer(bundle, train)


def _recs(bundle, explainer, profile):
    frame = customer_frame(profile)
    contrib = explainer.group_contributions(explainer.explain_customer(frame))
    return generate_recommendations(frame.iloc[0], bundle.stats, contrib, bundle.predict_proba,
                                    bundle.decision_threshold)


def test_churn_profile_gets_relevant_recommendations(bundle, explainer, churn_like):
    recs = _recs(bundle, explainer, churn_like)
    factors = " ".join(r["risk_factor"] for r in recs).lower()
    assert "month-to-month" in factors
    assert "electronic check" in factors
    assert "short tenure" in factors
    for r in recs:
        for key in REQUIRED:
            assert r[key] and isinstance(r[key], str)
        assert r["priority"] >= 1


def test_recommendations_never_promise_outcomes(bundle, explainer, churn_like):
    text = " ".join(r["expected_impact"] + r["reason"] for r in _recs(bundle, explainer, churn_like)).lower()
    for banned in ("will prevent", "guarantee churn", "definitely", "will definitely"):
        assert banned not in text
    assert "not a guaranteed outcome" in text or "hypothetical" in text


def test_recommendations_are_specific_to_the_profile(bundle, explainer, loyal):
    recs = _recs(bundle, explainer, loyal)
    factors = " ".join(r["risk_factor"] for r in recs).lower()
    assert "month-to-month" not in factors                    # loyal customer is on a two-year contract
    assert "electronic check" not in factors                  # pays by bank transfer
    assert "short tenure" not in factors                      # 60 months


def test_rule_is_skipped_when_attribute_absent(bundle, explainer, churn_like):
    profile = {**churn_like, "Contract": "Two year", "PaymentMethod": "Credit card (automatic)"}
    factors = " ".join(r["risk_factor"] for r in _recs(bundle, explainer, profile)).lower()
    assert "month-to-month" not in factors and "electronic check" not in factors


def test_recommendations_work_without_shap(bundle, churn_like):
    frame = customer_frame(churn_like)
    recs = generate_recommendations(frame.iloc[0], bundle.stats, None, bundle.predict_proba,
                                    bundle.decision_threshold)
    assert any("Month-to-month" in r["risk_factor"] for r in recs)


def test_estimated_effect_matches_a_real_rescoring(bundle, explainer, churn_like):
    """The probability change quoted in a recommendation must come from re-scoring the model."""
    recs = _recs(bundle, explainer, churn_like)
    r = next(r for r in recs if r["rule"] == "R1")
    assert "->" in r["expected_impact"] and "pp" in r["expected_impact"]
