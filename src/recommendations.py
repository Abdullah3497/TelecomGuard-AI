"""Rule-based retention recommendation engine.

How a recommendation is produced
--------------------------------
1. A RULE looks at the customer's real attributes (e.g. Contract == Month-to-month).
2. The rule only fires if the model's own explanation agrees: the SHAP contribution of
   that attribute for THIS customer must push towards churn (when SHAP values are given).
3. Evidence is attached from the training data (churn rate with / without the attribute).
4. Where the action can be simulated (contract, payment, add-ons, discount), the model is
   re-scored on the modified profile to show the estimated direction and size of change.
5. Recommendations are ranked by the SHAP contribution of the risk factor they address.

Nothing here claims an action will prevent churn: effects are model estimates from
observational data and are labelled "hypothetical".
"""
from typing import Callable, Optional

import pandas as pd

from src import config
from src.counterfactual import simulate

DISCLAIMER = ("Model-based estimate from historical data; a hypothetical scenario, "
              "not a guaranteed outcome.")


def _pct(x: float) -> str:
    return f"{x * 100:.0f}%"


def _impact_text(sim: Optional[dict], fallback: str) -> str:
    if sim is None:
        return fallback
    d = sim["change"] * 100
    arrow = "a decrease" if d < 0 else "an increase"
    return (f"Model scenario: churn probability {_pct(sim['original_probability'])} -> "
            f"{_pct(sim['new_probability'])} ({d:+.1f} pp, {arrow}). {DISCLAIMER}")


def _helps(sim: Optional[dict]) -> bool:
    """A simulated action is only recommended if re-scoring the model shows a lower probability.

    If no simulation is available (no model supplied) the rule falls back to attributes + SHAP.
    """
    return sim is None or sim["change"] < 0


def generate_recommendations(customer: pd.Series, stats: dict,
                             contributions: Optional[dict] = None,
                             predict_fn: Optional[Callable] = None,
                             decision_threshold: float = 0.5) -> list:
    """Return a ranked list of recommendation dictionaries for one customer.

    contributions : {original feature name: SHAP value}  (positive = towards churn).
                    If None, rules fire on attributes alone.
    predict_fn    : callable(DataFrame) -> calibrated churn probability, used to estimate effects.
    """
    recs = []

    def supported(feature_names) -> tuple:
        """(is_model_supported, total_shap) for one or more original feature names."""
        if contributions is None:
            return True, 0.0
        total = sum(contributions.get(f, 0.0) for f in feature_names)
        return total > 0, float(total)

    def sim(changes):
        if predict_fn is None:
            return None
        try:
            return simulate(customer, changes, predict_fn, stats, decision_threshold)
        except Exception:
            return None

    def add(rule, factor, action, reason, impact, shap_total, evidence):
        recs.append({"rule": rule, "risk_factor": factor, "recommended_action": action,
                     "reason": reason, "expected_impact": impact,
                     "shap_contribution": shap_total, "evidence": evidence})

    overall = stats["overall_churn_rate"]
    internet = customer["InternetService"]

    # R1 - month-to-month contract --------------------------------------------------
    ok, s = supported(["Contract"])
    best = None
    if customer["Contract"] == "Month-to-month" and predict_fn is not None:
        best = min((sim({"Contract": c}) for c in ("One year", "Two year")),
                   key=lambda r: r["change"] if r else 0)
    if customer["Contract"] == "Month-to-month" and ok and _helps(best):
        mtm, two = stats["churn_by_contract"]["Month-to-month"], stats["churn_by_contract"]["Two year"]
        add("R1", "Month-to-month contract",
            "Offer a one- or two-year contract incentive (loyalty discount, free add-on or device credit).",
            f"No commitment makes switching easy. In the training data month-to-month customers churned "
            f"at {_pct(mtm)} versus {_pct(two)} on two-year contracts (overall {_pct(overall)}), and the model's "
            f"explanation for this customer shows the contract type raising churn risk.",
            _impact_text(best, f"Expected to lower churn risk. {DISCLAIMER}"), s,
            f"Churn rate: month-to-month {_pct(mtm)}, two-year {_pct(two)}")

    # R2 - high monthly charges --------------------------------------------------------
    ok, s = supported(["MonthlyCharges", "TotalCharges"])
    res = sim({"MonthlyCharges": round(customer["MonthlyCharges"] * 0.9, 2)}) \
        if customer["MonthlyCharges"] >= stats["monthly_charges"]["p75"] else None
    if customer["MonthlyCharges"] >= stats["monthly_charges"]["p75"] and ok and _helps(res):
        add("R2", f"High monthly charges (${customer['MonthlyCharges']:.2f}, top 25% of customers)",
            "Review the plan and offer a lower-cost package (right-size add-ons, remove unused streaming "
            "options, or a time-limited 10% price-relief offer).",
            f"The bill is above the 75th percentile (${stats['monthly_charges']['p75']:.2f}) of training "
            "customers and the model's explanation links the charges to higher churn risk for this customer.",
            _impact_text(res, f"Expected to lower churn risk. {DISCLAIMER}"), s,
            f"75th percentile of monthly charges: ${stats['monthly_charges']['p75']:.2f}")

    # R3 - electronic check (only when the data supports it) --------------------------------
    ok, s = supported(["PaymentMethod"])
    ec = stats["churn_by_payment"].get("Electronic check", 0)
    others = [v for k, v in stats["churn_by_payment"].items() if k != "Electronic check"]
    res = None
    if customer["PaymentMethod"] == "Electronic check" and predict_fn is not None:
        res = min((sim({"PaymentMethod": m}) for m in ("Bank transfer (automatic)", "Credit card (automatic)")),
                  key=lambda r: r["change"] if r else 0)
    if customer["PaymentMethod"] == "Electronic check" and ok and ec > 1.2 * overall and _helps(res):
        add("R3", "Pays by electronic check",
            "Encourage automatic payment (bank transfer or credit card), e.g. with a small bill credit "
            "for enrolling.",
            f"Electronic-check customers churned at {_pct(ec)} in the training data versus "
            f"{_pct(min(others))}-{_pct(max(others))} for other methods, and the model flags this payment method "
            "as raising this customer's risk. This is an association; the payment method itself may not be the cause.",
            _impact_text(res, f"Expected to lower churn risk. {DISCLAIMER}"), s,
            f"Churn rate: electronic check {_pct(ec)}, others {_pct(min(others))}-{_pct(max(others))}")

    # R4 - short tenure -----------------------------------------------------------------------
    ok, s = supported(["tenure"])
    short = stats["short_tenure_months"]
    if customer["tenure"] <= short and ok:
        add("R4", f"Short tenure ({int(customer['tenure'])} months)",
            "Start an onboarding programme: welcome call, set-up help, a 30/90-day check-in and a "
            "first-bill explanation.",
            f"Customers in their first {short} months churned at {_pct(stats['short_tenure_churn_rate'])} in the "
            "training data, and tenure is one of the strongest factors in this customer's explanation.",
            f"Expected to reduce early-life churn risk. Tenure cannot be changed, so this effect is not "
            f"quantified by the what-if simulator. {DISCLAIMER}", s,
            f"Churn rate for tenure <= {short} months: {_pct(stats['short_tenure_churn_rate'])}")

    # R5 - missing protective services ---------------------------------------------------------------
    if internet != "No":
        for svc, label, bundle_name in (("OnlineSecurity", "online security", "security"),
                                        ("TechSupport", "tech support", "support")):
            ok, s = supported([svc])
            res = sim({svc: "Yes"}) if customer[svc] == "No" else None
            if customer[svc] == "No" and ok and _helps(res):
                c = stats["churn_by_addon"][svc]
                add("R5", f"No {label} service",
                    f"Offer a {bundle_name} bundle (trial period or discounted first months).",
                    f"Internet customers without {svc} churned at {_pct(c['No'])} versus {_pct(c['Yes'])} "
                    f"with it, and the model's explanation shows its absence raising this customer's risk. "
                    f"Adding it is estimated to cost about ${stats['service_prices'][svc]:.2f}/month.",
                    _impact_text(res, f"Expected to lower churn risk. {DISCLAIMER}"), s,
                    f"Churn rate with / without {svc}: {_pct(c['Yes'])} / {_pct(c['No'])}")
        # other, weaker add-ons
        for svc in ("OnlineBackup", "DeviceProtection"):
            ok, s = supported([svc])
            res = sim({svc: "Yes"}) if customer[svc] == "No" else None
            if customer[svc] == "No" and ok and s > 0 and _helps(res):
                c = stats["churn_by_addon"][svc]
                add("R5b", f"No {svc} service",
                    f"Suggest a {svc} add-on as part of a service bundle.",
                    f"Customers with {svc} churned at {_pct(c['Yes'])} versus {_pct(c['No'])} without; the model "
                    "shows a small risk contribution for this customer.",
                    _impact_text(res, f"May lower churn risk slightly. {DISCLAIMER}"), s,
                    f"Churn rate with / without {svc}: {_pct(c['Yes'])} / {_pct(c['No'])}")

    # R6 - fiber optic -----------------------------------------------------------------------------------
    ok, s = supported(["InternetService"])
    if internet == "Fiber optic" and ok:
        f_rate, d_rate = stats["churn_by_internet"]["Fiber optic"], stats["churn_by_internet"]["DSL"]
        res = sim({"InternetService": "DSL"})
        add("R6", "Fiber optic internet",
            "Run a proactive service-quality and price check (speed test, outage history) and offer a "
            "competitive plan review; a DSL plan is an option if price is the concern.",
            f"Fiber customers churned at {_pct(f_rate)} versus {_pct(d_rate)} for DSL in the training data, "
            "and the model counts fiber as a risk factor for this customer. The cause (price, reliability "
            "or competition) cannot be determined from this dataset.",
            _impact_text(res if _helps(res) else None, f"Uncertain: the model cannot estimate the effect of a service check. {DISCLAIMER}"), s,
            f"Churn rate: fiber {_pct(f_rate)}, DSL {_pct(d_rate)}")

    if not recs:
        recs.append({"rule": "R0", "risk_factor": "No strong model-supported risk factor found",
                     "recommended_action": "Maintain standard engagement; no retention offer is needed now.",
                     "reason": "None of the actionable attributes raised this customer's churn risk according to the model.",
                     "expected_impact": "No change expected; continue to monitor.",
                     "shap_contribution": 0.0, "evidence": ""})
    recs.sort(key=lambda r: -r["shap_contribution"])
    for i, r in enumerate(recs, 1):
        r["priority"] = i
    return recs
