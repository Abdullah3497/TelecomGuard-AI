"""Counterfactual ("what-if") analysis for churn.

Idea
----
A counterfactual answers: "what is the smallest set of *realistic* changes to this
customer's plan that would make the model predict a lower churn probability?"

Method (model-agnostic, search based)
-------------------------------------
1. Build a list of candidate ACTIONS from the customer's current profile
   (e.g. move to a one-year contract, switch to automatic payment, add TechSupport,
   give a 10% discount).  Only actionable attributes are ever touched; tenure,
   demographics and billing history are immutable.
2. Try every combination of up to `max_changes` actions that touch different
   attributes, apply them to a copy of the customer, and re-score the copy with the
   trained model.
3. Report original vs. new probability, and rank by the reduction achieved.

Prices of add-on services are *estimated from the training data* (a linear fit of
MonthlyCharges on the services a customer has), so adding a service also raises the
simulated monthly bill - a realistic cost that the model can see.

IMPORTANT: results are hypothetical model scenarios built on observational data.
They show how the model's score responds; they are not guaranteed real-world outcomes.
"""
from itertools import combinations, product

import numpy as np
import pandas as pd

from src import config

IMMUTABLE = ["gender", "SeniorCitizen", "Partner", "Dependents", "tenure",
             "TotalCharges", "PhoneService"]
ACTIONABLE = ["Contract", "PaymentMethod", "PaperlessBilling", "InternetService",
              "MultipleLines", *config.ADDON_SERVICES, "MonthlyCharges"]
AUTO_PAYMENTS = ["Bank transfer (automatic)", "Credit card (automatic)"]
CONTRACT_ORDER = ["Month-to-month", "One year", "Two year"]
DISCOUNTS = (0.10, 0.20)


# --------------------------------------------------------------- statistics
def compute_training_stats(train_df: pd.DataFrame) -> dict:
    """Descriptive statistics used by the counterfactual and recommendation engines.

    Must be called with TRAINING rows only, so the test set stays untouched.
    """
    d = train_df
    t = config.TARGET
    stats = {
        "n_train": int(len(d)),
        "overall_churn_rate": float(d[t].mean()),
        "monthly_charges": {
            "median": float(d["MonthlyCharges"].median()),
            "p75": float(d["MonthlyCharges"].quantile(0.75)),
            "p90": float(d["MonthlyCharges"].quantile(0.90)),
        },
        "monthly_by_internet": {
            svc: {"min": float(g["MonthlyCharges"].min()), "max": float(g["MonthlyCharges"].max()),
                  "median": float(g["MonthlyCharges"].median())}
            for svc, g in d.groupby("InternetService")
        },
        "churn_by_payment": (d.groupby("PaymentMethod")[t].mean()).to_dict(),
        "churn_by_contract": (d.groupby("Contract")[t].mean()).to_dict(),
        "churn_by_internet": (d.groupby("InternetService")[t].mean()).to_dict(),
        "short_tenure_months": 12,
        "short_tenure_churn_rate": float(d.loc[d["tenure"] <= 12, t].mean()),
    }
    # churn rate with / without each add-on (internet customers only)
    net = d[d["InternetService"] != "No"]
    stats["churn_by_addon"] = {
        s: {"Yes": float(net.loc[net[s] == "Yes", t].mean()),
            "No": float(net.loc[net[s] == "No", t].mean())} for s in config.ADDON_SERVICES}

    # estimated list price of each service: OLS of MonthlyCharges on service flags
    names = ["Fiber optic", "MultipleLines", *config.ADDON_SERVICES]
    X = np.column_stack([
        np.ones(len(net)),
        (net["InternetService"] == "Fiber optic").astype(float),
        (net["MultipleLines"] == "Yes").astype(float),
        *[(net[s] == "Yes").astype(float) for s in config.ADDON_SERVICES],
    ])
    y = net["MonthlyCharges"].to_numpy()
    coef, *_ = np.linalg.lstsq(X, y, rcond=None)
    pred = X @ coef
    r2 = 1 - ((y - pred) ** 2).sum() / ((y - y.mean()) ** 2).sum()
    stats["service_prices"] = {"base_dsl": float(coef[0]),
                               **{n: float(c) for n, c in zip(names, coef[1:])}}
    stats["price_model_r2"] = float(r2)

    combos = d.groupby(["Contract", "InternetService", "PaymentMethod"]).size()
    stats["combo_counts"] = {"|".join(k): int(v) for k, v in combos.items()}
    return stats


# -------------------------------------------------------------- consistency
def enforce_consistency(customer: pd.Series) -> pd.Series:
    """Keep dependent fields logically valid (no add-ons without internet, etc.)."""
    c = customer.copy()
    if c["InternetService"] == "No":
        for s in config.ADDON_SERVICES:
            c[s] = "No internet service"
    else:
        for s in config.ADDON_SERVICES:
            if c[s] == "No internet service":
                c[s] = "No"
    if c["PhoneService"] == "No":
        c["MultipleLines"] = "No phone service"
    elif c["MultipleLines"] == "No phone service":
        c["MultipleLines"] = "No"
    return c


def plausibility_issues(customer: pd.Series, stats: dict) -> list:
    """Rule-based realism checks; an empty list means the profile looks realistic."""
    issues = []
    internet = customer["InternetService"]
    if internet == "No" and any(customer[s] == "Yes" for s in config.ADDON_SERVICES):
        issues.append("add-on services without internet service")
    if internet != "No" and any(customer[s] == "No internet service" for s in config.ADDON_SERVICES):
        issues.append("internet customer marked 'No internet service'")
    if customer["PhoneService"] == "No" and customer["MultipleLines"] == "Yes":
        issues.append("multiple lines without phone service")
    rng = stats["monthly_by_internet"].get(internet)
    if rng and not (rng["min"] - 1e-6 <= customer["MonthlyCharges"] <= rng["max"] + 1e-6):
        issues.append(f"monthly charge ${customer['MonthlyCharges']:.2f} outside the range "
                      f"${rng['min']:.2f}-${rng['max']:.2f} seen for {internet} customers")
    key = f"{customer['Contract']}|{internet}|{customer['PaymentMethod']}"
    if stats["combo_counts"].get(key, 0) < 10:
        issues.append("contract/internet/payment combination is rare in the data (<10 customers)")
    return issues


# ------------------------------------------------------------------ actions
def candidate_actions(customer: pd.Series, stats: dict) -> list:
    """All realistic single actions for this customer, as dictionaries.

    group    : attributes in the same group are mutually exclusive in one scenario
    changes  : column -> new value
    price_delta : change in monthly charge caused by the action (estimated list price)
    """
    prices = stats["service_prices"]
    acts = []
    # contract upgrade
    cur = CONTRACT_ORDER.index(customer["Contract"])
    for target in CONTRACT_ORDER[cur + 1:]:
        acts.append(dict(group="Contract", label=f"Move to a {target.lower()} contract",
                         changes={"Contract": target}, price_delta=0.0))
    # payment method
    pay_targets = [m for m in AUTO_PAYMENTS if m != customer["PaymentMethod"]]
    if customer["PaymentMethod"] == "Electronic check":
        pay_targets.append("Mailed check")
    for m in pay_targets:
        acts.append(dict(group="PaymentMethod", label=f"Switch payment to {m}",
                         changes={"PaymentMethod": m}, price_delta=0.0))
    # billing preference
    if customer["PaperlessBilling"] == "Yes":
        acts.append(dict(group="PaperlessBilling", label="Offer paper billing instead of paperless",
                         changes={"PaperlessBilling": "No"}, price_delta=0.0))
    # internet downgrade (fiber -> DSL)
    if customer["InternetService"] == "Fiber optic":
        acts.append(dict(group="InternetService", label="Offer a DSL plan instead of fiber optic",
                         changes={"InternetService": "DSL"}, price_delta=-prices["Fiber optic"]))
    # add-on services
    if customer["InternetService"] != "No":
        for s in config.ADDON_SERVICES:
            if customer[s] == "No":
                acts.append(dict(group=s, label=f"Add {s}", changes={s: "Yes"},
                                 price_delta=prices[s]))
    # discount (applied to the final monthly charge)
    for dsc in DISCOUNTS:
        acts.append(dict(group="Discount", label=f"Give a {int(dsc * 100)}% monthly discount",
                         changes={}, price_delta=0.0, discount=dsc))
    return acts


def apply_actions(customer: pd.Series, actions: list) -> pd.Series:
    """Return a modified copy of the customer after applying the actions."""
    c = customer.copy()
    delta, discount = 0.0, 0.0
    for a in actions:
        for col, val in a["changes"].items():
            c[col] = val
        delta += a["price_delta"]
        discount = max(discount, a.get("discount", 0.0))
    c["MonthlyCharges"] = round(max((c["MonthlyCharges"] + delta) * (1 - discount), 0.0), 2)
    return enforce_consistency(c)


def changed_columns(original: pd.Series, new: pd.Series) -> list:
    return [col for col in original.index
            if (original[col] != new[col]) and not (pd.isna(original[col]) and pd.isna(new[col]))]


# ------------------------------------------------------------------- search
def generate_counterfactuals(customer: pd.Series, predict_fn, stats: dict,
                             decision_threshold: float, max_changes: int = 3) -> pd.DataFrame:
    """Score every combination of up to `max_changes` realistic actions.

    predict_fn : callable(DataFrame of raw features) -> calibrated churn probabilities
    Returns one row per scenario, sorted by probability reduction (largest first).
    """
    customer = enforce_consistency(customer[config.RAW_FEATURES])
    base_p = float(predict_fn(customer.to_frame().T)[0])
    actions = candidate_actions(customer, stats)
    by_group = {}
    for a in actions:
        by_group.setdefault(a["group"], []).append(a)

    scenarios = []
    for k in range(1, max_changes + 1):
        for groups in combinations(by_group, k):
            for combo in product(*(by_group[g] for g in groups)):
                scenarios.append(list(combo))
    if not scenarios:
        return pd.DataFrame()

    profiles = [apply_actions(customer, s) for s in scenarios]
    frame = pd.DataFrame(profiles)[config.RAW_FEATURES]
    for col in ("SeniorCitizen", "tenure"):
        frame[col] = frame[col].astype(int)
    probs = predict_fn(frame)

    rows = []
    for s, prof, p in zip(scenarios, profiles, probs):
        issues = plausibility_issues(prof, stats)
        rows.append({
            "changes": " + ".join(a["label"] for a in s),
            "n_changes": len(s),
            "original_probability": base_p,
            "new_probability": float(p),
            "change": float(p) - base_p,
            "flips_to_non_churn": bool(p < decision_threshold <= base_p),
            "new_monthly_charges": float(prof["MonthlyCharges"]),
            "only_actionable_changed": set(changed_columns(customer, prof)) <= set(ACTIONABLE),
            "plausible": len(issues) == 0,
            "plausibility_notes": "; ".join(issues),
            "_profile": prof,
        })
    out = pd.DataFrame(rows).sort_values(["change", "n_changes"]).reset_index(drop=True)
    return out


def simulate(customer: pd.Series, changes: dict, predict_fn, stats: dict,
             decision_threshold: float, auto_price: bool = True) -> dict:
    """Manual what-if: apply user-chosen attribute changes and re-score.

    `changes` may contain any ACTIONABLE column.  If auto_price is True and
    MonthlyCharges was not set explicitly, the monthly charge is updated with the
    estimated price of added/removed services.
    """
    bad = [c for c in changes if c not in ACTIONABLE]
    if bad:
        raise ValueError(f"These attributes cannot be changed in a simulation: {bad}")
    orig = enforce_consistency(customer[config.RAW_FEATURES])
    new = orig.copy()
    for col, val in changes.items():
        new[col] = val
    if auto_price and "MonthlyCharges" not in changes:
        pr = stats["service_prices"]
        delta = 0.0
        for s in config.ADDON_SERVICES:
            before, after = orig[s] == "Yes", enforce_consistency(new)[s] == "Yes"
            delta += pr[s] * (int(after) - int(before))
        if orig["InternetService"] == "Fiber optic" and new["InternetService"] == "DSL":
            delta -= pr["Fiber optic"]
        if orig["InternetService"] == "DSL" and new["InternetService"] == "Fiber optic":
            delta += pr["Fiber optic"]
        new["MonthlyCharges"] = round(max(orig["MonthlyCharges"] + delta, 0.0), 2)
    new = enforce_consistency(new)
    p0 = float(predict_fn(orig.to_frame().T)[0])
    frame = new.to_frame().T[config.RAW_FEATURES].copy()
    p1 = float(predict_fn(frame)[0])
    return {"original": orig, "simulated": new, "original_probability": p0,
            "new_probability": p1, "change": p1 - p0,
            "changed_columns": changed_columns(orig, new),
            "plausibility_issues": plausibility_issues(new, stats)}


# --------------------------------------------------------------- evaluation
def evaluate_counterfactuals(customers: pd.DataFrame, predict_fn, stats: dict,
                             decision_threshold: float, max_changes: int = 3) -> dict:
    """Measure validity, actionability, sparsity and plausibility on many customers.

    Validity      : share of customers for whom at least one scenario (a) lowers the
                    probability, (b) moves it below the churn decision threshold.
    Actionability : share of generated scenarios that changed only ACTIONABLE
                    attributes (and left every IMMUTABLE attribute identical).
    Sparsity      : number of actions in the smallest scenario that crosses the threshold.
    Plausibility  : share of scenarios that pass the realism rules; and validity
                    restricted to plausible scenarios.
    """
    n = 0
    any_reduce = any_flip = any_flip_plausible = 0
    best_reduction, min_changes, min_changes_plausible = [], [], []
    scen_total = scen_actionable = scen_plausible = immutable_violations = 0
    min_cf_plausible = []
    for _, cust in customers.iterrows():
        res = generate_counterfactuals(cust, predict_fn, stats, decision_threshold, max_changes)
        if res.empty:
            continue
        n += 1
        scen_total += len(res)
        scen_actionable += int(res["only_actionable_changed"].sum())
        scen_plausible += int(res["plausible"].sum())
        orig = enforce_consistency(cust[config.RAW_FEATURES])
        for prof in res["_profile"].iloc[:50]:  # immutable check on the top-ranked scenarios
            if any(orig[c] != prof[c] for c in IMMUTABLE):
                immutable_violations += 1
        best = res.iloc[0]
        if best["change"] < 0:
            any_reduce += 1
            best_reduction.append(-best["change"])
        flips = res[res["flips_to_non_churn"]]
        if len(flips):
            any_flip += 1
            m = int(flips["n_changes"].min())
            min_changes.append(m)
            smallest = flips[flips["n_changes"] == m].iloc[0]
            min_cf_plausible.append(bool(smallest["plausible"]))
        fl_p = flips[flips["plausible"]]
        if len(fl_p):
            any_flip_plausible += 1
            min_changes_plausible.append(int(fl_p["n_changes"].min()))
    return {
        "customers_evaluated": n,
        "max_changes_allowed": max_changes,
        "validity_probability_reduced": any_reduce / n if n else np.nan,
        "validity_crosses_threshold": any_flip / n if n else np.nan,
        "validity_crosses_threshold_plausible_only": any_flip_plausible / n if n else np.nan,
        "mean_best_reduction_pp": float(np.mean(best_reduction) * 100) if best_reduction else np.nan,
        "median_best_reduction_pp": float(np.median(best_reduction) * 100) if best_reduction else np.nan,
        "actionability_scenarios_only_actionable": scen_actionable / scen_total if scen_total else np.nan,
        "immutable_attribute_violations": immutable_violations,
        "sparsity_mean_changes_to_flip": float(np.mean(min_changes)) if min_changes else np.nan,
        "sparsity_mean_changes_to_flip_plausible": float(np.mean(min_changes_plausible)) if min_changes_plausible else np.nan,
        "sparsity_distribution": {int(k): int(v) for k, v in pd.Series(min_changes).value_counts().sort_index().items()},
        "plausibility_all_scenarios": scen_plausible / scen_total if scen_total else np.nan,
        "plausibility_of_minimal_counterfactuals": float(np.mean(min_cf_plausible)) if min_cf_plausible else np.nan,
    }
