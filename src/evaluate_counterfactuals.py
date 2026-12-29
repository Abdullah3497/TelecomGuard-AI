"""Evaluate the counterfactual engine on real held-out customers.

Run with:  python -m src.evaluate_counterfactuals
Writes reports/counterfactual_evaluation.json
"""
import json
import time
from contextlib import contextmanager

import pandas as pd

from src import config
from src import counterfactual as cf_module
from src.counterfactual import evaluate_counterfactuals
from src.data_loader import load_clean
from src.inference import load_bundle


@contextmanager
def restricted_actions(drop_discounts: bool = False, drop_contract: bool = False):
    """Temporarily remove some action types to see which levers drive the results (ablation)."""
    old_discounts, old_candidates = cf_module.DISCOUNTS, cf_module.candidate_actions
    if drop_discounts:
        cf_module.DISCOUNTS = ()
    if drop_contract:
        cf_module.candidate_actions = lambda c, st: [a for a in old_candidates(c, st) if a["group"] != "Contract"]
    try:
        yield
    finally:
        cf_module.DISCOUNTS, cf_module.candidate_actions = old_discounts, old_candidates


KEYS = ["validity_probability_reduced", "validity_crosses_threshold", "median_best_reduction_pp",
        "sparsity_mean_changes_to_flip", "plausibility_all_scenarios", "plausibility_of_minimal_counterfactuals"]


def main(max_changes: int = 3) -> dict:
    bundle = load_bundle()
    df = load_clean()
    split = pd.read_csv(config.SPLIT_FILE)
    test_ids = set(split.loc[split["split"] == "test", config.ID_COL])
    test = df[df[config.ID_COL].isin(test_ids)].copy()
    test["p"] = bundle.predict_proba(test)
    flagged = test[test["p"] >= bundle.decision_threshold]       # customers the model flags as churners
    print(f"Evaluating {len(flagged)} flagged test customers (max {max_changes} changes each) ...")
    t0 = time.time()
    res = evaluate_counterfactuals(flagged, bundle.predict_proba, bundle.stats,
                                   bundle.decision_threshold, max_changes)
    # Ablations: which action types are responsible for the headline numbers?
    res["ablations"] = {}
    for label, kw in (("without_discounts", dict(drop_discounts=True)),
                      ("without_contract_change", dict(drop_contract=True)),
                      ("without_discounts_and_contract_change", dict(drop_discounts=True, drop_contract=True))):
        with restricted_actions(**kw):
            r = evaluate_counterfactuals(flagged, bundle.predict_proba, bundle.stats,
                                         bundle.decision_threshold, max_changes)
        res["ablations"][label] = {k: r[k] for k in KEYS}
    res["decision_threshold"] = bundle.decision_threshold
    res["model"] = bundle.name
    res["seconds"] = round(time.time() - t0, 1)
    res["limitations"] = [
        "Scenarios are model-based hypotheticals; the dataset is observational so the model's response "
        "to a change is an association, not a proven causal effect.",
        "Add-on prices are estimated with a linear fit of monthly charges, not real price lists.",
        "Retention offers (discounts, incentives) cost money; this evaluation ignores cost and customer acceptance.",
        "Contract / payment changes keep tenure and billing history fixed; real customers may behave differently after switching.",
    ]
    (config.REPORTS_DIR / "counterfactual_evaluation.json").write_text(json.dumps(res, indent=2))
    for k, v in res.items():
        if k not in ("limitations", "ablations"):
            print(f"  {k}: {v}")
    print("  ablations:", json.dumps(res["ablations"], indent=2))
    return res


if __name__ == "__main__":
    main()
