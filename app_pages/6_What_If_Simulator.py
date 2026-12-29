"""Page 6 - What-if / counterfactual simulator."""
import hashlib
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src import config
from src.counterfactual import IMMUTABLE, generate_counterfactuals, plausibility_issues, simulate
from src.inference import VALID_VALUES, customer_frame, validate_customer
from src.ui import (customer_selector, get_bundle, get_json, need_models, page_header, probability_gauge,
                    risk_badge, style_fig, validated)

page_header("What-if Simulator", "Change actionable attributes and see how the model's churn probability responds")
if not need_models():
    st.stop()

bundle = get_bundle()
base_cust, label, row = customer_selector("wi")
if not validated(base_cust):
    st.stop()
base = customer_frame(base_cust).iloc[0]
# The widget keys depend on the whole profile: if the base customer is edited, the scenario restarts from the new
# values instead of keeping old ones (which would look like changes the user never made).
key = "wi_" + hashlib.md5(base.to_json().encode()).hexdigest()[:12]

st.markdown('<div class="tg-note"><b>Hypothetical scenarios only.</b> These results show how the <i>model</i> responds to '
            'changes. They are not guaranteed real-world outcomes, and tenure and other history cannot be altered.</div>',
            unsafe_allow_html=True)

with st.expander("Attributes that stay fixed (immutable)"):
    st.dataframe(base[IMMUTABLE].astype(str).to_frame("value"), width="stretch")

# ---- scenario controls -----------------------------------------------------------------------------------
st.subheader("Adjust the customer")
a, b, c = st.columns(3)
changes = {}


def pick(col, label_txt, options, container):
    cur = base[col]
    new = container.selectbox(label_txt, options, index=options.index(cur), key=f"{key}_{col}")
    if new != cur:
        changes[col] = new
    return new


with a:
    st.markdown("**Contract and billing**")
    pick("Contract", "Contract", VALID_VALUES["Contract"], a)
    pick("PaymentMethod", "Payment method", VALID_VALUES["PaymentMethod"], a)
    pick("PaperlessBilling", "Paperless billing", ["Yes", "No"], a)
with b:
    st.markdown("**Internet and phone**")
    if base["InternetService"] == "No":
        b.caption("Internet service: none (adding a new line of service is not simulated)")
    else:
        pick("InternetService", "Internet service", ["DSL", "Fiber optic"], b)
    if base["PhoneService"] == "Yes":
        pick("MultipleLines", "Multiple lines", ["Yes", "No"], b)
    else:
        b.caption("Multiple lines: not applicable (no phone service)")
with c:
    st.markdown("**Optional services**")
    if base["InternetService"] == "No":
        c.caption("Add-on services require internet service.")
    else:
        for s in config.ADDON_SERVICES:
            pick(s, s, ["Yes", "No"], c)

st.markdown("**Monthly charges**")
auto = st.checkbox("Update monthly charges automatically from estimated service prices", value=True, key=f"{key}_auto")
if auto:
    st.caption("Adding or removing a service changes the bill by its estimated price (a linear fit on training data).")
    disc = st.slider("Optional promotional discount on the monthly charge (%)", 0, 30, 0, 5, key=f"{key}_disc")
else:
    disc = 0
    manual = st.number_input("Monthly charges ($)", 0.0, 500.0, float(base["MonthlyCharges"]), 0.5, key=f"{key}_manual")
    if abs(manual - base["MonthlyCharges"]) > 1e-9:
        changes["MonthlyCharges"] = float(manual)

if changes or disc:
    try:
        sim = simulate(base, changes, bundle.predict_proba, bundle.stats, bundle.decision_threshold, auto_price=auto)
        if disc:
            sim_frame = sim["simulated"].copy()
            sim_frame["MonthlyCharges"] = round(sim_frame["MonthlyCharges"] * (1 - disc / 100), 2)
            p1 = float(bundle.predict_proba(sim_frame.to_frame().T)[0])
            sim.update(simulated=sim_frame, new_probability=p1, change=p1 - sim["original_probability"],
                       changed_columns=sorted(set(sim["changed_columns"]) | {"MonthlyCharges"}))
            sim["plausibility_issues"] = plausibility_issues(sim_frame, bundle.stats)
    except ValueError as e:
        st.error(str(e))
        st.stop()
else:
    sim = simulate(base, {}, bundle.predict_proba, bundle.stats, bundle.decision_threshold)
    st.info("Change one or more attributes above to run a simulation. Showing the unchanged customer.")

p0, p1 = sim["original_probability"], sim["new_probability"]
r0, r1 = bundle.risk_category(p0), bundle.risk_category(p1)

# ---- results --------------------------------------------------------------------------------------------------
st.divider()
m1, m2, m3 = st.columns(3)
m1.metric("Original churn probability", f"{p0:.1%}")
m2.metric("Simulated churn probability", f"{p1:.1%}", delta=f"{(p1 - p0) * 100:+.1f} pp", delta_color="inverse")
m3.metric("Change in probability", f"{(p1 - p0) * 100:+.1f} percentage points")
k1, k2 = st.columns(2)
k1.markdown("Original risk: " + risk_badge(r0), unsafe_allow_html=True)
k2.markdown("Simulated risk: " + risk_badge(r1), unsafe_allow_html=True)

g1, g2 = st.columns(2)
with g1:
    fig = go.Figure(go.Bar(x=["Original", "Simulated"], y=[p0 * 100, p1 * 100],
                           marker_color=[config.COLOR_CHURNED, config.COLOR_RETAINED],
                           text=[f"{p0:.1%}", f"{p1:.1%}"], textposition="outside"))
    fig.add_hline(y=bundle.decision_threshold * 100, line_dash="dash", line_color="#191919",
                  annotation_text=f"Churn-flag threshold {bundle.decision_threshold:.0%}", annotation_position="top left")
    fig.update_layout(title="Churn probability: original vs simulated", yaxis_title="Churn probability (%)",
                      xaxis_title="Scenario", yaxis_range=[0, max(p0, p1, bundle.t_high) * 100 * 1.25])
    st.plotly_chart(style_fig(fig, 360), width="stretch")
with g2:
    changed = [col for col in sim["changed_columns"]]
    if changed:
        tbl = pd.DataFrame({"Attribute": changed, "Original": [str(sim["original"][c]) for c in changed],
                            "Simulated": [str(sim["simulated"][c]) for c in changed]})
        st.markdown("**What changed**")
        st.dataframe(tbl, width="stretch", hide_index=True)
    else:
        st.markdown("**What changed**")
        st.write("Nothing yet.")
    if sim["plausibility_issues"]:
        for issue in sim["plausibility_issues"]:
            st.warning(f"Plausibility: {issue}")
    elif changed:
        st.caption("Plausibility checks passed: the simulated profile is consistent and resembles real customers.")

# ---- automatic suggestions --------------------------------------------------------------------------------------
st.divider()
st.subheader("Suggested changes (automatic counterfactual search)")
st.caption("The search tries every combination of up to three realistic actions on the ORIGINAL customer, re-scores each with "
           "the model, and ranks them by probability reduction. Only plausible scenarios are listed.")


@st.cache_data(show_spinner="Searching counterfactual scenarios ...")
def suggest(cust_json: str, model_name: str, threshold: float) -> pd.DataFrame:
    # model_name and threshold are part of the cache key, so results follow the sidebar settings
    cust = pd.Series(json.loads(cust_json))
    b = get_bundle()
    res = generate_counterfactuals(cust, b.predict_proba, b.stats, b.decision_threshold, max_changes=3)
    return res.drop(columns=["_profile"]) if not res.empty else res


sug = suggest(json.dumps({k: (v.item() if hasattr(v, "item") else v) for k, v in base.items()}), bundle.name, bundle.decision_threshold)
if sug.empty:
    st.write("No candidate actions for this customer.")
else:
    sug = sug[sug["plausible"]]
    max_n = st.radio("Maximum number of changes", [1, 2, 3], index=1, horizontal=True, key=f"{key}_maxn")
    top = sug[sug["n_changes"] <= max_n].head(8).copy()
    if top.empty or top["change"].iloc[0] >= 0:
        st.write("No plausible change lowers this customer's predicted churn probability.")
    else:
        fig = go.Figure(go.Bar(x=top["change"] * 100, y=top["changes"], orientation="h",
                               marker_color=[config.COLOR_RETAINED if v < 0 else config.COLOR_CHURNED for v in top["change"]],
                               hovertemplate="%{y}<br>%{x:+.1f} pp<extra></extra>"))
        fig.update_yaxes(autorange="reversed")
        fig.update_layout(title="Largest model-estimated reductions in churn probability",
                          xaxis_title="Change in churn probability (percentage points)", yaxis_title="Changes")
        st.plotly_chart(style_fig(fig, 420), width="stretch")
        out = top[["changes", "n_changes", "original_probability", "new_probability", "change", "new_monthly_charges", "flips_to_non_churn"]].copy()
        out.columns = ["Changes", "# changes", "Original", "New", "Change", "New monthly $", "Drops below flag threshold"]
        st.dataframe(out.style.format({"Original": "{:.1%}", "New": "{:.1%}", "Change": "{:+.1%}", "New monthly $": "${:.2f}"}),
                     width="stretch", hide_index=True)

# ---- how good is the counterfactual engine ----------------------------------------------------------------------------
ev = get_json("counterfactual_evaluation.json")
if ev:
    with st.expander("How reliable is the counterfactual search? (evaluation on held-out customers)"):
        e1, e2, e3, e4 = st.columns(4)
        e1.metric("Validity", f"{ev['validity_crosses_threshold']:.1%}",
                  help="Customers flagged as churners for whom some scenario of <=3 changes drops the probability below the churn-flag threshold.")
        e2.metric("Actionability", f"{ev['actionability_scenarios_only_actionable']:.1%}",
                  help="Scenarios that changed only actionable attributes.")
        e3.metric("Sparsity", f"{ev['sparsity_mean_changes_to_flip']:.2f} changes",
                  help="Average number of changes in the smallest scenario that crosses the threshold.")
        e4.metric("Plausibility", f"{ev['plausibility_all_scenarios']:.1%}",
                  help="Generated scenarios passing the realism rules.")
        st.caption(f"Evaluated on {ev['customers_evaluated']} test customers flagged by the {ev['model']}. "
                   f"Median best reduction: {ev['median_best_reduction_pp']:.1f} percentage points. "
                   f"Immutable-attribute violations: {ev['immutable_attribute_violations']}.")
        ab = ev.get("ablations", {})
        if ab:
            nc = ab["without_contract_change"]
            nd = ab["without_discounts"]
            st.markdown(f"**Which actions drive these numbers?** Without discounts, validity stays {nd['validity_crosses_threshold']:.1%} "
                        f"(plausibility rises to {nd['plausibility_all_scenarios']:.1%}). Without contract changes, validity falls to "
                        f"{nc['validity_crosses_threshold']:.1%} and the median best reduction to {nc['median_best_reduction_pp']:.1f} pp: "
                        "the headline is mostly the effect of moving customers to longer contracts, which a customer may not accept.")
        for lim in ev["limitations"]:
            st.markdown(f"- {lim}")
