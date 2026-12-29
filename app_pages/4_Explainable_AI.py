"""Page 4 - Explainable AI with SHAP (global and individual)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src import config
from src.explainability import global_effect_summary, importance_figure, summary_plot_file, waterfall_figure
from src.inference import customer_frame
from src.ui import (customer_selector, get_bundle, get_data, get_explainer, get_global_shap, need_models,
                    page_header, probability_gauge, readable_label, style_fig, validated)

page_header("Explainable AI", "SHAP shows which features push each prediction towards churn or towards staying")
if not need_models():
    st.stop()

bundle = get_bundle()
explainer = get_explainer()
tab_global, tab_ind, tab_how = st.tabs(["Global explanation", "Individual customer", "Methodology"])

# =============================================================== global
with tab_global:
    cache = get_global_shap()
    st.caption(f"SHAP values of the {bundle.name} for {len(cache['ids']):,} held-out test customers. "
               f"Units: {cache['unit']} of the model's raw churn score. Largest additivity error: {cache['additivity_max_error']:.1e}.")
    per_col, per_group = explainer.global_importance(cache["values"])
    c1, c2 = st.columns([1.1, 1])
    with c1:
        st.plotly_chart(importance_figure(per_group), width="stretch")
    with c2:
        st.markdown("**SHAP summary plot** - each dot is one customer; colour shows the feature value (red = high), "
                    "horizontal position shows the push towards churn (right) or staying (left).")
        st.image(str(summary_plot_file(bundle)), width="stretch")

    st.subheader("How the key variables influence churn")
    for text in global_effect_summary(cache).values():
        st.markdown(f"- {text}")

    st.subheader("Dependence plot")
    num_cols = {"Tenure (months)": "tenure", "Monthly charges": "MonthlyCharges", "Total charges": "TotalCharges"}
    pick = st.selectbox("Numeric feature", list(num_cols))
    col = num_cols[pick]
    data = get_data().set_index(config.ID_COL).loc[cache["ids"]]
    idx = cache["feature_names"].index(col)
    contract = data["Contract"].to_numpy()
    fig = go.Figure()
    palette = {"Month-to-month": "#f47230", "One year": "#257de0", "Two year": "#00b894"}
    for k, colr in palette.items():
        m = contract == k
        fig.add_trace(go.Scatter(x=data.loc[m, col], y=cache["values"][m, idx], mode="markers", name=k,
                                 marker=dict(color=colr, size=6, opacity=0.65)))
    fig.add_hline(y=0, line_color="#999999", line_width=1)
    fig.update_layout(title=f"SHAP value of {pick} vs its value", xaxis_title=pick,
                      yaxis_title=f"SHAP value ({cache['unit']})", legend_title="Contract")
    st.plotly_chart(style_fig(fig, 400), width="stretch")
    st.caption("Points above zero push the prediction towards churn; below zero towards staying. "
               "Colouring by contract type shows that the same tenure matters differently across contracts.")

# =============================================================== individual
with tab_ind:
    cust, label, row = customer_selector("xai")
    if not validated(cust):
        st.stop()
    frame = customer_frame(cust)
    p = float(bundle.predict_proba(frame)[0])
    raw = float(bundle.predict_raw(frame)[0])
    expl = explainer.explain_customer(frame)
    t = expl["grouped"]      # one row per attribute

    left, right = st.columns([1, 1.5])
    with left:
        st.plotly_chart(probability_gauge(p, bundle), width="stretch")
        st.metric("Model raw score", f"{raw:.3f}" if expl["unit"] == "probability" else f"{expl['model_output']:.3f}",
                  help="The quantity SHAP decomposes. The calibrated probability is a monotonic transform of it.")
        st.caption(f"base value {expl['base_value']:.3f} + sum of SHAP values = {expl['base_value'] + t['shap'].sum():.3f} "
                   f"(model output {expl['model_output']:.3f}; difference {expl['additivity_error']:.1e}).")
    with right:
        st.plotly_chart(waterfall_figure(expl, 10), width="stretch")

    up = t[t["shap"] > 0].head(6).copy()
    down = t[t["shap"] < 0].head(6).copy()
    for d in (up, down):
        d["Feature"] = [readable_label(r.feature, r.group, cust) for r in d.itertuples()]
        d["SHAP"] = d["shap"].round(4)
    c1, c2 = st.columns(2)
    with c1:
        st.markdown("**Pushing towards churn**")
        st.dataframe(up[["Feature", "SHAP"]], width="stretch", hide_index=True)
    with c2:
        st.markdown("**Reducing churn risk**")
        st.dataframe(down[["Feature", "SHAP"]], width="stretch", hide_index=True)
    st.caption("Explanations describe how the model reached its score; they show association in the training data, not causes.")

# =============================================================== methodology
with tab_how:
    st.markdown(f"""
**What SHAP does.** SHAP assigns every feature a *Shapley value*: its average marginal contribution to the prediction over all
possible orders in which the features could be added. For one customer: `model output = base value + sum of SHAP values`,
so every explanation adds up exactly to what the model predicted (the app checks this).

**Explainer used here: `{type(explainer.explainer).__name__}`** for the {bundle.name} chosen in the sidebar. Tree models use the exact
TreeExplainer, logistic regression the LinearExplainer and the SVM the (slow, approximate) model-agnostic KernelExplainer.

**Features and names.** The model sees scaled numbers and one-hot columns (for example `Contract_Month-to-month`).
SHAP is computed on exactly that matrix and the columns are mapped back to readable names. In the bar chart and the
individual explanations, one-hot columns are summed back to their original feature so a variable like *Contract* appears once.

**Units.** SHAP explains the model's raw output ({explainer.unit}). The probability shown elsewhere is the calibrated version
of the same score (Platt scaling), which is monotonic, so the order and sign of feature effects are unchanged.

**Limits.** SHAP explains the model, not the world: correlated features (tenure and total charges) share credit, and the
dataset is observational, so a feature that raises predicted churn is not proven to cause it.
""")
