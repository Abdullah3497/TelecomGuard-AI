"""Page 2 - Customer prediction: live churn probability, risk band and a plain-language explanation."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import streamlit as st

from src import config
from src.inference import customer_frame, predict_customer
from src.ui import (customer_selector, get_bundle, get_explainer, get_reliability_checker, need_models, page_header,
                    probability_gauge, readable_label, reliability_badge, risk_badge, validated)

page_header("Customer Prediction", "Score a customer with the trained model - predictions update as you edit")
if not need_models():
    st.stop()

bundle = get_bundle()
cust, label, row = customer_selector("pred")

if not validated(cust):
    st.info("Fix the highlighted input problems to see a prediction.")
    st.stop()

result = predict_customer(bundle, cust)
p, risk = result["probability"], result["risk"]

st.divider()
g, info = st.columns([1, 1.15])
with g:
    st.plotly_chart(probability_gauge(p, bundle), width="stretch")
    st.caption(f"Black line = churn-flag threshold ({bundle.decision_threshold:.0%}). "
               f"Colour bands: Low < {bundle.t_low:.0%}, Medium, High >= {bundle.t_high:.0%}.")
with info:
    verdict = "Likely to churn" if result["prediction"] else "Likely to stay"
    st.markdown(f"### {verdict}")
    st.markdown(risk_badge(risk), unsafe_allow_html=True)
    m1, m2 = st.columns(2)
    m1.metric("Churn probability", f"{p:.1%}")
    m2.metric("Range of this band", {"Low Risk": "< " + f"{bundle.t_low:.0%}",
                                                        "Medium Risk": f"{bundle.t_low:.0%}-{bundle.t_high:.0%}",
                                                        "High Risk": ">= " + f"{bundle.t_high:.0%}"}[risk],
              help="Calibrated probability range of this risk band.")
    if row is not None:
        actual = "Churned" if row[config.TARGET] == 1 else "Retained"
        split = "held-out test set" if row["split"] == "test" else "training set"
        st.markdown(f"**Actual outcome in the dataset:** {actual} ({split})")
    rel = get_reliability_checker().assess(result["frame"], bundle.name, bundle.decision_threshold).iloc[0]
    st.markdown(reliability_badge(rel["reliability"]), unsafe_allow_html=True)
    st.caption(f"{rel['agreement']} of 5 models agree. See the Prediction Reliability page for the checks behind this.")

# ---- plain-language explanation from SHAP --------------------------------------------------------
st.subheader("Why this prediction?")
explainer = get_explainer()
expl = explainer.explain_customer(result["frame"])
t = expl["grouped"]      # one row per attribute
up = t[t["shap"] > 0].head(3)
down = t[t["shap"] < 0].head(3)

threshold_txt = (f"above the {bundle.decision_threshold:.0%} churn-flag threshold" if p >= bundle.decision_threshold
                 else f"below the {bundle.decision_threshold:.0%} churn-flag threshold")
st.markdown(f"The model ({bundle.name}) estimates a **{p:.1%}** probability that this customer will leave. "
            f"That is {threshold_txt} and falls in the **{risk}** band.")

c_up, c_down = st.columns(2)
with c_up:
    st.markdown("**Factors raising churn risk**")
    if up.empty:
        st.write("None - no factor pushes this customer towards churn.")
    for r in up.itertuples():
        st.markdown(f"- {readable_label(r.feature, r.group, cust)}  ({r.shap:+.3f})")
with c_down:
    st.markdown("**Factors lowering churn risk**")
    if down.empty:
        st.write("None - no factor protects this customer.")
    for r in down.itertuples():
        st.markdown(f"- {readable_label(r.feature, r.group, cust)}  ({r.shap:+.3f})")
st.caption(f"Numbers are SHAP contributions to the model's raw score ({expl['unit']}); see the Explainable AI page "
           "for the full waterfall. Probabilities are calibrated estimates, not certainties.")
