"""Page 8 - Can this prediction be trusted? Conformal prediction, unusual-input detection and model agreement."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src import config
from src.inference import customer_frame
from src.reliability import CONFIDENCE_LEVELS, DEFAULT_CONFIDENCE, K_NEIGHBOURS, MIN_AGREEMENT, UNUSUAL_PERCENTILE
from src.ui import (RELIABILITY_COLORS, customer_selector, get_bundle, get_json, get_reliability_checker, need_models,
                    page_header, reliability_badge, style_fig, validated)

page_header("Prediction Reliability", "Three checks that show when a prediction can be trusted and when a person should look")
if not need_models():
    st.stop()

bundle = get_bundle()
checker = get_reliability_checker()
tab_one, tab_eval, tab_how = st.tabs(["Check a customer", "Does it work?", "Methodology"])

# =============================================================== one customer
with tab_one:
    cust, label, row = customer_selector("rel")
    if not validated(cust):
        st.stop()
    confidence = st.select_slider("Confidence level for the prediction set", CONFIDENCE_LEVELS, DEFAULT_CONFIDENCE,
                                  format_func=lambda c: f"{c:.0%}", key="rel_conf",
                                  help="Higher = the true outcome is inside the set more often, but more customers are 'uncertain'.")
    frame = customer_frame(cust)
    r = checker.assess(frame, bundle.name, bundle.decision_threshold, confidence).iloc[0]
    limit = checker.a["distance_limit"]

    st.divider()
    st.markdown(f"### {'Likely to churn' if r['flag'] else 'Likely to stay'} ({r['probability']:.1%} churn probability)")
    st.markdown(reliability_badge(r["reliability"]), unsafe_allow_html=True)
    st.write({"High": "All checks support this prediction.",
              "Moderate": "One check does not support this prediction. Treat it with some caution.",
              "Low": "Do not act on this prediction alone. Have a person review the customer."}[r["reliability"]])

    c1, c2, c3 = st.columns(3)
    with c1:
        st.metric("1. Prediction set", {"Uncertain": "Stay or Churn", "Neither": "Neither fits"}.get(r["conformal"], r["conformal"] + " only"))
        st.caption({"Uncertain": f"At {confidence:.0%} confidence the model cannot rule out either outcome.",
                    "Neither": "This score is not typical of past churners or of past stayers.",
                    }.get(r["conformal"], f"At {confidence:.0%} confidence only one outcome is plausible.")
                   + f" p-values: stay {r['p_stay']:.3f}, churn {r['p_churn']:.3f}.")
    with c2:
        st.metric("2. Similarity to training data", "Unusual" if r["unusual"] else "Familiar")
        st.caption(f"Distance to the {K_NEIGHBOURS} most similar training customers: {r['distance']:.2f} "
                   f"(typical {checker.a['distance_typical']:.2f}, unusual above {limit:.2f}).")
    with c3:
        st.metric("3. Model agreement", f"{r['agreement']} of 5")
        st.caption(f"Number of models giving the same churn flag as the {bundle.name}. At least {MIN_AGREEMENT} are needed to pass.")

    names = list(checker.models)
    fig = go.Figure(go.Bar(x=names, y=[r[f"p[{n}]"] * 100 for n in names],
                           marker_color=[config.COLOR_CHURNED if r[f"flag[{n}]"] else config.COLOR_RETAINED for n in names],
                           text=[f"{r[f'p[{n}]']:.1%}" for n in names], textposition="outside",
                           hovertemplate="%{x}: %{y:.1f}%<extra></extra>"))
    fig.update_layout(title="Churn probability from each model (orange = flags churn at its own threshold)",
                      yaxis_title="Churn probability (%)", xaxis_title="Model",
                      yaxis_range=[0, max(r[f"p[{n}]"] for n in names) * 125 + 2])
    st.plotly_chart(style_fig(fig, 340), width="stretch")

    near = checker.similar_customers(frame)
    st.markdown(f"**Most similar training customers:** {int(near[config.TARGET].sum())} of {len(near)} churned")
    near[config.TARGET] = near[config.TARGET].map({0: "Stayed", 1: "Churned"})
    st.dataframe(near.rename(columns={config.TARGET: "Real outcome", "distance": "Distance"}).round(2), width="stretch", hide_index=True)

# =============================================================== evaluation
with tab_eval:
    ev = get_json("reliability_evaluation.json")
    if not ev:
        st.info("Run `python -m src.reliability` to create the evaluation.")
    else:
        st.caption(f"Measured on {ev['n_test']:,} held-out test customers with each model's tuned threshold. Model: {bundle.name}.")
        v = pd.DataFrame(ev["verdict"][bundle.name]).dropna()
        fig = go.Figure(go.Bar(x=v["reliability"], y=v["accuracy"] * 100,
                               marker_color=[RELIABILITY_COLORS.get(k, config.COLOR_NEUTRAL) for k in v["reliability"]],
                               text=[f"{a:.1%}<br>{n:,} customers" for a, n in zip(v["accuracy"], v["customers"])],
                               textposition="outside"))
        fig.update_layout(title="Are 'High reliability' predictions really more accurate?", yaxis_title="Accuracy (%)",
                          xaxis_title="Reliability verdict (90% confidence level)", yaxis_range=[0, 110])
        st.plotly_chart(style_fig(fig, 380), width="stretch")

        st.markdown("**Prediction sets: promised versus measured coverage**")
        t = pd.DataFrame(ev["conformal"][bundle.name])
        t.columns = ["Promised coverage", "Measured coverage", "Among churners", "Among stayers", "Customers with one clear answer",
                     "Accuracy when clear", "Model accuracy when not clear"]
        st.dataframe(t.style.format("{:.1%}"), width="stretch", hide_index=True)
        st.caption("Coverage = how often the true outcome is inside the prediction set. Measured values should be close to the promise.")

        u = ev["unusual_input"]
        st.markdown("**Unusual-input detector**")
        a, b, c = st.columns(3)
        a.metric("Real customers flagged", f"{u['false_alarm_rate_on_real_test_customers']:.1%}", help="Should be close to 1%.")
        b.metric("Extreme values detected", f"{u['extreme_values']['detected']:.1%}",
                 help="Artificial customers with 90-120 months tenure and $150-300 monthly bills, beyond anything in the data.")
        c.metric("Scrambled profiles detected", f"{u['shuffled_attributes']['detected']:.1%}",
                 help="Real attribute values randomly mixed between customers, giving unrealistic combinations.")
        st.caption("The two artificial groups are used only for this test. They were never used for training.")

# =============================================================== methodology
with tab_how:
    st.markdown(f"""
**Why?** A churn probability alone does not say whether the model has enough evidence for *this* customer.

1. **Conformal prediction.** For each outcome we compare the customer's score with past customers who really had that outcome.
   If fewer than 10% of real churners had a score this low, "churn" is ruled out at 90% confidence. The same is done for "stay". One outcome left
   means a clear answer; two mean uncertain. It is done separately for churners and stayers because churners are the minority.
2. **Unusual input.** The average distance to the {K_NEIGHBOURS} most similar training customers. Above the {UNUSUAL_PERCENTILE}th percentile of the
   training customers' own distances, the model is guessing outside its experience.
3. **Model agreement.** Five different algorithms rarely make the same mistake for the same reason, so disagreement is a warning.

**Verdict.** *High*: the set contains only the predicted outcome, at least {MIN_AGREEMENT} of 5 models agree and the input is familiar.
*Low*: the input is unusual, or checks 1 and 3 both fail. *Moderate*: everything else.

**Limits.** The past scores are out-of-fold training predictions while the final model is refitted on all training rows, so the coverage promise is
approximate and is checked on the test set. It holds on average, not for each individual, and only while customers resemble the training data.

**References.** Vovk, Gammerman and Shafer (2005), *Algorithmic Learning in a Random World*; Angelopoulos and Bates (2023), *Conformal
Prediction: A Gentle Introduction*; Ramaswamy, Rastogi and Shim (2000), *Efficient Algorithms for Mining Outliers from Large Data Sets*.
""")
