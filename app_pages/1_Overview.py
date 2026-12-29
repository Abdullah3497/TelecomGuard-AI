"""Page 1 - Overview dashboard (all numbers computed from the real dataset)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src import config
from src.ui import get_data, page_header, rate_bar, style_fig

page_header("Overview", "Customer base and churn at a glance - IBM Telco Customer Churn dataset")

df = get_data()
total = len(df)
churned = int(df[config.TARGET].sum())
retained = total - churned

c1, c2, c3, c4 = st.columns(4)
c1.metric("Total customers", f"{total:,}")
c2.metric("Churned customers", f"{churned:,}")
c3.metric("Retained customers", f"{retained:,}")
c4.metric("Overall churn rate", f"{churned / total:.1%}")

left, right = st.columns([1, 1.4])
with left:
    fig = go.Figure(go.Pie(labels=["Retained", "Churned"], values=[retained, churned], hole=0.58,
                           marker_colors=[config.COLOR_RETAINED, config.COLOR_CHURNED],
                           textinfo="label+percent", sort=False,
                           hovertemplate="%{label}: %{value:,} customers<extra></extra>"))
    fig.update_layout(title="Churn distribution", showlegend=False,
                      annotations=[dict(text=f"{churned / total:.1%}<br>churned", x=0.5, y=0.5, showarrow=False, font_size=18)])
    st.plotly_chart(style_fig(fig, 360), width="stretch")
with right:
    st.plotly_chart(rate_bar(df, "Contract", ["Month-to-month", "One year", "Two year"],
                             "Churn rate by contract type", 360), width="stretch")

a, b = st.columns(2)
with a:
    d = df.copy()
    d["Tenure group (months)"] = pd.cut(d["tenure"], [-1, 6, 12, 24, 48, 72], labels=["0-6", "7-12", "13-24", "25-48", "49-72"])
    g = d.groupby("Tenure group (months)", observed=True)[config.TARGET].mean() * 100
    fig = go.Figure(go.Scatter(x=g.index.astype(str), y=g.values, mode="lines+markers+text",
                               text=[f"{v:.1f}%" for v in g.values], textposition="top center",
                               line=dict(color=config.COLOR_CHURNED, width=3), marker=dict(size=9)))
    fig.update_layout(title="Churn rate by tenure", xaxis_title="Tenure group (months)", yaxis_title="Churn rate (%)",
                      yaxis_range=[0, g.max() * 1.25])
    st.plotly_chart(style_fig(fig), width="stretch")
with b:
    st.plotly_chart(rate_bar(df, "InternetService", ["Fiber optic", "DSL", "No"], "Churn rate by internet service"),
                    width="stretch")

st.plotly_chart(rate_bar(df, "PaymentMethod", None, "Churn rate by payment method", 320), width="stretch")

# ---- insights computed from the data -------------------------------------------------
st.subheader("Business insights")
r_contract = df.groupby("Contract")[config.TARGET].mean()
r_pay = df.groupby("PaymentMethod")[config.TARGET].mean()
r_net = df.groupby("InternetService")[config.TARGET].mean()
new_high = df[(df["tenure"] <= 12) & (df["MonthlyCharges"] >= 70)]
med = df.groupby(config.TARGET)["MonthlyCharges"].median()
st.markdown(f"""
- **Contract type is the clearest dividing line.** Month-to-month customers churn at **{r_contract['Month-to-month']:.1%}**, versus **{r_contract['Two year']:.1%}** on two-year contracts.
- **The first year is the riskiest.** Customers with 12 months of tenure or less churn at **{df.loc[df['tenure'] <= 12, config.TARGET].mean():.1%}**; new customers paying $70+ per month churn at **{new_high[config.TARGET].mean():.1%}** (n = {len(new_high):,}).
- **Fiber optic customers leave more often** ({r_net['Fiber optic']:.1%}) than DSL customers ({r_net['DSL']:.1%}), and churners pay more (median ${med[1]:.2f} vs ${med[0]:.2f} per month).
- **Electronic-check payers churn at {r_pay['Electronic check']:.1%}**, compared with {r_pay.drop('Electronic check').min():.1%}-{r_pay.drop('Electronic check').max():.1%} for other payment methods.
- **Class imbalance:** about {retained / churned:.1f} retained customers for every churner, so accuracy alone is a misleading measure of model quality.
""")
st.caption("These are associations in historical data, not proof of cause.")
