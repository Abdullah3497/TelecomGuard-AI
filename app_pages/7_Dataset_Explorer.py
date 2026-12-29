"""Page 7 - Dataset explorer with filters, statistics and interactive charts."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from src import config
from src.ui import get_data, page_header, rate_bar, style_fig

page_header("Dataset Explorer", "Browse, filter and visualise the 7,043 real customer records")
df = get_data()
df["Status"] = df[config.TARGET].map({0: "Retained", 1: "Churned"})
colour_map = {"Retained": config.COLOR_RETAINED, "Churned": config.COLOR_CHURNED}

with st.container(border=True):
    st.markdown("**Filters**")
    f1, f2, f3 = st.columns(3)
    contract = f1.multiselect("Contract", sorted(df["Contract"].unique()), default=sorted(df["Contract"].unique()))
    internet = f2.multiselect("Internet service", sorted(df["InternetService"].unique()), default=sorted(df["InternetService"].unique()))
    payment = f3.multiselect("Payment method", sorted(df["PaymentMethod"].unique()), default=sorted(df["PaymentMethod"].unique()))
    f4, f5, f6 = st.columns(3)
    tenure = f4.slider("Tenure (months)", 0, int(df["tenure"].max()), (0, int(df["tenure"].max())))
    monthly = f5.slider("Monthly charges ($)", float(df["MonthlyCharges"].min()), float(df["MonthlyCharges"].max()),
                        (float(df["MonthlyCharges"].min()), float(df["MonthlyCharges"].max())))
    status = f6.multiselect("Customer status", ["Retained", "Churned"], default=["Retained", "Churned"])

view = df[df["Contract"].isin(contract) & df["InternetService"].isin(internet) & df["PaymentMethod"].isin(payment)
          & df["tenure"].between(*tenure) & df["MonthlyCharges"].between(*monthly) & df["Status"].isin(status)]

if view.empty:
    st.warning("No customers match these filters.")
    st.stop()

s1, s2, s3, s4, s5 = st.columns(5)
s1.metric("Customers shown", f"{len(view):,}", f"{len(view) / len(df):.0%} of all")
s2.metric("Churn rate", f"{view[config.TARGET].mean():.1%}", f"{(view[config.TARGET].mean() - df[config.TARGET].mean()) * 100:+.1f} pp vs all", delta_color="inverse")
s3.metric("Avg tenure", f"{view['tenure'].mean():.1f} months")
s4.metric("Avg monthly charges", f"${view['MonthlyCharges'].mean():.2f}")
s5.metric("Avg total charges", f"${view['TotalCharges'].mean():,.0f}")

st.subheader("Data preview")
st.dataframe(view.drop(columns=["Status"]).head(500), width="stretch", hide_index=True, height=300)
st.caption(f"Showing the first {min(500, len(view))} of {len(view):,} matching rows.")
st.download_button("Download filtered data (CSV)", view.drop(columns=["Status"]).to_csv(index=False).encode(),
                   file_name="telco_filtered.csv", mime="text/csv")
with st.expander("Summary statistics"):
    st.dataframe(view[["tenure", "MonthlyCharges", "TotalCharges"]].describe().round(2), width="stretch")

st.subheader("Interactive charts")
t1, t2, t3 = st.tabs(["Churn rate by category", "Distribution", "Tenure vs monthly charges"])
with t1:
    cat_cols = ["Contract", "InternetService", "PaymentMethod", "PaperlessBilling", "gender", "Partner", "Dependents",
                "SeniorCitizen", "PhoneService", "MultipleLines", *config.ADDON_SERVICES]
    col = st.selectbox("Group customers by", cat_cols)
    st.plotly_chart(rate_bar(view, col, None, f"Churn rate by {col} (filtered customers)"), width="stretch")
with t2:
    num = st.selectbox("Numeric variable", ["tenure", "MonthlyCharges", "TotalCharges"])
    fig = px.histogram(view, x=num, color="Status", nbins=40, barmode="overlay", opacity=0.65, color_discrete_map=colour_map)
    fig.update_layout(title=f"Distribution of {num} by customer status", xaxis_title=num, yaxis_title="Number of customers")
    st.plotly_chart(style_fig(fig, 400), width="stretch")
with t3:
    sample = view.sample(n=min(2500, len(view)), random_state=config.RANDOM_STATE)
    fig = px.scatter(sample, x="tenure", y="MonthlyCharges", color="Status", opacity=0.55, color_discrete_map=colour_map,
                     hover_data=[config.ID_COL, "Contract", "InternetService"])
    fig.update_layout(title="Tenure vs monthly charges (random sample of up to 2,500 filtered customers)",
                      xaxis_title="Tenure (months)", yaxis_title="Monthly charges ($)")
    st.plotly_chart(style_fig(fig, 430), width="stretch")
