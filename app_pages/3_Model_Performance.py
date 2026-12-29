"""Page 3 - Model comparison, ROC curves, confusion matrices and the selected model."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots
from sklearn.metrics import confusion_matrix, roc_auc_score, roc_curve

from src import config
from src.evaluate import compute_metrics
from src.ui import get_bundle, get_data, get_test_predictions, need_models, page_header, style_fig

page_header("Model Performance", "Five algorithms trained on the same stratified split and evaluated on the held-out test set")
if not need_models():
    st.stop()

bundle = get_bundle()
stay_rate = 1 - get_data()[config.TARGET].mean()
table = pd.read_csv(config.REPORTS_DIR / "model_comparison.csv")
cv = pd.read_csv(config.REPORTS_DIR / "cv_oof_metrics.csv")
imb = pd.read_csv(config.REPORTS_DIR / "imbalance_comparison.csv")

# ---- selected model -------------------------------------------------------------------------------
sel = table[table["Selected"]].iloc[0]
st.success(f"**Final model chosen for this project: {sel['Model']}**  -  recall {sel['Recall']:.3f}, precision {sel['Precision']:.3f}, "
           f"F1 {sel['F1']:.3f}, ROC-AUC {sel['ROC_AUC']:.3f} on the test set (threshold {sel['Threshold']:.2f}).")
if bundle.name != sel["Model"]:
    st.info(f"**You are currently using: {bundle.name}** (chosen in the sidebar). Predictions and the threshold section below use it. "
            f"The final model stays {sel['Model']} because it was chosen during training, not in the sidebar.")
with st.expander("How the final model was chosen", expanded=True):
    best_f1 = table.loc[table["F1"].idxmax()]
    best_auc = table.loc[table["ROC_AUC"].idxmax()]
    st.markdown(f"""
- **Rule (fixed before looking at test results):** rank models by the average of **recall, precision, F1 and ROC-AUC** on 5-fold *out-of-fold predictions of the training data*, each model at its own F1-optimal threshold. Accuracy is **not** used because {stay_rate:.1%} of customers stay, so a model that never predicts churn already scores {stay_rate:.1%} accuracy.
- **The test set was not used for tuning or selection.** It is evaluated once, after selection, as an unbiased check.
- **Honest reading:** the top models are very close. In cross-validation {cv.loc[0, 'Model']} scored {cv.loc[0, 'Balance score']:.4f} and {cv.loc[1, 'Model']} {cv.loc[1, 'Balance score']:.4f}. On the test set the best F1 is {best_f1['Model']} ({best_f1['F1']:.3f}) and the best ROC-AUC is {best_auc['Model']} ({best_auc['ROC_AUC']:.3f}). Differences of this size are within the noise of a 1,409-customer test set.
""")
    st.dataframe(cv[["Model", "Precision", "Recall", "F1", "ROC_AUC", "Threshold", "Balance score"]].round(4),
                 width="stretch", hide_index=True)
    st.caption("Cross-validated (out-of-fold) results on training data used for selection.")

# ---- comparison table ----------------------------------------------------------------------------------
st.subheader("Model comparison (test set)")
show = table[["Model", "Accuracy", "Precision", "Recall", "F1", "ROC_AUC", "Threshold", "TN", "FP", "FN", "TP", "Selected"]].copy()
st.dataframe(show.style.format({**{c: "{:.3f}" for c in ["Accuracy", "Precision", "Recall", "F1", "ROC_AUC"]}, "Threshold": "{:.2f}"})
             .apply(lambda r: ["background-color: #e8f1fd" if r["Selected"] else "" for _ in r], axis=1),
             width="stretch", hide_index=True)
st.caption("Metrics use each model's calibrated probabilities with a decision threshold tuned for F1 on training "
           "out-of-fold predictions. Metrics at the default 0.5 threshold are in reports/model_comparison.csv.")

metrics = ["Precision", "Recall", "F1", "ROC_AUC"]
colors = ["#257de0", "#f47230", "#00b894", "#6a4ce2"]
fig = go.Figure()
for m, c in zip(metrics, colors):
    fig.add_trace(go.Bar(name=m.replace("_", "-"), x=table["Model"], y=table[m], marker_color=c,
                         text=table[m].round(2), textposition="outside"))
fig.update_layout(barmode="group", title="Model performance by metric (test set)", yaxis_title="Score",
                  xaxis_title="Model", yaxis_range=[0, 1.05])
st.plotly_chart(style_fig(fig, 420), width="stretch")

# ---- ROC curves + confusion matrices (computed live from the saved models) ---------------------------
preds = get_test_predictions()
y = preds["y"]
c1, c2 = st.columns([1, 1])
with c1:
    fig = go.Figure()
    for (name, d), col in zip(preds["models"].items(), colors + ["#ee7fac"]):
        fpr, tpr, _ = roc_curve(y, d["proba"])
        fig.add_trace(go.Scatter(x=fpr, y=tpr, mode="lines", name=f"{name} (AUC {roc_auc_score(y, d['proba']):.3f})",
                                 line=dict(color=col, width=3 if name == bundle.name else 1.8)))
    fig.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode="lines", name="Chance", line=dict(color="#999999", dash="dash")))
    fig.update_layout(title="ROC curves (test set)", xaxis_title="False positive rate", yaxis_title="True positive rate")
    st.plotly_chart(style_fig(fig, 430), width="stretch")
with c2:
    st.markdown("**What the metrics mean here**")
    st.markdown("""
- **Recall** - share of real churners the model catches (missed churners are lost revenue).
- **Precision** - share of flagged customers who really churn (low precision wastes retention offers).
- **F1** - harmonic mean of the two; used to tune each model's threshold.
- **ROC-AUC** - how well the model ranks churners above stayers, independent of any threshold.
- **Accuracy** is reported but never used for selection.
""")

names = list(preds["models"])
fig = make_subplots(rows=1, cols=len(names), subplot_titles=[f"{n}<br>(thr {preds['models'][n]['threshold']:.2f})" for n in names])
for i, n in enumerate(names, 1):
    d = preds["models"][n]
    cm = confusion_matrix(y, (d["proba"] >= d["threshold"]).astype(int))
    fig.add_trace(go.Heatmap(z=cm, x=["Retained", "Churned"], y=["Retained", "Churned"], colorscale="Blues",
                             showscale=False, text=cm, texttemplate="%{text}", hovertemplate="Actual %{y}<br>Predicted %{x}: %{z}<extra></extra>"), row=1, col=i)
    fig.update_xaxes(title_text="Predicted", row=1, col=i)
    fig.update_yaxes(title_text="Actual" if i == 1 else "", autorange="reversed", showticklabels=i == 1, row=1, col=i)
fig.update_layout(title="Confusion matrices (test set)")
st.plotly_chart(style_fig(fig, 370).update_layout(margin_t=105, title_y=0.97), width="stretch")

# ---- live threshold (follows the sidebar) ------------------------------------------------------------
st.subheader(f"Effect of the churn-flag threshold: {bundle.name}")
proba = preds["models"][bundle.name]["proba"]
live = compute_metrics(y, proba, bundle.decision_threshold)
tuned = compute_metrics(y, proba, preds["models"][bundle.name]["threshold"])
cols = st.columns(5)
for col, m in zip(cols, ["Recall", "Precision", "F1", "Accuracy"]):
    col.metric(m, f"{live[m]:.3f}", f"{live[m] - tuned[m]:+.3f} vs tuned", delta_color="normal" if abs(live[m] - tuned[m]) > 5e-4 else "off")
cols[4].metric("Customers flagged", f"{live['TP'] + live['FP']:,}", f"{live['FN']} missed", delta_color="off")
grid = np.round(np.arange(0.05, 0.96, 0.01), 2)
curve = pd.DataFrame([compute_metrics(y, proba, t) for t in grid])
curve.loc[curve["TP"] + curve["FP"] == 0, "Precision"] = np.nan       # undefined when nobody is flagged
fig = go.Figure()
for m, c in zip(["Precision", "Recall", "F1"], colors):
    fig.add_trace(go.Scatter(x=grid, y=curve[m], mode="lines", name=m, line=dict(color=c, width=2.5)))
fig.add_vline(x=bundle.decision_threshold, line_dash="dash", line_color="#191919",
              annotation_text=f"Current {bundle.decision_threshold:.2f}")
fig.update_layout(title="Precision, recall and F1 at every threshold (test set)", xaxis_title="Churn-flag threshold",
                  yaxis_title="Score", yaxis_range=[0, 1.05])
st.plotly_chart(style_fig(fig, 360), width="stretch")
st.caption("Move the threshold or change the model in the sidebar. This view is for exploring the trade-off; the tuned "
           "threshold itself was chosen on training data only.")

# ---- imbalance, calibration, risk bands ---------------------------------------------------------------
st.subheader("Handling class imbalance")
st.markdown("Each algorithm was tuned with and without class weighting, and each was evaluated at the default 0.5 threshold "
            "and at an F1-tuned threshold (cross-validated, training data only). SMOTE was deliberately not used.")
st.dataframe(imb.round(3), width="stretch", hide_index=True)

st.subheader("Calibration and risk bands")
cc1, cc2 = st.columns(2)
with cc1:
    st.image(str(config.FIGURES_DIR / "calibration_curve.png"), caption=f"Reliability diagram of the {sel['Model']} (test set)")
with cc2:
    st.image(str(config.FIGURES_DIR / "risk_band_churn_rates.png"), caption="Observed churn rate in each risk band (test set)")
bands = pd.read_csv(config.REPORTS_DIR / "risk_band_validation.csv")
st.dataframe(bands.rename(columns={"band": "Risk band", "customers": "Test customers", "observed_churn_rate": "Observed churn rate"})
             .style.format({"Observed churn rate": "{:.1%}"}), width="stretch", hide_index=True)
st.caption(f"Band cut-offs are policy choices anchored to the training base rate (Low < 0.5x, High >= 2x the average churn rate), "
           "not statistically derived optima. The table above is evidence that the bands separate risk on unseen customers.")

with st.expander("Classification reports (test set)"):
    st.code((config.REPORTS_DIR / "classification_reports.txt").read_text())
