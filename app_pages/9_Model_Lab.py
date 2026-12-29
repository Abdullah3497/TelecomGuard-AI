"""Page 9 - Model Lab: change training parameters, retrain for real and compare with the saved model."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import json

import pandas as pd
import streamlit as st

from src import config
from src.model_lab import train_configuration
from src.preprocessing import split_data
from src.ui import _saved_bundle, get_data, need_models, page_header

page_header("Model Lab", "Choose training parameters, retrain the model and see whether it really improves")
if not need_models():
    st.stop()

names = list(_saved_bundle().decision_config["slugs"])
best = json.loads((config.REPORTS_DIR / "best_params.json").read_text())
saved = pd.read_csv(config.REPORTS_DIR / "cv_oof_metrics.csv").set_index("Model")
METRICS = ["Recall", "Precision", "F1", "ROC_AUC", "Balance score"]

name = st.selectbox("Algorithm", names, index=names.index(_saved_bundle().name), key="lab_model")
b, p, k = best[name], {}, f"lab_{name}"
c1, c2, c3 = st.columns(3)
BALANCED = {"None": None, "Balanced": "balanced"}


def weighting(col):
    options = list(BALANCED)
    return BALANCED[col.selectbox("Class weighting", options, index=int(b["class_weight"] is not None), key=f"{k}_cw",
                                  help="Balanced gives the rarer churners more weight during training.")]


if name == "Logistic Regression":
    p["C"] = c1.select_slider("C (higher = less regularisation)", [0.001, 0.01, 0.1, 1, 10, 100], b["C"], key=f"{k}_C")
    p["class_weight"] = weighting(c2)
elif name == "Decision Tree":
    p["max_depth"] = c1.slider("Maximum depth", 1, 20, b["max_depth"], key=f"{k}_d")
    p["min_samples_leaf"] = c2.slider("Minimum customers per leaf", 1, 100, b["min_samples_leaf"], key=f"{k}_l")
    p["class_weight"] = weighting(c3)
elif name == "Random Forest":
    p["n_estimators"] = c1.slider("Number of trees", 50, 500, 300, 50, key=f"{k}_n")
    p["max_depth"] = c2.slider("Maximum depth", 2, 20, b["max_depth"] or 20, key=f"{k}_d")
    p["min_samples_leaf"] = c3.slider("Minimum customers per leaf", 1, 50, b["min_samples_leaf"], key=f"{k}_l")
    p["class_weight"] = weighting(c1)
elif name == "SVM":
    p["C"] = c1.select_slider("C (higher = fits training data more closely)", [0.1, 0.5, 1, 3, 10], b["C"], key=f"{k}_C")
    p["gamma"] = c2.select_slider("Gamma (higher = more curved boundary)", [0.001, 0.01, 0.05, 0.1],
                                  b["gamma"] if b["gamma"] != "scale" else 0.01, key=f"{k}_g")
    p["class_weight"] = weighting(c3)
else:
    p["n_estimators"] = c1.slider("Number of trees", 50, 600, 300, 50, key=f"{k}_n")
    p["max_depth"] = c2.slider("Maximum depth", 1, 10, b["max_depth"], key=f"{k}_d")
    p["learning_rate"] = c3.select_slider("Learning rate", [0.01, 0.03, 0.05, 0.1, 0.2, 0.3], 0.05, key=f"{k}_lr")
    p["min_child_weight"] = c1.slider("Minimum child weight", 1, 20, b["min_child_weight"], key=f"{k}_mcw")

runs = st.session_state.setdefault("lab_runs", [])
if st.button("Train with these parameters", type="primary", key="lab_train"):
    X_train, _, y_train, _ = split_data(get_data())        # same rows, order and folds as src/train.py
    with st.spinner(f"Training {name} on {len(X_train):,} customers with 5-fold cross-validation ..."):
        try:
            runs.append(train_configuration(name, p, X_train, y_train))
        except Exception as exc:
            st.error(f"Training failed: {type(exc).__name__}: {exc}")

if not runs:
    st.info("The controls start at the saved model's settings. Change something and train to compare.")
    st.stop()

last = runs[-1]
st.divider()
st.subheader(f"Result: {last['model']}")
st.caption(f"Trained in {last['seconds']:.0f} seconds with " + ", ".join(f"{a} = {v}" for a, v in last["params"].items())
           + f". Tuned threshold: {last['metrics']['Threshold']:.2f}.")
for col, m in zip(st.columns(len(METRICS)), METRICS):
    diff = last["metrics"][m] - saved.loc[last["model"], m]
    col.metric(m.replace("_", "-"), f"{last['metrics'][m]:.4f}", f"{diff:+.4f} vs saved", delta_color="normal" if abs(diff) >= 5e-5 else "off")
st.caption("All scores come from 5-fold cross-validation on the training customers. The test set is deliberately not used here, because "
           "picking settings by their test score would make that score too optimistic. Compare models by F1 and ROC-AUC, where differences below about "
           "0.01 are mostly noise. Recall and precision trade off: they can move by several points when the tuned threshold shifts.")

st.subheader("Try the retrained model on a customer")
data = get_data()
cid = st.selectbox("Held-out test customer", data.loc[data["split"] == "test", config.ID_COL], key="lab_cid")
X = data.loc[data[config.ID_COL] == cid, config.RAW_FEATURES]
new = float(last["calibrator"].predict(last["pipeline"].predict_proba(X)[:, 1])[0])
old = float(_saved_bundle(last["model"]).predict_proba(X)[0])
a, c = st.columns(2)
a.metric(f"Saved {last['model']}", f"{old:.1%}")
c.metric("Your retrained model", f"{new:.1%}", f"{(new - old) * 100:+.1f} pp", delta_color="off")

st.subheader("Your runs this session")
st.dataframe(pd.DataFrame([{"Run": i, "Model": r["model"], "Parameters": ", ".join(f"{a}={v}" for a, v in r["params"].items()),
                            **{m.replace("_", "-"): round(r["metrics"][m], 4) for m in METRICS}} for i, r in enumerate(runs, 1)]),
             width="stretch", hide_index=True)
if st.button("Clear runs", key="lab_clear"):
    runs.clear()
    st.rerun()
st.caption("Runs are kept for this session only. The saved models used by the other pages are never overwritten.")
