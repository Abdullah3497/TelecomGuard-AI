"""Shared Streamlit helpers: styling, cached loaders and the customer input widgets."""
import dataclasses
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src import config
from src.data_loader import load_clean
from src.explainability import ChurnExplainer, load_global_cache
from src.model_io import check_all_models, load_model
from src.reliability import load_checker
from src.inference import VALID_VALUES, ModelBundle, customer_frame, load_bundle, validate_customer

# ------------------------------------------------------------------ styling
CSS = """
<style>
html, body, [class*="css"] { font-family: system-ui, -apple-system, "Segoe UI", sans-serif; }
.block-container { padding-top: 1.6rem; padding-bottom: 3rem; max-width: 1280px; }
h1, h2, h3 { letter-spacing: -0.01em; }
.tg-header { border-left: 5px solid #257de0; padding: 2px 0 2px 14px; margin-bottom: 1.1rem; }
.tg-header h1 { margin: 0; font-size: 1.75rem; }
.tg-header p { margin: 2px 0 0 0; color: #666666; }
[data-testid="stMetric"] { background: #f4f8fd; border: 1px solid #dbe7f7; border-radius: 10px; padding: 12px 16px; }
[data-testid="stMetricLabel"] { color: #4a5b70; }
.tg-badge { display:inline-block; padding: 4px 14px; border-radius: 999px; font-weight: 600; color: #fff; font-size: 0.95rem; }
.tg-note { background:#fff8ec; border:1px solid #f6d8a8; border-radius:8px; padding:10px 14px; font-size:0.9rem; }
.tg-card { border:1px solid #dbe7f7; border-radius:10px; padding:14px 18px; margin-bottom:12px; background:#fff; }
.tg-card h4 { margin:0 0 6px 0; }
.tg-small { color:#666666; font-size:0.85rem; }
</style>
"""


def inject_css():
    st.markdown(CSS, unsafe_allow_html=True)


def page_header(title: str, subtitle: str = ""):
    st.markdown(f'<div class="tg-header"><h1>{title}</h1><p>{subtitle}</p></div>', unsafe_allow_html=True)


def risk_badge(risk: str) -> str:
    return f'<span class="tg-badge" style="background:{config.RISK_COLORS[risk]}">{risk}</span>'


def style_fig(fig: go.Figure, height: int = 380) -> go.Figure:
    fig.update_layout(template="plotly_white", height=height, margin=dict(l=10, r=10, t=55, b=40),
                      font=dict(family="system-ui, -apple-system, Segoe UI, sans-serif", size=13),
                      legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1))
    return fig


@st.cache_data(show_spinner=False)
def _model_problem() -> str:
    return check_all_models()


def retrain_button():
    """One-click fix: re-create all models with this computer's library versions."""
    if st.button("Retrain models now (about 2-3 minutes)", type="primary"):
        with st.spinner("Training five models - please keep this page open ..."):
            try:
                from src import train
                train.main()          # SHAP caches notice the new model files and rebuild themselves
            except Exception as exc:
                st.error(f"Training failed: {type(exc).__name__}: {exc}")
                return
        st.cache_data.clear()
        st.cache_resource.clear()
        st.success("Models re-created. Reloading ...")
        st.rerun()


def need_models() -> bool:
    """True if all trained models load; otherwise explain the problem and offer to retrain."""
    problem = _model_problem()
    if problem:
        st.error("The trained models cannot be used in this environment.")
        st.code(problem, language="text")
        st.markdown("**Fix:** click the button below, or run `python -m src.train` in the project folder and reload this page.")
        retrain_button()
        return False
    return True


# ------------------------------------------------------------ cached loaders
@st.cache_resource(show_spinner="Loading trained model ...")
def _saved_bundle(name: str = None) -> ModelBundle:
    return load_bundle(name)


def get_bundle() -> ModelBundle:
    """The model and churn-flag threshold chosen in the sidebar (default: selected model, tuned threshold)."""
    b = _saved_bundle(st.session_state.get("active_model"))
    return dataclasses.replace(b, decision_threshold=st.session_state.get(f"thr_{b.name}", b.decision_threshold))


def model_controls():
    """Sidebar: choose any trained model and adjust the decision threshold for the whole app."""
    final = _saved_bundle()
    names = list(final.decision_config["slugs"])
    name = st.selectbox("Trained model", names, index=names.index(final.name), key="active_model",
                        format_func=lambda n: f"{n} (recommended)" if n == final.name else n,
                        help="Every page uses the model chosen here.")
    tuned, key = _saved_bundle(name).decision_threshold, f"thr_{name}"
    if key not in st.session_state:
        st.session_state[key] = tuned
    st.slider("Flag as churn at or above", 0.05, 0.95, step=0.01, key=key,
              help="Lower = catch more churners but more false alarms. Higher = fewer, surer alerts.")

    def reset():
        st.session_state[key] = tuned
    st.button(f"Reset to tuned value ({tuned:.2f})", on_click=reset, disabled=st.session_state[key] == tuned)


@st.cache_data(show_spinner=False)
def get_data() -> pd.DataFrame:
    """Clean dataset with a 'split' column (train / test)."""
    df = load_clean()
    split = pd.read_csv(config.SPLIT_FILE)
    return df.merge(split, on=config.ID_COL, how="left")


@st.cache_resource(show_spinner="Preparing SHAP explainer ...")
def _explainer(name: str) -> ChurnExplainer:
    df = get_data()
    return ChurnExplainer(_saved_bundle(name), df[df["split"] == "train"])


def get_explainer() -> ChurnExplainer:
    return _explainer(get_bundle().name)


@st.cache_resource(show_spinner="Loading SHAP values ...")
def _global_shap(name: str):
    return load_global_cache(_saved_bundle(name))


def get_global_shap():
    return _global_shap(get_bundle().name)


@st.cache_resource(show_spinner="Preparing reliability checks ...")
def get_reliability_checker():
    return load_checker()


RELIABILITY_COLORS = {"High": "#0a7d1c", "Moderate": "#9a6700", "Low": "#b3261e"}


def reliability_badge(level: str) -> str:
    return f'<span class="tg-badge" style="background:{RELIABILITY_COLORS[level]}">{level} reliability</span>'


@st.cache_data(show_spinner=False)
def get_json(name: str) -> dict:
    path = config.REPORTS_DIR / name
    return json.loads(path.read_text()) if path.exists() else {}


# ---------------------------------------------------------- customer widgets
def _defaults() -> dict:
    return {"gender": "Female", "SeniorCitizen": 0, "Partner": "No", "Dependents": "No", "tenure": 5,
            "PhoneService": "Yes", "MultipleLines": "No", "InternetService": "Fiber optic",
            "OnlineSecurity": "No", "OnlineBackup": "No", "DeviceProtection": "No", "TechSupport": "No",
            "StreamingTV": "No", "StreamingMovies": "No", "Contract": "Month-to-month",
            "PaperlessBilling": "Yes", "PaymentMethod": "Electronic check",
            "MonthlyCharges": 80.0, "TotalCharges": 400.0}


def customer_form(prefix: str, defaults: dict) -> dict:
    """Input widgets for one customer. Returns the customer dictionary."""
    d = {}
    c1, c2, c3 = st.columns(3)
    with c1:
        st.markdown("**Profile**")
        d["gender"] = st.selectbox("Gender", VALID_VALUES["gender"], index=VALID_VALUES["gender"].index(defaults["gender"]), key=f"{prefix}_gender")
        d["SeniorCitizen"] = 1 if st.selectbox("Senior citizen", ["No", "Yes"], index=int(defaults["SeniorCitizen"]), key=f"{prefix}_senior") == "Yes" else 0
        d["Partner"] = st.selectbox("Partner", ["Yes", "No"], index=["Yes", "No"].index(defaults["Partner"]), key=f"{prefix}_partner")
        d["Dependents"] = st.selectbox("Dependents", ["Yes", "No"], index=["Yes", "No"].index(defaults["Dependents"]), key=f"{prefix}_dep")
        d["tenure"] = int(st.number_input("Tenure (months)", 0, 120, int(defaults["tenure"]), 1, key=f"{prefix}_tenure"))
    with c2:
        st.markdown("**Services**")
        d["PhoneService"] = st.selectbox("Phone service", ["Yes", "No"], index=["Yes", "No"].index(defaults["PhoneService"]), key=f"{prefix}_phone")
        if d["PhoneService"] == "No":
            d["MultipleLines"] = "No phone service"
            st.caption("Multiple lines: not applicable (no phone service)")
        else:
            ml = defaults["MultipleLines"] if defaults["MultipleLines"] in ("Yes", "No") else "No"
            d["MultipleLines"] = st.selectbox("Multiple lines", ["Yes", "No"], index=["Yes", "No"].index(ml), key=f"{prefix}_ml")
        d["InternetService"] = st.selectbox("Internet service", VALID_VALUES["InternetService"],
                                            index=VALID_VALUES["InternetService"].index(defaults["InternetService"]), key=f"{prefix}_net")
        for s in config.ADDON_SERVICES:
            if d["InternetService"] == "No":
                d[s] = "No internet service"
            else:
                cur = defaults[s] if defaults[s] in ("Yes", "No") else "No"
                d[s] = st.selectbox(s, ["Yes", "No"], index=["Yes", "No"].index(cur), key=f"{prefix}_{s}")
        if d["InternetService"] == "No":
            st.caption("Add-on services: not applicable (no internet service)")
    with c3:
        st.markdown("**Billing**")
        d["Contract"] = st.selectbox("Contract", VALID_VALUES["Contract"], index=VALID_VALUES["Contract"].index(defaults["Contract"]), key=f"{prefix}_contract")
        d["PaperlessBilling"] = st.selectbox("Paperless billing", ["Yes", "No"], index=["Yes", "No"].index(defaults["PaperlessBilling"]), key=f"{prefix}_paperless")
        d["PaymentMethod"] = st.selectbox("Payment method", VALID_VALUES["PaymentMethod"], index=VALID_VALUES["PaymentMethod"].index(defaults["PaymentMethod"]), key=f"{prefix}_pay")
        d["MonthlyCharges"] = float(st.number_input("Monthly charges ($)", 0.0, 500.0, float(defaults["MonthlyCharges"]), 0.05, key=f"{prefix}_monthly"))
        auto = st.checkbox("Estimate total charges (tenure x monthly)", value=True, key=f"{prefix}_autototal")
        if auto:
            d["TotalCharges"] = round(d["tenure"] * d["MonthlyCharges"], 2)
            st.caption(f"Total charges: ${d['TotalCharges']:,.2f}")
        else:
            d["TotalCharges"] = float(st.number_input("Total charges ($)", 0.0, 100000.0, float(defaults["TotalCharges"]), 1.0, key=f"{prefix}_total"))
    return d


def customer_selector(prefix: str, default_mode: str = "existing"):
    """Choose an existing customer or enter a new one.

    Returns (customer_dict, label, row_or_None) - row is the original dataset row for existing customers.
    """
    data = get_data()
    mode = st.radio("Customer source", ["Select an existing customer", "Enter a new customer"],
                    index=0 if default_mode == "existing" else 1, horizontal=True, key=f"{prefix}_mode")
    if mode == "Select an existing customer":
        pool = st.radio("Pick from", ["Held-out test customers", "All customers"], horizontal=True, key=f"{prefix}_pool",
                        help="Test customers were never used to train or tune the model.")
        subset = data[data["split"] == "test"] if pool.startswith("Held-out") else data
        ids = subset[config.ID_COL].tolist()
        cid = st.selectbox("Customer ID", ids, key=f"{prefix}_cid")
        row = data[data[config.ID_COL] == cid].iloc[0]
        with st.expander("Customer profile", expanded=False):
            st.dataframe(row[config.RAW_FEATURES].to_frame("value").astype(str), width="stretch")
        cust = {c: row[c] for c in config.RAW_FEATURES}
        cust["SeniorCitizen"] = int(cust["SeniorCitizen"])
        cust["tenure"] = int(cust["tenure"])
        return cust, cid, row
    with st.expander("Customer details", expanded=True):
        cust = customer_form(prefix, _defaults())
    return cust, "New customer", None


def validated(cust: dict):
    """Run validation, show messages, return True if the customer can be scored."""
    errors, warnings = validate_customer(cust)
    for e in errors:
        st.error(e)
    for w in warnings:
        st.warning(w)
    return not errors


def probability_gauge(p: float, bundle: ModelBundle, title: str = "Churn probability") -> go.Figure:
    fig = go.Figure(go.Indicator(
        mode="gauge+number", value=p * 100, number={"suffix": "%", "valueformat": ".1f"},
        title={"text": title},
        gauge={"axis": {"range": [0, 100]}, "bar": {"color": "#191919", "thickness": 0.25},
               "steps": [{"range": [0, bundle.t_low * 100], "color": config.RISK_COLORS["Low Risk"]},
                         {"range": [bundle.t_low * 100, bundle.t_high * 100], "color": config.RISK_COLORS["Medium Risk"]},
                         {"range": [bundle.t_high * 100, 100], "color": config.RISK_COLORS["High Risk"]}],
               "threshold": {"line": {"color": "#191919", "width": 3}, "value": bundle.decision_threshold * 100}}))
    fig.update_layout(margin=dict(l=30, r=40, t=55, b=20))
    return style_fig(fig, 280).update_layout(margin=dict(l=30, r=40, t=55, b=20))


# ------------------------------------------------------- model evaluation data
@st.cache_data(show_spinner="Scoring the held-out test set with all five models ...")
def get_test_predictions() -> dict:
    """Calibrated test-set probabilities of every saved model (computed live from the saved models)."""
    import joblib
    cfg = json.loads((config.PREPROC_DIR / "decision_config.json").read_text())
    calibrators = joblib.load(config.PREPROC_DIR / "calibrators.joblib")
    df = get_data()
    test = df[df["split"] == "test"]
    out = {"y": test[config.TARGET].to_numpy(), "models": {}}
    for name, slug in cfg["slugs"].items():
        pipe = load_model(slug)
        raw = pipe.predict_proba(test[config.RAW_FEATURES])[:, 1]
        out["models"][name] = {"proba": calibrators[name].predict(raw), "threshold": cfg["all_thresholds"][name]}
    return out


def readable_label(feature_display: str, group: str, cust: dict) -> str:
    """'Tenure (months)' -> 'Tenure (months) = 2' ; categorical names already include the value."""
    if " = " in feature_display:
        return feature_display
    if group == "n_addon_services":
        value = sum(cust.get(s) == "Yes" for s in config.ADDON_SERVICES)
    else:
        value = cust.get(group, "")
    if isinstance(value, float):
        value = f"{value:,.2f}"
    return f"{feature_display} = {value}"


def rate_bar(df: pd.DataFrame, col: str, order=None, title: str = "", height: int = 340) -> go.Figure:
    """Churn-rate bar chart for one categorical column (computed from the supplied rows)."""
    g = df.groupby(col)[config.TARGET].agg(rate="mean", n="size").reset_index()
    if order:
        g[col] = pd.Categorical(g[col], categories=order, ordered=True)
        g = g.sort_values(col)
    fig = go.Figure(go.Bar(
        x=g[col].astype(str), y=g["rate"] * 100, marker_color=config.COLOR_CHURNED,
        text=[f"{r:.1%}" for r in g["rate"]], textposition="outside",
        customdata=g["n"], hovertemplate="%{x}<br>Churn rate: %{y:.1f}%<br>Customers: %{customdata:,}<extra></extra>"))
    overall = df[config.TARGET].mean() * 100
    fig.add_hline(y=overall, line_dash="dash", line_color=config.COLOR_RETAINED,
                  annotation_text=f"Overall {overall:.1f}%", annotation_position="top right")
    fig.update_layout(title=title or f"Churn rate by {col}", xaxis_title=col, yaxis_title="Churn rate (%)",
                      yaxis_range=[0, max(g["rate"].max() * 100 * 1.25, overall * 1.3)])
    return style_fig(fig, height)
