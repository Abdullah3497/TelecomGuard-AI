"""Load trained artefacts and make predictions for new customers.

Everything the Streamlit app needs to score a customer lives here, so the app
contains no modelling logic of its own.
"""
import json
from dataclasses import dataclass, field

import joblib
import numpy as np
import pandas as pd

from src import config
from src.model_io import load_model


@dataclass
class ModelBundle:
    """The selected model + its calibrator, thresholds and training statistics."""
    name: str
    pipeline: object
    calibrator: object
    decision_threshold: float
    t_low: float
    t_high: float
    stats: dict
    decision_config: dict = field(default_factory=dict)

    # -------------------------------------------------------------- scoring
    def predict_raw(self, X: pd.DataFrame) -> np.ndarray:
        """Uncalibrated P(churn) straight from the classifier."""
        return self.pipeline.predict_proba(X[config.RAW_FEATURES])[:, 1]

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        """Calibrated churn probability (this is what the app displays)."""
        return self.calibrator.predict(self.predict_raw(X))

    def predict_label(self, proba) -> np.ndarray:
        """1 = likely to churn (probability >= F1-optimal decision threshold)."""
        return (np.asarray(proba) >= self.decision_threshold).astype(int)

    def risk_category(self, proba):
        """'Low Risk' / 'Medium Risk' / 'High Risk' using the cut-offs learned in training."""
        def one(p):
            return ("High Risk" if p >= self.t_high
                    else "Medium Risk" if p >= self.t_low else "Low Risk")
        arr = np.asarray(proba)
        return one(float(arr)) if arr.ndim == 0 else [one(float(p)) for p in arr]


def load_bundle(model_name: str = None) -> ModelBundle:
    """Load the final model (or any of the five trained models by display name)."""
    cfg_path = config.PREPROC_DIR / "decision_config.json"
    if not cfg_path.exists():
        raise FileNotFoundError("Trained models not found. Run:  python -m src.train")
    cfg = json.loads(cfg_path.read_text())
    name = model_name or cfg["final_model"]
    pipe = load_model(cfg["slugs"][name])
    calibrators = joblib.load(config.PREPROC_DIR / "calibrators.joblib")
    stats = json.loads((config.PREPROC_DIR / "training_stats.json").read_text())
    thr = cfg["all_thresholds"][name]
    return ModelBundle(name=name, pipeline=pipe, calibrator=calibrators[name],
                       decision_threshold=thr, t_low=cfg["t_low"], t_high=cfg["t_high"],
                       stats=stats, decision_config=cfg)


# ---------------------------------------------------------------- input checks
VALID_VALUES = {
    "gender": ["Female", "Male"],
    "Partner": ["Yes", "No"], "Dependents": ["Yes", "No"],
    "PhoneService": ["Yes", "No"],
    "MultipleLines": ["Yes", "No", "No phone service"],
    "InternetService": ["DSL", "Fiber optic", "No"],
    **{s: ["Yes", "No", "No internet service"] for s in config.ADDON_SERVICES},
    "Contract": ["Month-to-month", "One year", "Two year"],
    "PaperlessBilling": ["Yes", "No"],
    "PaymentMethod": ["Electronic check", "Mailed check",
                      "Bank transfer (automatic)", "Credit card (automatic)"],
}


def validate_customer(data: dict):
    """Return (errors, warnings) for a customer dictionary.

    Errors must be fixed before predicting; warnings are unusual-but-possible inputs.
    """
    errors, warnings = [], []
    for col in config.RAW_FEATURES:
        if col not in data or data[col] in (None, ""):
            errors.append(f"Missing value for '{col}'.")
    if errors:
        return errors, warnings
    for col, allowed in VALID_VALUES.items():
        if data[col] not in allowed:
            errors.append(f"'{col}' must be one of {allowed} (got '{data[col]}').")
    try:
        tenure, monthly, total = float(data["tenure"]), float(data["MonthlyCharges"]), float(data["TotalCharges"])
    except (TypeError, ValueError):
        return errors + ["Tenure, MonthlyCharges and TotalCharges must be numbers."], warnings
    if not (0 <= tenure <= 120) or tenure != int(tenure):
        errors.append("Tenure must be a whole number of months between 0 and 120.")
    if not (0 <= monthly <= 500):
        errors.append("Monthly charges must be between $0 and $500.")
    if total < 0:
        errors.append("Total charges cannot be negative.")
    if data["SeniorCitizen"] not in (0, 1):
        errors.append("SeniorCitizen must be 0 or 1.")
    if errors:
        return errors, warnings
    # logical consistency
    if data["InternetService"] == "No" and any(data[s] != "No internet service" for s in config.ADDON_SERVICES):
        errors.append("Customers without internet service must have 'No internet service' for every add-on "
                      "(security, backup, streaming, ...).")
    if data["InternetService"] != "No" and any(data[s] == "No internet service" for s in config.ADDON_SERVICES):
        errors.append("Customers with internet must have Yes/No for each add-on service.")
    if data["PhoneService"] == "No" and data["MultipleLines"] == "Yes":
        errors.append("Multiple lines requires phone service.")
    if data["PhoneService"] == "No" and data["InternetService"] == "No":
        errors.append("A customer must have phone service, internet service, or both.")
    if tenure == 0 and total > 0:
        warnings.append("Tenure is 0 months but total charges are above 0.")
    if tenure > 0 and abs(total - tenure * monthly) > 0.6 * max(tenure * monthly, 1):
        warnings.append("Total charges differ a lot from tenure x monthly charges; the prediction may be less reliable.")
    if 0 < monthly < 18:
        warnings.append("Monthly charges are below the lowest plan seen in the training data ($18.25).")
    return errors, warnings


def customer_frame(data: dict) -> pd.DataFrame:
    """One-row DataFrame with the raw feature columns in the right order and types."""
    row = {c: data[c] for c in config.RAW_FEATURES}
    df = pd.DataFrame([row])
    df["SeniorCitizen"] = df["SeniorCitizen"].astype(int)
    df["tenure"] = df["tenure"].astype(int)
    for c in ("MonthlyCharges", "TotalCharges"):
        df[c] = df[c].astype(float)
    return df


def predict_customer(bundle: ModelBundle, data: dict) -> dict:
    """Validate, score and summarise one customer."""
    errors, warnings = validate_customer(data)
    if errors:
        raise ValueError(" | ".join(errors))
    df = customer_frame(data)
    raw = float(bundle.predict_raw(df)[0])
    p = float(bundle.calibrator.predict([raw])[0])
    return {"probability": p, "raw_probability": raw,
            "prediction": int(p >= bundle.decision_threshold),
            "risk": bundle.risk_category(p), "warnings": warnings, "frame": df}
