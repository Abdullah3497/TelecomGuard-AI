import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src import config  # noqa: E402


@pytest.fixture(scope="session")
def churn_like():
    """A profile that looks like a typical churner (new, month-to-month, fiber, e-check)."""
    return {"gender": "Female", "SeniorCitizen": 0, "Partner": "No", "Dependents": "No", "tenure": 2,
            "PhoneService": "Yes", "MultipleLines": "No", "InternetService": "Fiber optic",
            "OnlineSecurity": "No", "OnlineBackup": "No", "DeviceProtection": "No", "TechSupport": "No",
            "StreamingTV": "No", "StreamingMovies": "No", "Contract": "Month-to-month",
            "PaperlessBilling": "Yes", "PaymentMethod": "Electronic check",
            "MonthlyCharges": 85.0, "TotalCharges": 170.0}


@pytest.fixture(scope="session")
def loyal():
    """A profile that looks like a loyal customer (long tenure, two-year contract, DSL, auto-pay)."""
    return {"gender": "Male", "SeniorCitizen": 0, "Partner": "Yes", "Dependents": "Yes", "tenure": 60,
            "PhoneService": "Yes", "MultipleLines": "Yes", "InternetService": "DSL",
            "OnlineSecurity": "Yes", "OnlineBackup": "Yes", "DeviceProtection": "Yes", "TechSupport": "Yes",
            "StreamingTV": "No", "StreamingMovies": "No", "Contract": "Two year",
            "PaperlessBilling": "No", "PaymentMethod": "Bank transfer (automatic)",
            "MonthlyCharges": 70.0, "TotalCharges": 4200.0}


@pytest.fixture(scope="session")
def bundle():
    from src.inference import load_bundle
    return load_bundle()


@pytest.fixture(scope="session")
def clean_df():
    from src.data_loader import load_clean
    return load_clean()
