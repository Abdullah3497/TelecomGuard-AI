"""Central configuration: paths, random seed, column groups and colours.

Keeping everything in one place makes the project easy to explain in a viva:
every other module imports its constants from here.
"""
from pathlib import Path

# ----------------------------------------------------------------- paths
ROOT = Path(__file__).resolve().parent.parent
DATA_RAW = ROOT / "data" / "raw"
DATA_PROCESSED = ROOT / "data" / "processed"
MODELS_DIR = ROOT / "models" / "trained_models"
PREPROC_DIR = ROOT / "models" / "preprocessing"
REPORTS_DIR = ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"

RAW_FILE = DATA_RAW / "Telco-Customer-Churn.csv"
CLEAN_FILE = DATA_PROCESSED / "telco_clean.csv"
SPLIT_FILE = DATA_PROCESSED / "split_ids.csv"

# Public copies of the IBM Telco dataset (tried in this order).
DATASET_URLS = [
    "https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/master/data/Telco-Customer-Churn.csv",
    "https://raw.githubusercontent.com/IBM/Customer-Churn-Data/master/WA_Fn-UseC_-Telco-Customer-Churn.csv",
]

# ------------------------------------------------------------ experiment
RANDOM_STATE = 42
TEST_SIZE = 0.20
CV_FOLDS = 5

# ------------------------------------------------------------ columns
ID_COL = "customerID"
TARGET = "Churn"

# Add-on services that only exist when the customer has internet service.
ADDON_SERVICES = [
    "OnlineSecurity", "OnlineBackup", "DeviceProtection",
    "TechSupport", "StreamingTV", "StreamingMovies",
]

NUMERIC_FEATURES = ["tenure", "MonthlyCharges", "TotalCharges", "n_addon_services"]
BINARY_FEATURES = ["SeniorCitizen"]
CATEGORICAL_FEATURES = [
    "gender", "Partner", "Dependents", "PhoneService", "MultipleLines",
    "InternetService", *ADDON_SERVICES, "Contract", "PaperlessBilling",
    "PaymentMethod",
]
# Columns a user must provide for a prediction (raw columns, no engineered ones).
RAW_FEATURES = [
    "gender", "SeniorCitizen", "Partner", "Dependents", "tenure", "PhoneService",
    "MultipleLines", "InternetService", *ADDON_SERVICES, "Contract",
    "PaperlessBilling", "PaymentMethod", "MonthlyCharges", "TotalCharges",
]

# ------------------------------------------------------------ risk bands
# Risk bands use the CALIBRATED churn probability and are anchored to the training base
# rate (about 26.5%), so they mean something concrete:
#   Low    : probability below  0.5 x base rate  (less than half the average churn risk)
#   High   : probability above  2.0 x base rate  (more than double the average churn risk)
#   Medium : in between
# The multipliers are a documented policy choice, NOT a statistically derived optimum.
# train.py checks them on the untouched test set (observed churn rate per band).
LOW_BAND_RELATIVE_RISK = 0.5
HIGH_BAND_RELATIVE_RISK = 2.0

# ------------------------------------------------------------ colours
# Reference data-viz palette: categorical slot 1 (blue) and slot 2 (orange).
COLOR_RETAINED = "#257de0"
COLOR_CHURNED = "#f47230"
COLOR_NEUTRAL = "#666666"
RISK_COLORS = {"Low Risk": "#0aac23", "Medium Risk": "#f2a600", "High Risk": "#dc3c3d"}
