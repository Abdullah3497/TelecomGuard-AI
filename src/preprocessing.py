"""Feature engineering, train/test split and the sklearn preprocessing pipeline.

Leakage prevention
------------------
* The target (Churn) and the customerID are never given to the model.
* The ColumnTransformer (scaler + one-hot encoder) lives *inside* each sklearn
  Pipeline, so it is fitted only on the training fold during every
  cross-validation step and on the full training set for the final fit.
* The only engineered feature (n_addon_services) is a deterministic row-wise
  count - it uses no statistics from other rows, so it cannot leak.
"""
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

from src import config


def add_features(X: pd.DataFrame) -> pd.DataFrame:
    """Add engineered features (row-wise, no fitting needed).

    n_addon_services: how many of the six internet add-ons the customer has.
    """
    X = X.copy()
    X["n_addon_services"] = (X[config.ADDON_SERVICES] == "Yes").sum(axis=1).astype(float)
    return X


def add_features_names_out(transformer, input_features):
    """Tell sklearn which column names add_features() produces (needed for SHAP)."""
    return list(input_features) + ["n_addon_services"]


def build_preprocessor() -> ColumnTransformer:
    """Scale numeric columns, pass binary 0/1 through, one-hot encode categoricals."""
    return ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), config.NUMERIC_FEATURES),
            ("bin", "passthrough", config.BINARY_FEATURES),
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False),
             config.CATEGORICAL_FEATURES),
        ],
        verbose_feature_names_out=False,
    )


def build_pipeline(classifier) -> Pipeline:
    """feature engineering -> preprocessing -> classifier, as one object."""
    return Pipeline([
        ("features", FunctionTransformer(add_features, validate=False,
                                         feature_names_out=add_features_names_out)),
        ("prep", build_preprocessor()),
        ("clf", classifier),
    ])


def split_data(df: pd.DataFrame):
    """Stratified train/test split with a fixed seed.

    Returns X_train, X_test, y_train, y_test (X only has the raw feature columns).
    """
    X = df[config.RAW_FEATURES].copy()
    y = df[config.TARGET].astype(int)
    return train_test_split(
        X, y, test_size=config.TEST_SIZE, stratify=y, random_state=config.RANDOM_STATE
    )


def save_split_ids(df: pd.DataFrame, X_train, X_test) -> pd.DataFrame:
    """Record which customers are in train/test (used by the app and tests)."""
    split = pd.DataFrame({
        config.ID_COL: df.loc[X_train.index, config.ID_COL].tolist()
        + df.loc[X_test.index, config.ID_COL].tolist(),
        "split": ["train"] * len(X_train) + ["test"] * len(X_test),
    })
    config.DATA_PROCESSED.mkdir(parents=True, exist_ok=True)
    split.to_csv(config.SPLIT_FILE, index=False)
    return split


def transformed_feature_names(pipeline: Pipeline) -> list:
    """Column names of the matrix that the classifier actually sees."""
    return list(pipeline[:-1].get_feature_names_out())


def pretty_feature_name(name: str) -> str:
    """'Contract_Month-to-month' -> 'Contract = Month-to-month' for display."""
    for col in config.CATEGORICAL_FEATURES:
        prefix = col + "_"
        if name.startswith(prefix):
            return f"{col} = {name[len(prefix):]}"
    return {"n_addon_services": "Number of add-on services",
            "SeniorCitizen": "Senior citizen",
            "MonthlyCharges": "Monthly charges",
            "TotalCharges": "Total charges",
            "tenure": "Tenure (months)"}.get(name, name)


def original_feature_of(name: str) -> str:
    """Map a one-hot column back to the raw feature it came from."""
    for col in config.CATEGORICAL_FEATURES:
        if name.startswith(col + "_"):
            return col
    return name
