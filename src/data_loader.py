"""Dataset acquisition, inspection and cleaning.

The raw CSV is never modified; a separate cleaned file is written to
data/processed/.
"""
import subprocess
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

from src import config


def download_dataset(force: bool = False) -> Path:
    """Download the IBM Telco churn CSV into data/raw (skips if already there)."""
    config.DATA_RAW.mkdir(parents=True, exist_ok=True)
    if config.RAW_FILE.exists() and not force:
        return config.RAW_FILE

    last_error = None
    for url in config.DATASET_URLS:
        try:
            urllib.request.urlretrieve(url, config.RAW_FILE)
            df = pd.read_csv(config.RAW_FILE, nrows=5)
            if config.TARGET in df.columns:
                return config.RAW_FILE
        except Exception as exc:  # network / format problems
            last_error = exc
            # Fall back to curl, which honours proxy settings on some systems.
            try:
                subprocess.run(["curl", "-sSLf", "-o", str(config.RAW_FILE), url],
                               check=True, timeout=120)
                if config.TARGET in pd.read_csv(config.RAW_FILE, nrows=5).columns:
                    return config.RAW_FILE
            except Exception as exc2:
                last_error = exc2
    if config.RAW_FILE.exists():
        config.RAW_FILE.unlink()
    raise RuntimeError(
        "Automatic download failed "
        f"({last_error}).\nPlease download 'Telco-Customer-Churn.csv' manually from\n"
        "  https://github.com/IBM/Customer-Churn-Data  or\n"
        "  https://www.kaggle.com/datasets/blastchar/telco-customer-churn\n"
        f"and place it at: {config.RAW_FILE}"
    )


def load_raw() -> pd.DataFrame:
    """Load the untouched raw dataset (downloads it first if needed)."""
    path = download_dataset()
    return pd.read_csv(path)


def inspect(df: pd.DataFrame) -> dict:
    """Return a dictionary of basic data-quality facts (used by notebook/README)."""
    blank_total = df["TotalCharges"].astype(str).str.strip().eq("")
    feature_cols = [c for c in df.columns if c not in (config.ID_COL,)]
    return {
        "n_rows": len(df),
        "n_columns": df.shape[1],
        "dtypes": df.dtypes.astype(str).to_dict(),
        "missing_values": df.isna().sum().to_dict(),
        "blank_TotalCharges": int(blank_total.sum()),
        "blank_TotalCharges_all_tenure0": bool(
            (df.loc[blank_total, "tenure"] == 0).all()) if blank_total.any() else True,
        "duplicate_rows": int(df.duplicated().sum()),
        "duplicate_customerIDs": int(df[config.ID_COL].duplicated().sum()),
        "duplicate_rows_ignoring_id": int(df.duplicated(subset=feature_cols).sum()),
        "churn_counts": df[config.TARGET].value_counts().to_dict(),
    }


def clean(df: pd.DataFrame) -> pd.DataFrame:
    """Create the cleaned dataset.

    * TotalCharges is read as text because 11 rows contain a blank string.
      All 11 belong to customers with tenure == 0 (brand-new, not yet billed),
      so the correct value is 0 rather than a statistical imputation.
    * Churn is encoded Yes -> 1, No -> 0.
    * Strings are stripped; SeniorCitizen stays 0/1.
    """
    out = df.copy()
    for col in out.select_dtypes(include=["object", "string"]).columns:
        out[col] = out[col].astype(str).str.strip()

    out["TotalCharges"] = pd.to_numeric(out["TotalCharges"].replace("", np.nan), errors="coerce")
    unbilled = out["TotalCharges"].isna()
    if not (out.loc[unbilled, "tenure"] == 0).all():
        raise ValueError("Found missing TotalCharges for customers with tenure > 0; "
                         "this needs a different imputation strategy.")
    out.loc[unbilled, "TotalCharges"] = 0.0

    invalid = out["tenure"].lt(0) | out["MonthlyCharges"].lt(0) | out["TotalCharges"].lt(0)
    if invalid.any():
        raise ValueError(f"{int(invalid.sum())} rows contain negative numeric values.")

    out[config.TARGET] = out[config.TARGET].map({"Yes": 1, "No": 0}).astype(int)
    return out


def build_clean_dataset(save: bool = True) -> pd.DataFrame:
    """Load raw -> clean -> (optionally) save to data/processed."""
    cleaned = clean(load_raw())
    if save:
        config.DATA_PROCESSED.mkdir(parents=True, exist_ok=True)
        cleaned.to_csv(config.CLEAN_FILE, index=False)
    return cleaned


def load_clean() -> pd.DataFrame:
    """Load the cleaned dataset, creating it if necessary."""
    if not config.CLEAN_FILE.exists():
        return build_clean_dataset()
    return pd.read_csv(config.CLEAN_FILE)


if __name__ == "__main__":
    raw = load_raw()
    print(inspect(raw))
    print(build_clean_dataset().shape)
