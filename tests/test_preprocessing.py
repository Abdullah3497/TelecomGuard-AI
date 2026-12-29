"""Tests for data cleaning, splitting and leakage prevention."""
import numpy as np
import pandas as pd

from src import config, data_loader
from src.preprocessing import add_features, build_pipeline, split_data
from sklearn.linear_model import LogisticRegression


def test_raw_dataset_is_original_size_and_unmodified():
    raw = data_loader.load_raw()
    assert len(raw) == 7043
    # the raw file keeps TotalCharges as text with 11 blanks - it must not be altered on disk
    assert raw["TotalCharges"].astype(str).str.strip().eq("").sum() == 11


def test_clean_handles_blank_total_charges(clean_df):
    assert clean_df["TotalCharges"].notna().all()
    assert pd.api.types.is_numeric_dtype(clean_df["TotalCharges"])
    blank_rows = clean_df[clean_df["tenure"] == 0]
    assert len(blank_rows) == 11 and (blank_rows["TotalCharges"] == 0).all()


def test_target_encoding_and_no_missing(clean_df):
    assert set(clean_df[config.TARGET].unique()) == {0, 1}
    assert clean_df.isna().sum().sum() == 0
    assert clean_df[config.TARGET].sum() == 1869  # known class count of the IBM dataset


def test_target_and_id_are_not_features():
    assert config.TARGET not in config.RAW_FEATURES
    assert config.ID_COL not in config.RAW_FEATURES


def test_split_is_stratified_disjoint_and_reproducible(clean_df):
    a = split_data(clean_df)
    b = split_data(clean_df)
    X_train, X_test, y_train, y_test = a
    assert set(X_train.index).isdisjoint(X_test.index)
    assert len(X_train) + len(X_test) == len(clean_df)
    assert abs(y_train.mean() - y_test.mean()) < 0.005       # stratified
    assert list(X_train.index) == list(b[0].index)            # same seed -> same split


def test_preprocessing_is_fitted_on_training_data_only(clean_df):
    X_train, X_test, y_train, _ = split_data(clean_df)
    pipe = build_pipeline(LogisticRegression(max_iter=500)).fit(X_train, y_train)
    scaler = pipe.named_steps["prep"].named_transformers_["num"]
    train_mean = add_features(X_train)[config.NUMERIC_FEATURES].mean().to_numpy()
    full_mean = add_features(clean_df[config.RAW_FEATURES])[config.NUMERIC_FEATURES].mean().to_numpy()
    assert np.allclose(scaler.mean_, train_mean)
    assert not np.allclose(scaler.mean_, full_mean)           # would be equal if test data leaked in


def test_pipeline_ignores_unseen_categories(clean_df):
    X_train, X_test, y_train, _ = split_data(clean_df)
    pipe = build_pipeline(LogisticRegression(max_iter=500)).fit(X_train, y_train)
    odd = X_test.head(3).copy()
    odd["PaymentMethod"] = "Crypto"
    assert np.isfinite(pipe.predict_proba(odd)).all()


def test_engineered_feature_counts_addons():
    row = pd.DataFrame([{**{s: "Yes" for s in config.ADDON_SERVICES[:3]},
                         **{s: "No" for s in config.ADDON_SERVICES[3:]}}])
    assert add_features(row)["n_addon_services"].iloc[0] == 3
