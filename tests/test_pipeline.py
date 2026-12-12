"""Automated data-contract and configuration tests for ForestFireProject."""

import pandas as pd

from src.config import (
    CATEGORICAL_COLS,
    INTENSITY_ORDER,
    LEAKAGE_COLS,
    NUMERIC_COLS,
    REQUIRED_DASHBOARD_COLS,
    get_dataset_path,
)


def test_dataset_present_and_schema_valid():
    data_path = get_dataset_path()
    assert data_path.exists(), f"Missing dataset at {data_path}"

    df = pd.read_csv(data_path)
    assert len(df) == 15500
    missing = [col for col in REQUIRED_DASHBOARD_COLS if col not in df.columns]
    assert not missing, f"Missing required columns: {missing}"


def test_leakage_columns_excluded_from_model_features():
    model_features = set(CATEGORICAL_COLS + NUMERIC_COLS)
    for leak_col in LEAKAGE_COLS:
        assert leak_col not in model_features


def test_valid_coordinates_and_intensity_labels():
    df = pd.read_csv(get_dataset_path())
    assert df["latitude"].between(-90, 90).all()
    assert df["longitude"].between(-180, 180).all()
    assert set(df["fire_intensity"].dropna().unique()).issubset(set(INTENSITY_ORDER))
