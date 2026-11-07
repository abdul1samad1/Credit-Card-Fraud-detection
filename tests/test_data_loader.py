"""Tests for Track A loading and the synthetic fallback."""
import numpy as np
import pandas as pd
import pytest

from src import config
from src.data_loader import DataLoadError, generate_synthetic_fallback, load_track_a


def make_fake_csv(path, n=50, **changes):
    """Write a tiny CSV with the correct Kaggle columns (test data only)."""
    rng = np.random.default_rng(0)
    df = pd.DataFrame(rng.normal(size=(n, 28)), columns=config.V_COLUMNS)
    df.insert(0, "Time", np.arange(n, dtype=float))
    df.insert(1, "Amount", rng.uniform(1, 100, n))
    df["Class"] = [1 if i % 10 == 0 else 0 for i in range(n)]
    for col, value in changes.items():
        df.loc[0, col] = value
    df.to_csv(path, index=False)
    return df


def test_loads_valid_csv(tmp_path):
    path = tmp_path / "creditcard.csv"
    make_fake_csv(path)
    df, meta = load_track_a(path)
    assert meta["data_source"] == config.DATA_SOURCE_REAL
    assert meta["is_real_data"] is True
    assert list(df.columns) == config.TRACK_A_REQUIRED_COLUMNS
    assert df["V1"].dtype == np.float32 and df["Amount"].dtype == np.float32
    assert df["Class"].dtype == np.int8
    assert meta["n_rows"] == 50 and meta["n_fraud"] == 5


def test_missing_file_uses_labelled_fallback(tmp_path):
    df, meta = load_track_a(tmp_path / "does_not_exist.csv")
    assert meta["data_source"] == config.DATA_SOURCE_FALLBACK
    assert meta["is_real_data"] is False
    assert "NOT the Kaggle dataset" in meta["note"]
    assert len(df) == config.FALLBACK_N_SAMPLES


def test_missing_file_without_fallback_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_track_a(tmp_path / "nope.csv", allow_fallback=False)


def test_fallback_columns_and_ranges():
    df, _ = generate_synthetic_fallback()
    assert list(df.columns) == config.TRACK_A_REQUIRED_COLUMNS
    assert df["Time"].is_monotonic_increasing
    assert df["Time"].min() >= 0 and df["Time"].max() <= 172_800
    assert (df["Amount"] > 0).all()
    assert set(df["Class"].unique()) == {0, 1}
    assert df.isna().sum().sum() == 0


def test_fallback_fraud_rate_near_half_percent():
    _, meta = generate_synthetic_fallback()
    assert 0.004 <= meta["fraud_rate"] <= 0.006


def test_fallback_is_reproducible():
    a, _ = generate_synthetic_fallback()
    b, _ = generate_synthetic_fallback()
    pd.testing.assert_frame_equal(a, b)


def test_missing_required_column_raises(tmp_path):
    path = tmp_path / "bad.csv"
    make_fake_csv(path)
    pd.read_csv(path).drop(columns=["V7"]).to_csv(path, index=False)
    with pytest.raises(DataLoadError, match="V7"):
        load_track_a(path)


def test_rows_with_missing_values_are_dropped(tmp_path):
    path = tmp_path / "gaps.csv"
    make_fake_csv(path, V3=np.nan)
    df, meta = load_track_a(path)
    assert meta["rows_dropped_missing"] == 1
    assert len(df) == 49 and df.isna().sum().sum() == 0


def test_invalid_class_values_raise(tmp_path):
    path = tmp_path / "badclass.csv"
    make_fake_csv(path, Class=2)
    with pytest.raises(DataLoadError, match="0 and 1"):
        load_track_a(path)


def test_non_numeric_value_raises(tmp_path):
    path = tmp_path / "text.csv"
    make_fake_csv(path)
    df = pd.read_csv(path).astype({"Amount": object})
    df.loc[0, "Amount"] = "abc"
    df.to_csv(path, index=False)
    with pytest.raises(DataLoadError):
        load_track_a(path)
