"""Tests for the preprocessing pipelines (fitted here on small samples only)."""
import numpy as np

from src import config
from src.data_loader import generate_synthetic_fallback
from src.preprocessing import build_track_a_preprocessor, build_track_b_preprocessor
from src.synthetic_data import generate_behavioural_data


def test_track_a_pipeline_fits_and_transforms():
    df, _ = generate_synthetic_fallback()
    sample = df.sample(1000, random_state=0)
    train, other = sample.iloc[:800], sample.iloc[800:]
    pre = build_track_a_preprocessor()
    out = pre.fit_transform(train)
    assert out.shape == (800, 30)
    assert list(pre.get_feature_names_out()) == config.TRACK_A_FEATURES
    assert abs(out[:, 0].mean()) < 1e-4 and abs(out[:, 1].mean()) < 1e-4   # Time, Amount scaled
    # V columns pass through unchanged
    np.testing.assert_allclose(out[:, 2:], train[config.V_COLUMNS].to_numpy(), rtol=1e-5)
    assert pre.transform(other).shape == (200, 30)
    assert not np.isnan(out).any()


def test_track_a_label_not_in_output():
    df, _ = generate_synthetic_fallback()
    pre = build_track_a_preprocessor().fit(df.head(500))      # df still contains Class
    assert config.TRACK_A_TARGET not in pre.get_feature_names_out()


def test_track_b_pipeline_fits_and_transforms():
    df = generate_behavioural_data(n_samples=1000)
    train, other = df.iloc[:800], df.iloc[800:]
    pre = build_track_b_preprocessor()
    out = pre.fit_transform(train)
    assert out.shape == (800, 14)                # amount, frequency + 4 one-hot groups of 3
    assert not np.isnan(out).any()
    assert pre.transform(other).shape == (200, 14)


def test_track_b_hidden_label_never_reaches_output():
    df = generate_behavioural_data(n_samples=1000, include_internals=True)   # label + internals present
    pre = build_track_b_preprocessor().fit(df)
    names = list(pre.get_feature_names_out())
    forbidden = [config.HIDDEN_LABEL_COL, config.DATA_SOURCE_COL, *config.INTERNAL_COLS]
    assert not any(f in n for n in names for f in forbidden)
    assert len(names) == 14


def test_track_b_unknown_category_does_not_crash():
    df = generate_behavioural_data(n_samples=300)
    pre = build_track_b_preprocessor().fit(df)
    new = df.head(2).copy()
    new["device_status"] = "never_seen"
    out = pre.transform(new)
    assert out.shape == (2, 14) and not np.isnan(out).any()
