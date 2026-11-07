"""Tests for the Track B synthetic behavioural dataset."""
import numpy as np
import pandas as pd
import pytest

from src import config
from src.synthetic_data import (assert_no_leakage, compute_risk_logit,
                                generate_behavioural_data, split_features_labels)


@pytest.fixture(scope="module")
def data():
    return generate_behavioural_data()


def one_row(**changes):
    """A low-risk baseline transaction, with optional changes."""
    row = {"amount": 50.0, "otp_status": "verified", "device_status": "known",
           "time_context": "day", "location_context": "usual", "txn_frequency": 1}
    row.update(changes)
    return pd.DataFrame([row])


def logit(**changes):
    return compute_risk_logit(one_row(**changes)).iloc[0]


def test_columns_and_synthetic_marker(data):
    expected = set(config.TRACK_B_FEATURES + [config.HIDDEN_LABEL_COL, config.DATA_SOURCE_COL])
    assert set(data.columns) == expected
    assert (data[config.DATA_SOURCE_COL] == config.DATA_SOURCE_TRACK_B).all()
    assert data.attrs["is_synthetic"] is True


def test_fraud_rate_in_configured_range(data):
    low, high = config.TRACK_B_FRAUD_RATE_RANGE
    assert low <= data[config.HIDDEN_LABEL_COL].mean() <= high


def test_target_fraud_rate_is_configurable():
    for target in (0.05, 0.10):
        df = generate_behavioural_data(n_samples=20000, target_fraud_rate=target)
        assert abs(df[config.HIDDEN_LABEL_COL].mean() - target) < 0.01


def test_same_seed_same_data():
    pd.testing.assert_frame_equal(generate_behavioural_data(n_samples=500),
                                  generate_behavioural_data(n_samples=500))


def test_feature_distributions(data):
    for col, values in config.CATEGORY_VALUES.items():
        assert set(data[col].unique()) == set(values)          # every category appears
    assert (data[config.AMOUNT_COL] >= config.AMOUNT_MIN).all()
    assert (data[config.AMOUNT_COL] <= config.AMOUNT_MAX).all()
    assert data[config.AMOUNT_COL].isna().sum() == 0
    assert data[config.FREQ_COL].between(0, config.FREQ_MAX).all()
    # Most transactions are normal-looking (known device, usual location).
    assert (data["device_status"] == "known").mean() > 0.7
    assert (data["location_context"] == "usual").mean() > 0.7


def test_otp_verified_lowers_risk_but_never_forces_safe(data):
    # 1. Same transaction, only OTP changes: verified has a LOWER logit.
    assert logit(otp_status="verified") < logit(otp_status="not_verified")
    # 2. On average OTP-verified rows are less often fraud than not-verified rows.
    rate = data.groupby("otp_status")[config.HIDDEN_LABEL_COL].mean()
    assert rate["verified"] < rate["not_verified"]
    # 3. But some OTP-verified rows are still labelled fraud.
    n_verified_fraud = ((data["otp_status"] == "verified") & (data[config.HIDDEN_LABEL_COL] == 1)).sum()
    print("OTP-verified rows labelled fraud:", n_verified_fraud)
    assert n_verified_fraud > 0


def test_combination_of_device_and_location_adds_extra_risk():
    base = logit()
    single_sum = (logit(device_status="new") - base) + (logit(location_context="foreign") - base)
    combo_gain = logit(device_status="new", location_context="foreign") - base
    assert combo_gain > single_sum        # interaction term makes the combination worse


def test_high_amount_with_unverified_otp_adds_extra_risk():
    plain = logit(otp_status="not_verified", amount=20.0)
    big = logit(otp_status="not_verified", amount=1000.0)
    big_verified = logit(otp_status="verified", amount=1000.0)
    amount_only = big_verified - logit(otp_status="verified", amount=20.0)
    assert big - plain == pytest.approx(amount_only + config.INTERACTION_WEIGHTS["otp_not_verified_and_high_amount"])


def test_high_frequency_at_night_adds_extra_risk():
    freq_only = logit(txn_frequency=7) - logit()
    night_only = logit(time_context="night") - logit()
    both = logit(txn_frequency=7, time_context="night") - logit()
    assert both == pytest.approx(freq_only + night_only + config.INTERACTION_WEIGHTS["high_frequency_and_unusual_time"])


def test_suspicious_boost_increases_fraud_rate():
    rates = [generate_behavioural_data(n_samples=20000, suspicious_boost=b)[config.HIDDEN_LABEL_COL].mean()
             for b in (0.0, 0.1, 0.3)]
    print("fraud rate for boost 0.0 / 0.1 / 0.3:", [round(float(r), 4) for r in rates])
    assert rates[0] < rates[1] < rates[2]


def test_suspicious_boost_changes_share_of_suspicious_rows():
    low = generate_behavioural_data(n_samples=10000, suspicious_boost=0.0)
    high = generate_behavioural_data(n_samples=10000, suspicious_boost=0.5)
    assert (high["device_status"] != "known").mean() > (low["device_status"] != "known").mean()


def test_invalid_boost_rejected():
    with pytest.raises(ValueError):
        generate_behavioural_data(n_samples=10, suspicious_boost=1.5)


def test_no_hidden_label_in_feature_list(data):
    for hidden in [config.HIDDEN_LABEL_COL, config.DATA_SOURCE_COL, *config.INTERNAL_COLS]:
        assert hidden not in config.TRACK_B_FEATURES
    X, y = split_features_labels(data)
    assert list(X.columns) == config.TRACK_B_FEATURES
    assert config.HIDDEN_LABEL_COL not in X.columns
    assert y.name == config.HIDDEN_LABEL_COL
    with pytest.raises(ValueError):
        assert_no_leakage(config.TRACK_B_FEATURES + [config.HIDDEN_LABEL_COL])


def test_internals_only_when_requested():
    plain = generate_behavioural_data(n_samples=100)
    debug = generate_behavioural_data(n_samples=100, include_internals=True)
    assert "risk_logit" not in plain.columns
    assert {"risk_logit", "fraud_probability"} <= set(debug.columns)
    X, _ = split_features_labels(debug)            # internals never end up in X
    assert not set(config.INTERNAL_COLS) & set(X.columns)


def test_single_row_generation_for_simulator():
    row = generate_behavioural_data(n_samples=1, rng=np.random.default_rng(1))
    assert len(row) == 1
