"""Track B: synthetic behavioural security dataset (ALL DATA HERE IS ARTIFICIAL).

How a row is made
-----------------
1. Draw the features (amount, OTP, device, time, location, frequency). A share
   of rows (``suspicious_boost``) is drawn from a SUSPICIOUS profile.
2. Compute a risk "logit" = base bias + feature weights + interaction terms
   + Gaussian noise.
3. probability = sigmoid(logit);  label ~ Bernoulli(probability).

There are no if/else fraud rules: the label is random but follows the risk.
The label is stored in the hidden column ``is_fraud_synthetic`` and is never
part of the model feature list (config.TRACK_B_FEATURES).
"""
import numpy as np
import pandas as pd

from src import config


def sigmoid(x):
    """Logistic function: turns any real number into a probability in (0, 1)."""
    return 1.0 / (1.0 + np.exp(-x))


# --------------------------------------------------------------------------- #
# Step 1: draw features
# --------------------------------------------------------------------------- #
def _draw_features(n, profile, rng):
    """Draw n rows of features from one profile (normal or suspicious)."""
    data = {}
    amount = rng.lognormal(profile["amount_log_mean"], profile["amount_log_sigma"], n)
    data[config.AMOUNT_COL] = np.clip(amount, config.AMOUNT_MIN, config.AMOUNT_MAX).round(2)
    for col in config.CATEGORICAL_COLS:
        data[col] = rng.choice(config.CATEGORY_VALUES[col], size=n, p=profile[col])
    freq = rng.poisson(profile["freq_poisson_lambda"], n)
    data[config.FREQ_COL] = np.minimum(freq, config.FREQ_MAX).astype("int64")
    return pd.DataFrame(data)


def draw_features(n, suspicious_boost, rng):
    """Draw n feature rows; each row is 'suspicious-looking' with probability suspicious_boost."""
    if not 0.0 <= suspicious_boost <= 1.0:
        raise ValueError("suspicious_boost must be between 0 and 1.")
    normal = _draw_features(n, config.NORMAL_PROFILE, rng)
    suspicious = _draw_features(n, config.SUSPICIOUS_PROFILE, rng)
    is_suspicious = rng.random(n) < suspicious_boost
    # Column by column: take the suspicious value where the row is suspicious.
    df = normal.copy()
    for col in config.TRACK_B_FEATURES:
        df[col] = np.where(is_suspicious, suspicious[col].to_numpy(), normal[col].to_numpy())
    return df


# --------------------------------------------------------------------------- #
# Step 2: risk logit
# --------------------------------------------------------------------------- #
def compute_risk_logit(features, base_bias=config.BASE_BIAS):
    """Noise-free risk logit of each row (base bias + weights + interactions).

    Positive numbers mean riskier. This function only reads feature columns.
    """
    amount_z = (np.log(features[config.AMOUNT_COL]) - config.NORMAL_PROFILE["amount_log_mean"]) \
        / config.NORMAL_PROFILE["amount_log_sigma"]
    logit = base_bias + config.AMOUNT_WEIGHT * amount_z
    logit = logit + config.FREQ_WEIGHT * np.maximum(features[config.FREQ_COL] - config.FREQ_FREE_LIMIT, 0)

    for col in config.CATEGORICAL_COLS:
        logit = logit + features[col].map(config.RISK_WEIGHTS[col]).astype("float64")

    # Interaction terms: extra risk only when two risky things happen together.
    w = config.INTERACTION_WEIGHTS
    bad_device = features["device_status"] != "known"
    bad_location = features["location_context"] != "usual"
    otp_missing = features["otp_status"] == "not_verified"
    high_amount = features[config.AMOUNT_COL] >= config.HIGH_AMOUNT
    high_freq = features[config.FREQ_COL] >= config.HIGH_FREQUENCY
    night = features["time_context"] == "night"
    logit = logit + w["unfamiliar_device_and_unusual_location"] * (bad_device & bad_location)
    logit = logit + w["otp_not_verified_and_high_amount"] * (otp_missing & high_amount)
    logit = logit + w["high_frequency_and_unusual_time"] * (high_freq & night)
    return logit.astype("float64")


def _calibrate_bias(base_logit_without_bias, noise, target_rate):
    """Find the base bias so that the average fraud probability equals target_rate (bisection)."""
    low, high = -30.0, 30.0
    for _ in range(60):
        mid = (low + high) / 2
        if sigmoid(base_logit_without_bias + noise + mid).mean() > target_rate:
            high = mid
        else:
            low = mid
    return (low + high) / 2


# --------------------------------------------------------------------------- #
# Step 3: full dataset
# --------------------------------------------------------------------------- #
def generate_behavioural_data(n_samples=config.TRACK_B_N_SAMPLES,
                              suspicious_boost=config.DEFAULT_SUSPICIOUS_BOOST,
                              target_fraud_rate=None,
                              seed=config.RANDOM_STATE,
                              rng=None,
                              include_internals=False):
    """Generate the Track B synthetic dataset.

    suspicious_boost  : share (0-1) of rows drawn from the suspicious profile.
    target_fraud_rate : if given, the base bias is calibrated so that the average
                        fraud probability equals this value. If None, the fixed
                        config.BASE_BIAS is used (so suspicious_boost changes the rate).
    rng               : optional numpy Generator (the simulator passes its own).
    include_internals : also return risk_logit and fraud_probability (debug only).

    Returns a DataFrame with the model features, the hidden label
    ``is_fraud_synthetic`` and a ``data_source`` marker. ``df.attrs`` holds metadata.
    """
    if n_samples < 1:
        raise ValueError("n_samples must be at least 1.")
    if rng is None:
        rng = np.random.default_rng(seed)

    df = draw_features(n_samples, suspicious_boost, rng)
    noise = rng.normal(0.0, config.NOISE_SD, n_samples)

    bias = config.BASE_BIAS
    if target_fraud_rate is not None:
        if not 0.0 < target_fraud_rate < 1.0:
            raise ValueError("target_fraud_rate must be between 0 and 1.")
        bias = _calibrate_bias(compute_risk_logit(df, base_bias=0.0), noise, target_fraud_rate)

    logit = compute_risk_logit(df, base_bias=bias) + noise
    probability = sigmoid(logit)
    label = (rng.random(n_samples) < probability).astype("int8")   # Bernoulli draw

    df[config.HIDDEN_LABEL_COL] = label
    df[config.DATA_SOURCE_COL] = config.DATA_SOURCE_TRACK_B
    if include_internals:
        df["risk_logit"] = logit
        df["fraud_probability"] = probability

    df.attrs.update({
        "data_source": config.DATA_SOURCE_TRACK_B,
        "is_synthetic": True,
        "suspicious_boost": suspicious_boost,
        "base_bias_used": float(bias),
        "seed": seed,
    })
    return df


# --------------------------------------------------------------------------- #
# Keeping the hidden label away from models
# --------------------------------------------------------------------------- #
def assert_no_leakage(columns):
    """Raise if the hidden label or an internal helper column is in `columns`."""
    forbidden = {config.HIDDEN_LABEL_COL, config.DATA_SOURCE_COL, *config.INTERNAL_COLS}
    leaked = forbidden.intersection(columns)
    if leaked:
        raise ValueError(f"Hidden/internal columns must never be model inputs: {sorted(leaked)}")


def split_features_labels(df):
    """Return (X, y): X has ONLY the model feature columns, y is the hidden label."""
    assert_no_leakage(config.TRACK_B_FEATURES)
    return df[config.TRACK_B_FEATURES].copy(), df[config.HIDDEN_LABEL_COL].copy()


if __name__ == "__main__":
    data = generate_behavioural_data()
    print("Track B summary (SYNTHETIC data)")
    print(f"  data_source: {data.attrs['data_source']}")
    print(f"  n_rows: {len(data)}")
    print(f"  fraud_rate: {data[config.HIDDEN_LABEL_COL].mean():.4f}")
    for col in config.CATEGORICAL_COLS:
        print(f"  {col}: {data[col].value_counts(normalize=True).round(3).to_dict()}")
    print(f"  amount median: {data[config.AMOUNT_COL].median():.2f}  max: {data[config.AMOUNT_COL].max():.2f}")
