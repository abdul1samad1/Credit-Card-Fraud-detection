"""Prediction engine (no Streamlit). Uses the REAL models saved by train_model.py.

* Track B (behavioural): single and batch prediction, risk score, explanations.
* Track A (Kaggle V1..V28): prediction for the hold-out sample only.

Models and metadata are loaded once and kept in a module-level cache.
Credit-limit checking is NOT done here (see validation.check_credit_limit).
"""
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from src import config
from src.synthetic_data import assert_no_leakage

TRACK_A_NOTE = ("Track A uses anonymised PCA features (V1 to V28), so the individual inputs have no "
                "human meaning. Only limited explanations are possible: the score reflects the "
                "combination of all 30 numbers, not a single understandable reason.")

OTP_NOTE = ("OTP was verified, but the model still rates this transaction HIGH RISK. OTP verification "
            "lowers risk but does not guarantee safety: a fraudster can pass OTP through a SIM swap, "
            "phishing, or by tricking the customer into sharing the code.")

# Short, readable description of each risky value (the ranking of reasons is model-based;
# these phrases only describe the value).
_PHRASES = {
    "otp_status": {"not_verified": "OTP was not verified", "not_required": "OTP was not required"},
    "device_status": {"new": "The device is new", "unusual": "The device is unusual"},
    "time_context": {"night": "The transaction happened at night", "evening": "The transaction happened in the evening"},
    "location_context": {"new_city": "The location is a new city", "foreign": "The location is foreign"},
}

_CACHE = {}


class ModelNotFoundError(FileNotFoundError):
    """A saved model or metadata file is missing (training has not been run)."""


# --------------------------------------------------------------------------- #
# Loading (cached)
# --------------------------------------------------------------------------- #
def _load(track, model_file, meta_file, models_dir):
    models_dir = Path(models_dir) if models_dir else config.get_models_dir()
    key = (track, str(models_dir))
    if key not in _CACHE:
        model_path, meta_path = models_dir / model_file, models_dir / meta_file
        for path in (model_path, meta_path):
            if not path.exists():
                raise ModelNotFoundError(
                    f"{path.name} not found in {models_dir}. Train first: python -m src.train_model --track {track}")
        with open(meta_path, encoding="utf-8") as f:
            meta = json.load(f)
        _CACHE[key] = {"model": joblib.load(model_path), "metadata": meta}
    return _CACHE[key]


def load_track_b(models_dir=None):
    """Return {'model', 'metadata'} for Track B (loaded once)."""
    return _load("B", config.TRACK_B_MODEL_FILE, config.TRACK_B_METADATA_FILE, models_dir)


def load_track_a(models_dir=None):
    """Return {'model', 'metadata'} for Track A (loaded once)."""
    return _load("A", config.TRACK_A_MODEL_FILE, config.TRACK_A_METADATA_FILE, models_dir)


def clear_cache():
    """Forget loaded models (used by tests and after retraining)."""
    _CACHE.clear()


# --------------------------------------------------------------------------- #
# Shared helpers
# --------------------------------------------------------------------------- #
def _resolve_threshold(default, override):
    if override is None:
        return float(default)
    if not 0.0 < float(override) < 1.0:
        raise ValueError("threshold_override must be between 0 and 1 (exclusive).")
    return float(override)


def _label(probability, threshold):
    return np.where(probability >= threshold, config.LABEL_HIGH_RISK, config.LABEL_SAFE)


def _risk_score(probability):
    """Risk score 0..100 = probability in percent."""
    return np.rint(np.asarray(probability) * 100).astype(int)


# --------------------------------------------------------------------------- #
# Explanations (model based)
# --------------------------------------------------------------------------- #
def _sentence(feature, value, risk_points, baseline):
    if feature == config.AMOUNT_COL:
        what = f"The amount ({float(value):,.2f}) is higher than a typical transaction (about {baseline:,.2f})"
    elif feature == config.FREQ_COL:
        what = f"{int(value)} transactions in the last hour is more than usual"
    else:
        what = _PHRASES.get(feature, {}).get(value, f"{feature} = {value}")
    return f"{what}: replacing it with the usual value ('{baseline}') would lower the risk score by {risk_points} points."


def explain_batch(features, probabilities, rows=None):
    """Counterfactual explanations for the selected rows.

    For every row and every feature: replace that one feature by its lowest-risk /
    typical baseline (config.EXPLAIN_BASELINES), score again with the real model, and
    measure how much the probability falls. The features with the biggest fall (at
    least 1 percentage point) are the reasons, strongest first.

    Limitation: features are replaced one at a time, so risk that only appears from a
    COMBINATION of features is shared between them rather than reported as one reason.
    Returns a list (one entry per row in `rows`) of lists of dicts.
    """
    model = load_track_b()["model"]
    features = features.reset_index(drop=True)
    rows = list(range(len(features))) if rows is None else list(rows)
    if not rows:
        return []
    base = features.iloc[rows].reset_index(drop=True)
    base_prob = np.asarray(probabilities)[rows]
    names = config.TRACK_B_FEATURES

    # One big frame: [baseline-for-feature-1 for all rows, baseline-for-feature-2 ..., ...]
    frames = []
    for name in names:
        changed = base.copy()
        changed[name] = config.EXPLAIN_BASELINES[name]
        frames.append(changed)
    cf_prob = model.predict_proba(pd.concat(frames, ignore_index=True))[:, 1].reshape(len(names), len(base))

    explanations = []
    for i in range(len(base)):
        items = []
        for j, name in enumerate(names):
            drop = float(base_prob[i] - cf_prob[j, i])
            if drop >= config.EXPLAIN_MIN_DROP:
                value = base.at[i, name]
                points = int(round(drop * 100))
                baseline = config.EXPLAIN_BASELINES[name]
                items.append({"feature": name,
                              "value": value.item() if hasattr(value, "item") else value,
                              "baseline_value": baseline, "probability_drop": round(drop, 4),
                              "risk_points": points, "text": _sentence(name, value, points, baseline)})
        items.sort(key=lambda d: d["probability_drop"], reverse=True)
        explanations.append(items[:config.EXPLAIN_TOP_N])
    return explanations


# --------------------------------------------------------------------------- #
# Track B prediction
# --------------------------------------------------------------------------- #
def predict_track_b_batch(rows, threshold_override=None, explain="high_risk", models_dir=None):
    """Predict many Track B transactions with ONE vectorised model call.

    rows    : list of dicts or DataFrame. Only config.TRACK_B_FEATURES columns are passed to
              the model - any other column (e.g. a hidden label) is ignored.
    explain : 'high_risk' (explain only HIGH RISK rows), 'all', or 'none'.
    Returns a DataFrame with probability, risk_score, prediction, threshold,
    explanations (list of dicts) and otp_note, in the same row order.
    """
    bundle = load_track_b(models_dir)
    threshold = _resolve_threshold(bundle["metadata"]["threshold"], threshold_override)
    df = pd.DataFrame(rows) if not isinstance(rows, pd.DataFrame) else rows
    missing = [c for c in config.TRACK_B_FEATURES if c not in df.columns]
    if missing:
        raise KeyError(f"Missing model feature columns: {missing}")
    features = df[config.TRACK_B_FEATURES].reset_index(drop=True)    # nothing but the features
    assert_no_leakage(features.columns)
    if features.empty:                                  # nothing to score (sklearn rejects 0 rows)
        return pd.DataFrame(columns=["probability", "risk_score", "prediction", "threshold",
                                     "explanations", "otp_note"])

    probability = bundle["model"].predict_proba(features)[:, 1]
    prediction = _label(probability, threshold)
    out = pd.DataFrame({
        "probability": probability,
        "risk_score": _risk_score(probability),
        "prediction": prediction,
        "threshold": threshold,
    }, index=df.index)

    if explain == "none":
        wanted = []
    elif explain == "all":
        wanted = list(range(len(features)))
    else:
        wanted = [i for i, p in enumerate(prediction) if p == config.LABEL_HIGH_RISK]
    explanations = [[] for _ in range(len(features))]
    for i, items in zip(wanted, explain_batch(features, probability, wanted)):
        explanations[i] = items
    out["explanations"] = explanations
    out["otp_note"] = [OTP_NOTE if (o == "verified" and p == config.LABEL_HIGH_RISK) else None
                       for o, p in zip(features["otp_status"], prediction)]
    return out


def predict_track_b(cleaned_values, threshold_override=None, models_dir=None):
    """Predict ONE transaction (the cleaned_values from validation) with the saved Track B model.

    Returns a dict: probability, risk_score (0-100), prediction ('SAFE' / 'HIGH RISK'),
    threshold, explanations, otp_note, model_name.
    """
    result = predict_track_b_batch([{k: cleaned_values[k] for k in config.TRACK_B_FEATURES}],
                                   threshold_override=threshold_override, explain="all",
                                   models_dir=models_dir)
    row = result.iloc[0]
    return {
        "probability": float(row["probability"]),
        "risk_score": int(row["risk_score"]),
        "prediction": str(row["prediction"]),
        "threshold": float(row["threshold"]),
        "explanations": row["explanations"],
        "otp_note": row["otp_note"],
        "model_name": load_track_b(models_dir)["metadata"]["selected_model"],
    }


# --------------------------------------------------------------------------- #
# Track A prediction (Kaggle hold-out sample)
# --------------------------------------------------------------------------- #
def predict_track_a(rows, threshold_override=None, models_dir=None):
    """Predict rows with Track A columns (Time, Amount, V1..V28). A 'Class' column is ignored.

    Returns a DataFrame with probability, risk_score, prediction, threshold.
    The text in `result.attrs['note']` (also TRACK_A_NOTE) explains why only limited
    explanations are possible, and `result.attrs['data_source']` says which data trained it.
    """
    bundle = load_track_a(models_dir)
    threshold = _resolve_threshold(bundle["metadata"]["threshold"], threshold_override)
    df = rows if isinstance(rows, pd.DataFrame) else pd.DataFrame(rows)
    missing = [c for c in config.TRACK_A_FEATURES if c not in df.columns]
    if missing:
        raise KeyError(f"Missing Track A columns: {missing}")
    probability = bundle["model"].predict_proba(df[config.TRACK_A_FEATURES])[:, 1]
    out = pd.DataFrame({"probability": probability, "risk_score": _risk_score(probability),
                        "prediction": _label(probability, threshold), "threshold": threshold}, index=df.index)
    out.attrs["note"] = TRACK_A_NOTE
    out.attrs["data_source"] = bundle["metadata"]["data_source"]
    return out
