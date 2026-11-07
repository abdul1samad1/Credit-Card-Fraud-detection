"""Tests for src/predict.py using the REAL saved models."""
import pandas as pd
import pytest

from src import config, predict
from src.predict import (ModelNotFoundError, OTP_NOTE, predict_track_a, predict_track_b,
                         predict_track_b_batch)
from src.synthetic_data import generate_behavioural_data
from src.validation import check_credit_limit, validate_transaction

NORMAL = dict(amount=80, available_limit=5000, otp_status="verified", device_status="known",
              time_context="day", location_context="usual", txn_frequency=1)
SUSPICIOUS = dict(NORMAL, amount=2500, device_status="unusual", time_context="night",
                  location_context="foreign", txn_frequency=8)        # note: OTP is still verified


def run(raw, **kw):
    v = validate_transaction(raw)
    assert v.is_valid, v.errors
    return predict_track_b(v.cleaned_values, **kw)


def test_models_load_once_and_are_cached():
    a = predict.load_track_b()
    assert predict.load_track_b() is a
    assert a["metadata"]["data_source"] == config.DATA_SOURCE_TRACK_B


def test_missing_model_gives_clear_error(tmp_path):
    with pytest.raises(ModelNotFoundError, match="python -m src.train_model --track B"):
        predict_track_b_batch([NORMAL], models_dir=tmp_path)


def test_result_fields_and_ranges():
    r = run(NORMAL)
    assert set(r) >= {"probability", "risk_score", "prediction", "threshold", "explanations", "otp_note"}
    assert 0 <= r["probability"] <= 1 and 0 <= r["risk_score"] <= 100
    assert r["prediction"] in (config.LABEL_SAFE, config.LABEL_HIGH_RISK)
    assert r["threshold"] == pytest.approx(predict.load_track_b()["metadata"]["threshold"])
    assert r["risk_score"] == round(r["probability"] * 100)


def test_normal_case_is_lower_risk_than_suspicious_case():
    normal, sus = run(NORMAL), run(SUSPICIOUS)
    assert normal["probability"] < sus["probability"]
    assert normal["prediction"] == config.LABEL_SAFE
    assert sus["prediction"] == config.LABEL_HIGH_RISK


def test_otp_verified_but_suspicious_is_still_high_risk_with_note():
    r = run(SUSPICIOUS)                                    # otp_status == verified
    assert r["prediction"] == config.LABEL_HIGH_RISK
    assert r["otp_note"] == OTP_NOTE and "does not guarantee safety" in r["otp_note"]


def test_no_otp_note_when_safe_or_otp_not_verified():
    assert run(NORMAL)["otp_note"] is None
    assert run(dict(SUSPICIOUS, otp_status="not_verified"))["otp_note"] is None


def test_otp_not_verified_scores_higher_than_verified():
    assert run(dict(NORMAL, otp_status="not_verified"))["probability"] > run(NORMAL)["probability"]


def test_threshold_override_changes_the_label():
    sus_default = run(SUSPICIOUS)
    assert run(SUSPICIOUS, threshold_override=0.999)["prediction"] == config.LABEL_SAFE
    assert run(NORMAL, threshold_override=1e-6)["prediction"] == config.LABEL_HIGH_RISK
    assert run(SUSPICIOUS, threshold_override=0.999)["threshold"] == 0.999
    assert run(SUSPICIOUS, threshold_override=0.999)["probability"] == sus_default["probability"]


@pytest.mark.parametrize("bad", [0, 1, -0.2, 1.5])
def test_invalid_threshold_override_rejected(bad):
    with pytest.raises(ValueError):
        run(NORMAL, threshold_override=bad)


def test_batch_and_single_predictions_agree():
    data = generate_behavioural_data(n_samples=30, suspicious_boost=0.5, seed=7)
    batch = predict_track_b_batch(data, explain="none")
    for i in range(0, 30, 6):
        single = predict_track_b(data.iloc[i][config.TRACK_B_FEATURES].to_dict())
        assert single["probability"] == pytest.approx(batch["probability"].iloc[i])
        assert single["risk_score"] == batch["risk_score"].iloc[i]
        assert single["prediction"] == batch["prediction"].iloc[i]


def test_batch_ignores_hidden_label_column():
    data = generate_behavioural_data(n_samples=40, seed=3)
    with_label = predict_track_b_batch(data, explain="none")
    without = predict_track_b_batch(data[config.TRACK_B_FEATURES], explain="none")
    pd.testing.assert_frame_equal(with_label, without)


def test_batch_missing_column_raises():
    with pytest.raises(KeyError):
        predict_track_b_batch(pd.DataFrame([{"amount": 5}]))


def test_batch_explains_only_high_risk_by_default():
    data = generate_behavioural_data(n_samples=300, suspicious_boost=0.4, seed=11)
    out = predict_track_b_batch(data)
    high = out["prediction"] == config.LABEL_HIGH_RISK
    assert high.any() and (~high).any()
    assert all(len(e) > 0 for e in out.loc[high, "explanations"])
    assert all(e == [] for e in out.loc[~high, "explanations"])


def test_explanations_are_non_empty_sorted_and_model_based():
    r = run(SUSPICIOUS)
    ex = r["explanations"]
    assert 1 <= len(ex) <= config.EXPLAIN_TOP_N
    drops = [e["probability_drop"] for e in ex]
    assert drops == sorted(drops, reverse=True) and all(d >= config.EXPLAIN_MIN_DROP for d in drops)
    assert all(e["text"] for e in ex)
    # The reported drop is exactly what the real model says when that one feature is replaced.
    top = ex[0]
    changed = dict(SUSPICIOUS, **{top["feature"]: config.EXPLAIN_BASELINES[top["feature"]]})
    new_prob = run(changed)["probability"]
    assert r["probability"] - new_prob == pytest.approx(top["probability_drop"], abs=1e-4)


def test_explanations_name_the_risky_features():
    features = {e["feature"] for e in run(SUSPICIOUS)["explanations"]}
    assert features & {"device_status", "location_context", "time_context", "amount", "txn_frequency"}
    assert "otp_status" not in features                   # OTP is verified: nothing to explain there


def test_empty_batch():
    assert len(predict_track_b_batch(pd.DataFrame(columns=config.TRACK_B_FEATURES))) == 0


# --- credit limit never changes the AI prediction -------------------------------
def test_limit_status_never_changes_prediction():
    for raw in (NORMAL, SUSPICIOUS):
        assert check_credit_limit(raw["amount"], 1) == config.LIMIT_EXCEEDED
        assert check_credit_limit(raw["amount"], 1_000_000) == config.LIMIT_WITHIN
        a, b = run(dict(raw, available_limit=1)), run(dict(raw, available_limit=1_000_000))
        assert a["probability"] == b["probability"] and a["prediction"] == b["prediction"]
    # a limit-exceeded transaction is not automatically HIGH RISK
    assert run(dict(NORMAL, available_limit=1))["prediction"] == config.LABEL_SAFE


# --- Track A ---------------------------------------------------------------------
@pytest.fixture(scope="module")
def holdout():
    path = config.DATA_DIR / config.HOLDOUT_SAMPLE_FILE
    if not path.exists():
        pytest.skip("hold-out sample not generated (run the Track A training first)")
    return pd.read_csv(path)


def test_track_a_prediction_on_holdout_sample(holdout):
    out = predict_track_a(holdout)                          # 'Class' column is ignored
    assert len(out) == len(holdout)
    assert set(out["prediction"]) <= {config.LABEL_SAFE, config.LABEL_HIGH_RISK}
    assert out["risk_score"].between(0, 100).all()
    assert "anonymised PCA features" in out.attrs["note"]
    assert out.attrs["data_source"] in (config.DATA_SOURCE_REAL, config.DATA_SOURCE_FALLBACK)
    assert out.loc[holdout["Class"] == 1, "probability"].mean() > out.loc[holdout["Class"] == 0, "probability"].mean()


def test_track_a_threshold_override_and_missing_columns(holdout):
    strict = (predict_track_a(holdout, threshold_override=0.999)["prediction"] == config.LABEL_HIGH_RISK).sum()
    normal = (predict_track_a(holdout)["prediction"] == config.LABEL_HIGH_RISK).sum()
    assert strict <= normal
    with pytest.raises(KeyError):
        predict_track_a(holdout[["Time", "Amount"]])
