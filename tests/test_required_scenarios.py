"""The 19 scenarios required by MASTER_PROMPT.md (Phase 7), one readable test each, in order.

Run only this file:   python -m pytest tests/test_required_scenarios.py -v

Everything here uses the REAL saved models and a temporary database (see conftest.py).
Some scenarios overlap with other test files on purpose: this file is the one to show the teacher.
"""
import math

import pytest

from apptest_helpers import FakeClock, no_exception, open_page
from src import config, database, predict, validation
from src.simulator import TransactionSimulator
from src.synthetic_data import generate_behavioural_data

NORMAL = dict(config.MANUAL_PRESETS["Normal purchase"])


def assess(raw, threshold_override=None):
    """The same steps as the Manual Testing page: validate -> model -> credit-limit rule -> save."""
    check = validation.validate_transaction(raw)
    if not check.is_valid:
        return {"errors": check.errors, "warnings": check.warnings, "saved_id": None, "result": None}
    c = check.cleaned_values
    result = predict.predict_track_b(c, threshold_override=threshold_override)
    limit = validation.check_credit_limit(c["amount"], c["available_limit"])
    saved_id = database.insert_transaction({
        **{k: c[k] for k in ("amount", "available_limit", "otp_status", "device_status", "time_context",
                             "location_context", "txn_frequency")},
        "limit_status": limit, "prediction": result["prediction"], "risk_score": result["risk_score"],
        "probability": result["probability"], "threshold": result["threshold"],
        "explanations": result["explanations"], "source": config.SOURCE_MANUAL})
    return {"errors": [], "warnings": check.warnings, "result": result, "limit": limit, "saved_id": saved_id}


def vary(**changes):
    return {**NORMAL, **changes}


def make_simulator(speed=5, **kwargs):
    clock = FakeClock()
    return TransactionSimulator(speed=speed, clock=clock, seed=7, **kwargs), clock


def run_for(sim, clock, seconds):
    created = 0
    for _ in range(seconds):
        clock.advance(1)
        created += len(sim.tick())
    return created


# ============================================================================ transactions ====
def test_01_normal_transaction():
    out = assess(NORMAL)
    assert out["errors"] == [] and out["result"]["prediction"] == config.LABEL_SAFE
    assert out["result"]["risk_score"] < 10 and out["limit"] == config.LIMIT_WITHIN
    assert database.count_transactions() == 1


def test_02_credit_limit_exceeded():
    out = assess(config.MANUAL_PRESETS["Limit exceeded"])
    assert out["limit"] == config.LIMIT_EXCEEDED
    assert out["result"]["prediction"] == config.LABEL_SAFE               # exceeding the limit is not fraud by itself
    bigger_limit = assess({**config.MANUAL_PRESETS["Limit exceeded"], "available_limit": 100000})
    assert bigger_limit["limit"] == config.LIMIT_WITHIN
    assert bigger_limit["result"]["probability"] == out["result"]["probability"]      # the AI result did not change


def test_03_otp_verified_but_suspicious():
    out = assess(config.MANUAL_PRESETS["OTP verified but suspicious"])
    r = out["result"]
    assert r["prediction"] == config.LABEL_HIGH_RISK                      # OTP verified does NOT force SAFE
    assert database.fetch_transactions()[0]["otp_status"] == "verified"
    assert r["otp_note"] and "does not guarantee safety" in r["otp_note"]
    assert r["explanations"]


def test_04_otp_not_verified():
    preset = config.MANUAL_PRESETS["OTP not verified"]
    r = assess(preset)["result"]
    assert preset["otp_status"] == "not_verified" and r["prediction"] == config.LABEL_HIGH_RISK
    assert r["probability"] > assess({**preset, "otp_status": "verified"})["result"]["probability"]
    assert r["otp_note"] is None                                          # the note is only for verified-but-risky


def test_05_unusual_device():
    preset = config.MANUAL_PRESETS["Unusual device"]
    r = assess(preset)["result"]
    assert r["prediction"] == config.LABEL_HIGH_RISK
    assert r["probability"] > assess({**preset, "device_status": "known"})["result"]["probability"]
    assert "device_status" in {e["feature"] for e in r["explanations"]}   # the model-based reasons name the device


def test_06_unusual_transaction_time():
    preset = config.MANUAL_PRESETS["Unusual time"]
    r = assess(preset)["result"]
    assert preset["time_context"] == "night" and r["prediction"] == config.LABEL_HIGH_RISK
    assert r["probability"] > assess({**preset, "time_context": "day"})["result"]["probability"]


def test_07_high_transaction_frequency():
    preset = config.MANUAL_PRESETS["High frequency"]
    r = assess(preset)["result"]
    assert r["prediction"] == config.LABEL_HIGH_RISK
    assert r["probability"] > assess({**preset, "txn_frequency": 1})["result"]["probability"]
    assert "txn_frequency" in {e["feature"] for e in r["explanations"]}


def test_08_new_transaction_values():
    """Values that were never in the training data are still scored by the real model."""
    training = generate_behavioural_data()                                 # the same data the model was trained on
    seen_amounts = set(training["amount"])
    new_values = [vary(amount=4321.98, device_status="new"), vary(amount=77.77, txn_frequency=5),
                  vary(amount=219.19, location_context="foreign"), vary(amount=3.33),
                  vary(amount=987.65, otp_status="not_required", time_context="evening")]
    probabilities = []
    for raw in new_values:
        assert raw["amount"] not in seen_amounts                           # genuinely new
        out = assess(raw)
        assert out["errors"] == [] and 0 <= out["result"]["probability"] <= 1
        probabilities.append(out["result"]["probability"])
    assert len(set(probabilities)) >= 4                                    # not a constant answer
    assert database.count_transactions() == 5


# ============================================================================ invalid input ====
def test_09_missing_amount():
    for raw in ({k: v for k, v in NORMAL.items() if k != "amount"}, {**NORMAL, "amount": None}, {**NORMAL, "amount": ""}):
        out = assess(raw)
        assert out["result"] is None and out["saved_id"] is None
        assert any("Amount is missing" in e for e in out["errors"])
    assert database.count_transactions() == 0


def test_10_invalid_credit_limit():
    for bad in (-500, 0, "abc", float("nan"), float("inf"), None):
        out = assess({**NORMAL, "available_limit": bad})
        assert out["result"] is None and out["saved_id"] is None, bad
        assert any("limit" in e.lower() for e in out["errors"]), bad
    assert database.count_transactions() == 0


# ============================================================================ simulator ====
def test_11_start_simulation():
    sim, clock = make_simulator(speed=5)
    assert sim.state == "idle"
    assert sim.start() is True and sim.state == "running"
    assert run_for(sim, clock, 3) == 15
    rows = database.fetch_transactions()
    assert len(rows) == 15 and all(r["source"] == "simulation" and r["session_id"] == sim.session_id for r in rows)
    # every row was scored by the real model: re-scoring the stored inputs gives the same answer
    again = predict.predict_track_b_batch([{k: r[k] for k in config.TRACK_B_FEATURES} for r in rows], explain="none")
    assert [round(p, 6) for p in again["probability"]] == [round(r["probability"], 6) for r in rows]


def test_12_pause_simulation():
    sim, clock = make_simulator()
    sim.start()
    run_for(sim, clock, 2)
    assert sim.pause() is True and sim.state == "paused"
    before = database.count_transactions()
    assert run_for(sim, clock, 30) == 0 and database.count_transactions() == before     # no growth while paused


def test_13_resume_simulation():
    sim, clock = make_simulator()
    sim.start()
    run_for(sim, clock, 2)
    sim.pause()
    clock.advance(600)                                                     # ten minutes pass
    assert sim.resume() is True and sim.state == "running"
    assert run_for(sim, clock, 1) == 5                                     # one second of work: no burst
    assert run_for(sim, clock, 2) == 10                                    # and it continues normally


def test_14_stop_simulation():
    sim, clock = make_simulator()
    sim.start()
    run_for(sim, clock, 2)
    assert sim.stop() is True and sim.state == "stopped"
    n = database.count_transactions()
    assert run_for(sim, clock, 30) == 0 and database.count_transactions() == n
    assert sim.pause() is False and sim.resume() is False                  # nothing to pause/resume when stopped


def test_15_reset_simulation():
    sim, clock = make_simulator()
    sim.start()
    run_for(sim, clock, 2)
    old_session, stored = sim.session_id, database.count_transactions()
    assert sim.reset(confirm=True) is True
    assert sim.state == "idle" and sim.counters["generated"] == 0 and sim.session_id != old_session
    assert database.count_transactions() == stored                          # stored rows are kept (as approved)


def test_16_reset_without_confirmation():
    sim, clock = make_simulator()
    sim.start()
    run_for(sim, clock, 2)
    before = (sim.state, sim.session_id, dict(sim.counters), database.count_transactions())
    for not_confirmed in (False, None, "yes", 1):
        assert sim.reset(not_confirmed) is False
    assert sim.reset() is False
    assert (sim.state, sim.session_id, dict(sim.counters), database.count_transactions()) == before
    assert database.reset_database() is False and database.count_transactions() == before[3]   # same for the database


# ============================================================================ safety of the design ====
def test_17_hidden_label_never_enters_model_features():
    seen = []

    def spy(features):
        seen.append(list(features.columns))
        return predict.predict_track_b_batch(features)

    sim, clock = make_simulator(predictor=spy)
    sim.start()
    run_for(sim, clock, 3)
    assert seen and all(columns == config.TRACK_B_FEATURES for columns in seen)
    assert config.HIDDEN_LABEL_COL not in config.TRACK_B_FEATURES
    assert config.HIDDEN_LABEL_COL not in predict.load_track_b()["metadata"]["feature_list"]
    assert config.HIDDEN_LABEL_COL not in " ".join(predict.load_track_b()["model"].named_steps["prep"].get_feature_names_out())
    assert database.summary_stats()["synthetic_evaluation"]["labelled_rows"] == 15      # label exists, but only in its own table
    assert config.HIDDEN_LABEL_COL not in database.fetch_transactions()[0]


def test_18_unique_transaction_ids():
    sim, clock = make_simulator()
    sim.start()
    run_for(sim, clock, 40)                                                  # 200 simulated
    for i in range(20):                                                      # and 20 manual
        assess(vary(amount=10.0 + i))
    ids = [r["transaction_id"] for r in database.fetch_transactions(limit=1000)]
    assert len(ids) == 220 and len(set(ids)) == 220


def test_19_empty_database_behaviour():
    stats = database.summary_stats()
    assert stats["total"] == stats["safe"] == stats["high_risk"] == stats["limit_exceeded"] == 0
    assert stats["fraud_risk_pct"] == 0.0 and not math.isnan(stats["fraud_risk_pct"])
    assert database.fetch_transactions() == [] and database.search_transactions("x") == []
    assert database.filter_transactions(prediction="HIGH RISK") == [] and database.count_transactions() == 0
    assert database.alert_summary()["total"] == 0
    assert database.export_csv_text().strip().split(",") == database.TRANSACTION_COLUMNS
    for page in ("pages/overview.py", "pages/fraud_alerts.py", "pages/transaction_history.py",
                 "pages/live_simulation.py"):
        no_exception(open_page(page))                                        # the pages show empty states, no crash
