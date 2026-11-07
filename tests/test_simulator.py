"""Tests for src/simulator.py with a fake clock (deterministic)."""
import sqlite3
from contextlib import closing

import pytest

from src import config, database, predict
from src.simulator import IDLE, PAUSED, RUNNING, STOPPED, TransactionSimulator


class FakeClock:
    def __init__(self):
        self.t = 100.0

    def __call__(self):
        return self.t

    def advance(self, seconds):
        self.t += seconds


@pytest.fixture
def clock():
    return FakeClock()


def make(clock, **kw):
    kw.setdefault("seed", 1)
    return TransactionSimulator(clock=clock, **kw)


def run_seconds(sim, clock, seconds, step=1.0):
    """Advance the fake clock in `step` seconds and tick; return total transactions created."""
    total, elapsed = 0, 0.0
    while elapsed < seconds - 1e-9:
        clock.advance(step)
        elapsed += step
        total += len(sim.tick())
    return total


# --- state machine -------------------------------------------------------------------
def test_initial_state_and_session(clock):
    sim = make(clock)
    assert sim.state == IDLE and sim.session_id.startswith("SIM-")
    assert sim.counters == {"generated": 0, "safe": 0, "high_risk": 0, "limit_exceeded": 0}


def test_allowed_transitions(clock):
    sim = make(clock)
    assert sim.start() and sim.state == RUNNING
    assert sim.pause() and sim.state == PAUSED
    assert sim.resume() and sim.state == RUNNING
    assert sim.stop() and sim.state == STOPPED
    assert sim.start() and sim.state == RUNNING            # start is allowed from stopped
    assert sim.pause() and sim.stop() and sim.state == STOPPED   # stop from paused
    assert sim.reset(confirm=True) and sim.state == IDLE


@pytest.mark.parametrize("state,invalid", [
    (IDLE, ["pause", "resume", "stop"]),
    (RUNNING, ["start", "resume"]),
    (PAUSED, ["start", "pause"]),
    (STOPPED, ["pause", "resume", "stop"]),
])
def test_invalid_transitions_return_false_and_keep_state(clock, state, invalid):
    sim = make(clock)
    if state in (RUNNING, PAUSED, STOPPED):
        sim.start()
    if state == PAUSED:
        sim.pause()
    if state == STOPPED:
        sim.stop()
    assert sim.state == state
    for method in invalid:
        assert getattr(sim, method)() is False
        assert sim.state == state


def test_reset_from_every_state_goes_idle_with_new_session(clock):
    for prepare in (lambda s: None, lambda s: s.start(), lambda s: (s.start(), s.pause()),
                    lambda s: (s.start(), s.stop())):
        sim = make(clock)
        prepare(sim)
        old = sim.session_id
        assert sim.reset(confirm=True) is True
        assert sim.state == IDLE and sim.session_id != old
        assert sim.counters["generated"] == 0


def test_reset_without_confirm_does_nothing(clock):
    sim = make(clock, speed=5)
    sim.start()
    run_seconds(sim, clock, 2)
    before_counters, before_session = dict(sim.counters), sim.session_id
    for bad in (False, None, "yes", 1):
        assert sim.reset(bad) is False
    assert sim.reset() is False
    assert sim.state == RUNNING and sim.session_id == before_session and sim.counters == before_counters


def test_speed_validation(clock):
    for good in (1, 2, 5):
        assert make(clock, speed=good).speed == good
    for bad in (0, 3, 10, -1, 2.5, "fast", True, None):
        with pytest.raises(ValueError):
            make(clock, speed=bad)
    sim = make(clock)
    with pytest.raises(ValueError):
        sim.set_speed(4)
    with pytest.raises(ValueError):
        sim.set_suspicious_share(1.2)


# --- accumulator -----------------------------------------------------------------------
@pytest.mark.parametrize("speed,expected", [(1, 10), (2, 20), (5, 50)])
def test_speed_produces_expected_counts(clock, speed, expected):
    sim = make(clock, speed=speed)
    sim.start()
    assert run_seconds(sim, clock, 10) == expected
    assert sim.counters["generated"] == expected == database.count_transactions()


def test_fractional_time_is_accumulated_not_lost(clock):
    sim = make(clock, speed=2)
    sim.start()
    start = clock.t
    counts = [len(sim.tick(now=start + 0.25 * (i + 1))) for i in range(8)]      # 2 seconds in quarter steps
    assert sum(counts) == 4 and counts == [0, 1, 0, 1, 0, 1, 0, 1]


def test_nothing_generated_when_not_running(clock):
    sim = make(clock, speed=5)
    clock.advance(10)
    assert sim.tick() == []                                  # idle
    sim.start()
    run_seconds(sim, clock, 2)
    sim.stop()
    n = database.count_transactions()
    clock.advance(100)
    assert sim.tick() == [] and database.count_transactions() == n          # stopped


def test_pause_really_stops_growth_and_resume_continues_without_burst(clock):
    sim = make(clock, speed=5)
    sim.start()
    run_seconds(sim, clock, 3)
    n = database.count_transactions()
    assert n == 15
    sim.pause()
    for _ in range(5):
        clock.advance(60)                                    # five minutes pass while paused
        assert sim.tick() == []
    assert database.count_transactions() == n and sim.counters["generated"] == n
    sim.resume()
    clock.advance(1)
    assert len(sim.tick()) == 5                              # exactly one second's worth - no burst
    assert database.count_transactions() == n + 5
    assert run_seconds(sim, clock, 2) == 10                  # and continues normally


def test_cap_per_tick_after_long_gap(clock):
    sim = make(clock, speed=5, max_per_tick=20)
    sim.start()
    clock.advance(1000)
    assert len(sim.tick()) == 20                             # capped, not 5000
    clock.advance(1)
    assert len(sim.tick()) == 5                              # the excess was dropped, not queued


def test_stop_then_start_begins_new_session(clock):
    sim = make(clock, speed=5)
    sim.start()
    run_seconds(sim, clock, 2)
    first = sim.session_id
    sim.stop()
    sim.start()
    assert sim.session_id != first and sim.counters["generated"] == 0
    run_seconds(sim, clock, 1)
    assert database.count_transactions(session_id=first) == 10
    assert database.count_transactions(session_id=sim.session_id) == 5


def test_speed_change_while_running(clock):
    sim = make(clock, speed=1)
    sim.start()
    assert run_seconds(sim, clock, 2) == 2
    sim.set_speed(5)
    assert run_seconds(sim, clock, 2) == 10


# --- what gets generated, predicted and stored --------------------------------------------
def test_counters_match_database(clock):
    sim = make(clock, speed=5, suspicious_share=0.5)
    sim.start()
    run_seconds(sim, clock, 30)
    stats = database.summary_stats(session_id=sim.session_id)
    c = sim.counters
    assert c["generated"] == c["safe"] + c["high_risk"] == stats["total"] == 150
    assert c["safe"] == stats["safe"] and c["high_risk"] == stats["high_risk"]
    assert c["limit_exceeded"] == stats["limit_exceeded"]
    assert c["high_risk"] > 0 and c["safe"] > 0


def test_unique_transaction_ids(clock):
    sim = make(clock, speed=5)
    sim.start()
    created = []
    for _ in range(40):
        clock.advance(1)
        created += sim.tick()
    ids = [t["transaction_id"] for t in created]
    assert len(ids) == 200 and len(set(ids)) == 200
    assert len({r["transaction_id"] for r in database.fetch_transactions(limit=1000)}) == 200


def test_hidden_label_never_reaches_the_model(clock):
    seen = []

    def spy(features):
        seen.append(list(features.columns))
        return predict.predict_track_b_batch(features)       # the real model

    sim = make(clock, speed=5, predictor=spy)
    sim.start()
    run_seconds(sim, clock, 5)
    assert seen and all(cols == config.TRACK_B_FEATURES for cols in seen)       # exactly the features
    flat = {c for cols in seen for c in cols}
    assert config.HIDDEN_LABEL_COL not in flat and not set(config.INTERNAL_COLS) & flat
    assert config.DATA_SOURCE_COL not in flat


def test_label_stored_separately(clock, temp_database):
    sim = make(clock, speed=5)
    sim.start()
    run_seconds(sim, clock, 4)
    with closing(sqlite3.connect(temp_database)) as conn:
        tx_columns = [r[1] for r in conn.execute("PRAGMA table_info(transactions)")]
        n_labels = conn.execute("SELECT COUNT(*) FROM synthetic_labels").fetchone()[0]
        values = {r[0] for r in conn.execute("SELECT is_fraud_synthetic FROM synthetic_labels")}
    assert config.HIDDEN_LABEL_COL not in tx_columns
    assert n_labels == 20 and values <= {0, 1}
    assert database.summary_stats()["synthetic_evaluation"]["labelled_rows"] == 20


def test_stored_predictions_come_from_the_real_model(clock):
    sim = make(clock, speed=5, suspicious_share=0.5)
    sim.start()
    run_seconds(sim, clock, 6)
    rows = database.fetch_transactions(limit=100)
    again = predict.predict_track_b_batch([{k: r[k] for k in config.TRACK_B_FEATURES} for r in rows],
                                          explain="none")
    for r, p, label, score in zip(rows, again["probability"], again["prediction"], again["risk_score"]):
        assert r["probability"] == pytest.approx(p) and r["prediction"] == label and r["risk_score"] == score
        assert r["source"] == config.SOURCE_SIMULATION and r["session_id"] == sim.session_id
        expected_limit = config.LIMIT_EXCEEDED if r["amount"] > r["available_limit"] else config.LIMIT_WITHIN
        assert r["limit_status"] == expected_limit
        assert (r["prediction"] == config.LABEL_HIGH_RISK) == bool(r["explanations"])


def test_suspicious_share_changes_alert_rate(clock, tmp_path):
    def alerts(share):
        sim = TransactionSimulator(speed=5, clock=clock, seed=5, suspicious_share=share,
                                   db_path=tmp_path / f"share_{share}.db")
        sim.start()
        run_seconds(sim, clock, 40)
        return sim.counters["high_risk"]
    assert alerts(0.0) < alerts(0.8)


# --- credit-limit distribution (Phase 5 change: about 3-5 % LIMIT EXCEEDED) ----------------------
def _stub_predictor(features):
    """Fast stand-in for the model; the limit rate does not depend on predictions."""
    import pandas as pd
    n = len(features)
    return pd.DataFrame({"probability": [0.0] * n, "risk_score": [0] * n, "prediction": [config.LABEL_SAFE] * n,
                         "threshold": [0.5] * n, "explanations": [[] for _ in range(n)]})


def test_limit_exceeded_rate_is_three_to_five_percent_over_2000_rows(clock):
    sim = make(clock, speed=5, predictor=_stub_predictor, seed=3)
    sim.start()
    run_seconds(sim, clock, 400)
    assert sim.counters["generated"] == 2000
    rate = sim.counters["limit_exceeded"] / 2000
    print(f"\nLIMIT EXCEEDED rate over 2000 simulated rows: {rate:.4f} ({sim.counters['limit_exceeded']} rows)")
    low, high = config.SIM_LIMIT_EXCEEDED_RATE_RANGE
    assert low <= rate <= high
    assert database.summary_stats()["limit_exceeded"] == sim.counters["limit_exceeded"]
