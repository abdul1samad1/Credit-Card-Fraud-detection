"""AppTest tests for pages/live_simulation.py, plus direct tests of the live-refresh logic."""
import pytest

from apptest_helpers import FakeClock, click, drive, no_exception, open_page, texts, use_fake_clock
from src import config, database, ui
from src.simulator import TransactionSimulator

PAGE = "pages/live_simulation.py"


def started_app(speed=None):
    """App on the live page, simulation started, fake clock installed."""
    at = open_page(PAGE)
    if speed:
        at.radio(key="w_speed").set_value(speed).run()
    click(at, "sim_start")
    return at, use_fake_clock(at)


def sim_of(at):
    return at.session_state["simulator"]


def enabled(at):
    return {k: not at.button(key=k).disabled for k in ("sim_start", "sim_pause", "sim_resume", "sim_stop", "sim_reset")}


def test_renders_on_empty_database_with_idle_state():
    at = open_page(PAGE)
    no_exception(at)
    t = texts(at)
    assert "NOT REAL BANK TRANSACTIONS" in t and "Press START" in t and "Synthetic evaluation" in t
    assert sim_of(at).state == "idle" and database.count_transactions() == 0


def test_buttons_are_enabled_only_when_the_state_machine_allows():
    at = open_page(PAGE)
    assert enabled(at) == {"sim_start": True, "sim_pause": False, "sim_resume": False, "sim_stop": False, "sim_reset": True}
    click(at, "sim_start")
    assert sim_of(at).state == "running"
    assert enabled(at) == {"sim_start": False, "sim_pause": True, "sim_resume": False, "sim_stop": True, "sim_reset": True}
    click(at, "sim_pause")
    assert sim_of(at).state == "paused"
    assert enabled(at) == {"sim_start": False, "sim_pause": False, "sim_resume": True, "sim_stop": True, "sim_reset": True}
    click(at, "sim_resume")
    assert sim_of(at).state == "running"
    click(at, "sim_stop")
    assert sim_of(at).state == "stopped"
    assert enabled(at) == {"sim_start": True, "sim_pause": False, "sim_resume": False, "sim_stop": False, "sim_reset": True}


def test_running_simulation_creates_transactions_through_the_real_model():
    at, clock = started_app()
    drive(at, clock, 5)                                           # 5 s at 1 transaction/second
    sim = sim_of(at)
    assert sim.counters["generated"] == 5 == database.count_transactions(session_id=sim.session_id)
    rows = database.fetch_transactions()
    assert all(r["source"] == "simulation" and r["session_id"] == sim.session_id for r in rows)
    t = texts(at)
    assert "fd-table" in t and rows[0]["transaction_id"] in t                         # live feed shows them
    assert "Precision" in t and "Recall" in t and "Agreement" in t                    # synthetic read-out
    assert len(at.get("plotly_chart")) == 1                                           # risk-over-time chart


def test_pause_stops_growth_resume_continues_stop_stops_again():
    at, clock = started_app()
    drive(at, clock, 3)
    assert sim_of(at).counters["generated"] == 3
    click(at, "sim_pause")
    for _ in range(3):
        drive(at, clock, 30)                                      # a long time passes while paused
    assert sim_of(at).counters["generated"] == 3 and database.count_transactions() == 3
    click(at, "sim_resume")
    drive(at, clock, 1)
    assert sim_of(at).counters["generated"] == 4                  # exactly one second's worth: no burst
    drive(at, clock, 2)
    assert sim_of(at).counters["generated"] == 6
    click(at, "sim_stop")
    drive(at, clock, 60)
    assert sim_of(at).counters["generated"] == 6 and database.count_transactions() == 6
    assert sim_of(at).state == "stopped"


def test_start_after_stop_begins_a_new_session():
    at, clock = started_app()
    drive(at, clock, 2)
    first = sim_of(at).session_id
    click(at, "sim_stop")
    click(at, "sim_start")
    assert sim_of(at).session_id != first and sim_of(at).counters["generated"] == 0
    assert database.count_transactions(session_id=first) == 2           # old rows stay in the database


@pytest.mark.parametrize("speed", [1, 2, 5])
def test_speed_selector_sets_the_rate(speed):
    at, clock = started_app(speed)
    assert sim_of(at).speed == speed
    drive(at, clock, 4)
    assert sim_of(at).counters["generated"] == 4 * speed


def test_changing_speed_while_running_takes_effect_immediately():
    at, clock = started_app(1)
    drive(at, clock, 2)
    assert sim_of(at).counters["generated"] == 2
    at.radio(key="w_speed").set_value(5).run()
    assert sim_of(at).speed == 5 and sim_of(at).state == "running"
    drive(at, clock, 2)
    assert sim_of(at).counters["generated"] == 2 + 10


def test_reset_needs_confirmation_cancel_keeps_everything():
    at, clock = started_app(5)
    drive(at, clock, 2)
    sim = sim_of(at)
    before = (sim.session_id, dict(sim.counters), database.count_transactions())
    click(at, "sim_reset")                                        # step 1 only asks
    assert any("Reset the simulator" in w.value for w in at.warning)
    assert (sim.session_id, dict(sim.counters), database.count_transactions()) == before and sim.state == "running"
    click(at, "sim_reset_no")                                     # cancel
    assert (sim.session_id, dict(sim.counters), database.count_transactions()) == before
    assert not at.warning and not at.session_state["confirm_reset_sim"]


def test_reset_with_confirmation_clears_counters_and_session_but_keeps_stored_rows():
    at, clock = started_app(5)
    drive(at, clock, 2)
    old_session, stored = sim_of(at).session_id, database.count_transactions()
    assert stored == 10
    click(at, "sim_reset")
    click(at, "sim_reset_yes")
    sim = sim_of(at)
    assert sim.state == "idle" and sim.counters["generated"] == 0 and sim.session_id != old_session
    assert database.count_transactions() == stored                # history keeps the rows
    assert "Press START" in texts(at)                             # live feed of the NEW session is empty


def test_stored_predictions_agree_with_the_real_model_and_labels_are_separate():
    at, clock = started_app(5)
    drive(at, clock, 3)
    stats = database.summary_stats(session_id=sim_of(at).session_id)
    assert stats["total"] == 15 and stats["synthetic_evaluation"]["labelled_rows"] == 15
    assert config.HIDDEN_LABEL_COL not in database.fetch_transactions()[0]


def test_missing_model_disables_start(monkeypatch, tmp_path):
    monkeypatch.setenv("FRAUD_MODELS_DIR", str(tmp_path))
    at = open_page(PAGE)
    no_exception(at)
    assert at.button(key="sim_start").disabled
    assert any("python -m src.train_model --track all" in e.value for e in at.error)


# --- the live refresh logic itself (AppTest cannot prove the browser timer) ---------------------------
def stub_predictor(features):
    import pandas as pd
    n = len(features)
    return pd.DataFrame({"probability": [0.0] * n, "risk_score": [0] * n, "prediction": [config.LABEL_SAFE] * n,
                         "threshold": [0.5] * n, "explanations": [[] for _ in range(n)]})


def test_advance_simulation_ticks_only_while_running():
    clock = FakeClock()
    sim = TransactionSimulator(speed=5, clock=clock, seed=1, predictor=stub_predictor)

    def refresh(seconds):                                          # what each fragment refresh does
        clock.advance(seconds)
        return len(ui.advance_simulation(sim))

    assert refresh(5) == 0                                         # idle: nothing
    sim.start()
    assert refresh(1) == 5 and refresh(2) == 10                    # running: rate x time
    sim.pause()
    assert refresh(100) == 0                                       # paused: nothing, even after a long time
    sim.resume()
    assert refresh(1) == 5                                         # clock restarted: no burst
    sim.stop()
    assert refresh(100) == 0                                       # stopped: nothing
    assert sim.counters["generated"] == 20 == database.count_transactions()


def test_fragment_timer_is_only_set_while_running():
    """live_section(active=...) decides whether st.fragment gets a run_every timer."""
    from unittest import mock
    with mock.patch.object(ui.st, "fragment") as fragment:
        ui.live_section(lambda: None, run_every="1s", active=True)
        assert fragment.call_args.kwargs["run_every"] == "1s"
        ui.live_section(lambda: None, run_every="1s", active=False)
        assert fragment.call_args.kwargs["run_every"] is None


def test_app_simulator_is_repeatable_with_a_fixed_seed():
    """FRAUD_SIM_SEED (set by conftest) makes two separate app sessions generate identical transactions."""
    def features_of_a_run():
        at, clock = started_app(5)
        drive(at, clock, 3)
        rows = database.fetch_transactions(limit=100)
        database.reset_database(confirm=True)
        return [(r["amount"], r["otp_status"], r["device_status"], r["txn_frequency"]) for r in reversed(rows)]
    assert features_of_a_run() == features_of_a_run()
