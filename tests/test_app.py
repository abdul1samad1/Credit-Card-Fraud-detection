"""AppTest tests: the Streamlit app runs, every page opens, empty data and missing models do not crash."""
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

from src import config, database

APP = str(config.PROJECT_ROOT / "app.py")
PAGES = {
    "pages/overview.py": "Overview",
    "pages/live_simulation.py": "Live Simulation",
    "pages/fraud_alerts.py": "Fraud Alerts",
    "pages/manual_testing.py": "Manual Transaction Testing",
    "pages/transaction_history.py": "Transaction History",
    "pages/model_performance.py": "Model Performance",
    "pages/settings.py": "Settings",
}
TRAIN_HINT = "python -m src.train_model --track all"


def new_app():
    return AppTest.from_file(APP, default_timeout=90)


def texts(at):
    """All visible markdown/caption/error text of the main area (for simple assertions)."""
    return " ".join([m.value for m in at.markdown] + [e.value for e in at.error] + [c.value for c in at.caption])


def record(**changes):
    row = {"amount": 100.0, "available_limit": 2000.0, "otp_status": "verified", "device_status": "known",
           "time_context": "day", "location_context": "usual", "txn_frequency": 1,
           "limit_status": config.LIMIT_WITHIN, "prediction": config.LABEL_SAFE, "risk_score": 3,
           "probability": 0.03, "threshold": 0.27, "explanations": [], "source": "manual"}
    row.update(changes)
    return row


def test_app_starts_without_exception():
    at = new_app().run()
    assert not at.exception
    assert not at.error                                            # models exist, so no error banner
    side = " ".join(c.value for c in at.sidebar.caption)
    assert config.DISCLAIMER_SHORT in side                         # small sidebar line is visible
    assert "fd-banner" not in texts(at)                            # the large banner is gone
    assert at.title[0].value == "Overview"                         # Overview is the default page


def test_all_seven_pages_exist_as_files():
    assert len(PAGES) == 7 and all((config.PROJECT_ROOT / p).exists() for p in PAGES)


@pytest.mark.parametrize("page,title", list(PAGES.items()))
def test_navigation_switches_to_every_page(page, title):
    at = new_app().run()
    at.switch_page(page).run()
    assert not at.exception, [e.value for e in at.exception]
    assert at.title[0].value == title
    assert "fd-banner" not in texts(at)                            # no large banner on any page


def test_empty_database_does_not_crash_any_page():
    assert database.count_transactions() == 0
    at = new_app().run()
    for page in PAGES:
        at.switch_page(page).run()
        assert not at.exception, (page, [e.value for e in at.exception])
    at.switch_page("pages/fraud_alerts.py").run()
    assert "No fraud alerts yet." in texts(at)
    at.switch_page("pages/transaction_history.py").run()
    assert "No transactions stored yet" in texts(at)
    at.switch_page("pages/overview.py").run()
    assert "No transactions yet" in texts(at)


def test_pages_show_stored_transactions():
    database.insert_transaction(record(prediction=config.LABEL_HIGH_RISK, risk_score=95,
                                       explanations=[{"text": "The device is unusual"}]))
    at = new_app().run()
    at.switch_page("pages/transaction_history.py").run()
    assert not at.exception and len(at.dataframe) == 2        # table + details of the selected row
    at.switch_page("pages/fraud_alerts.py").run()
    assert not at.exception and len(at.dataframe) == 1
    at.switch_page("pages/overview.py").run()
    assert not at.exception and "fd-tone-danger" in texts(at)


def test_missing_models_show_helpful_message_and_do_not_crash(monkeypatch, tmp_path):
    monkeypatch.setenv("FRAUD_MODELS_DIR", str(tmp_path))           # an empty models folder
    at = new_app().run()
    assert not at.exception
    assert any(TRAIN_HINT in e.value for e in at.error), [e.value for e in at.error]
    for page in PAGES:                                              # every page still opens
        at.switch_page(page).run()
        assert not at.exception, (page, [e.value for e in at.exception])
        assert any(TRAIN_HINT in e.value for e in at.error)
    at.switch_page("pages/manual_testing.py").run()
    assert "not available" in texts(at)
    at.switch_page("pages/settings.py").run()
    assert (at.dataframe[0].value["Model"] == "not trained").all()


def test_database_override_still_works(temp_database):
    new_app().run()
    assert temp_database.exists()                                   # init_session_state created the temp DB


def test_session_state_created_once():
    at = new_app().run()
    state = at.session_state
    assert state["initialised"] is True
    sim = state["simulator"]
    assert sim.state == "idle" and state["sim_speed"] == 1
    assert state["sim_suspicious_share"] == config.DEFAULT_SIM_SUSPICIOUS_SHARE
    assert state["threshold_override"] is None
    assert state["confirm_reset_sim"] is False and state["confirm_delete_data"] is False
    at.switch_page("pages/live_simulation.py").run()
    assert at.session_state["simulator"] is sim                     # same object after navigation


def test_live_simulation_page_shows_simulator_state():
    at = new_app().run()
    at.switch_page("pages/live_simulation.py").run()
    assert "IDLE" in texts(at) and at.session_state["simulator"].session_id in texts(at)


def test_sidebar_status_block():
    at = new_app().run()
    side = " ".join(m.value for m in at.sidebar.markdown)
    assert "READY" in side and config.DATA_SOURCE_REAL in side and "IDLE" in side


# --- live_section pattern ------------------------------------------------------------------------------
def _fragment_script():
    import streamlit as st
    from src import ui
    ui.live_section(lambda: st.write("live content"), run_every="1s", active=True)
    ui.live_section(lambda: st.write("static content"), active=False)


def test_live_section_renders_active_and_inactive():
    at = AppTest.from_function(_fragment_script, default_timeout=30).run()
    assert not at.exception
    assert {m.value for m in at.markdown} >= {"live content", "static content"}


# --- no deprecated parameter anywhere in our code ----------------------------------------------------------
def test_no_use_container_width_in_project_code():
    files = [config.PROJECT_ROOT / "app.py", *config.PROJECT_ROOT.glob("pages/*.py"),
             *config.PROJECT_ROOT.glob("src/*.py")]
    offenders = [f.name for f in files if "use_container_width" in Path(f).read_text(encoding="utf-8")]
    assert offenders == []


def test_backend_modules_do_not_import_streamlit():
    backend = ["config", "data_loader", "preprocessing", "synthetic_data", "train_model", "predict",
               "validation", "simulator", "database"]
    for name in backend:
        source = (config.PROJECT_ROOT / "src" / f"{name}.py").read_text(encoding="utf-8")
        assert "import streamlit" not in source and "from streamlit" not in source, name
