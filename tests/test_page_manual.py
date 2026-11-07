"""AppTest tests for pages/manual_testing.py."""
import pytest

from apptest_helpers import no_exception, open_page, texts
from src import config, database

PAGE = "pages/manual_testing.py"
SUBMIT = "FormSubmitter:manual_form-Assess transaction"
FIELD_KEYS = {"amount": "mt_amount", "available_limit": "mt_limit", "otp_status": "mt_otp",
              "device_status": "mt_device", "time_context": "mt_time", "location_context": "mt_location",
              "txn_frequency": "mt_freq"}


def widget_values(at):
    return {
        "amount": at.number_input(key="mt_amount").value, "available_limit": at.number_input(key="mt_limit").value,
        "otp_status": at.selectbox(key="mt_otp").value, "device_status": at.selectbox(key="mt_device").value,
        "time_context": at.selectbox(key="mt_time").value, "location_context": at.selectbox(key="mt_location").value,
        "txn_frequency": at.number_input(key="mt_freq").value}


def submit(at):
    at.button(key=SUBMIT).click().run()
    no_exception(at)


def test_page_renders_on_empty_database():
    at = open_page(PAGE)
    no_exception(at)
    assert at.title[0].value == "Manual Transaction Testing"
    assert len(at.button) == 8                                   # 7 presets + the submit button
    assert database.count_transactions() == 0


@pytest.mark.parametrize("name", list(config.MANUAL_PRESETS))
def test_each_preset_fills_the_form(name):
    at = open_page(PAGE)
    at.button(key=f"preset_{name}").click().run()
    no_exception(at)
    expected = config.MANUAL_PRESETS[name]
    got = widget_values(at)
    for field, value in expected.items():
        assert got[field] == value, (name, field)


def test_at_least_the_required_presets_exist():
    needed = {"Normal purchase", "Limit exceeded", "OTP verified but suspicious", "OTP not verified",
              "Unusual device", "Unusual time", "High frequency"}
    assert needed <= set(config.MANUAL_PRESETS)


def test_valid_submit_gives_prediction_and_saves_one_row():
    at = open_page(PAGE)
    submit(at)                                                    # default form = "Normal purchase"
    rows = database.fetch_transactions()
    assert len(rows) == 1
    row = rows[0]
    assert row["source"] == "manual" and row["session_id"] is None
    assert row["prediction"] == config.LABEL_SAFE and row["limit_status"] == config.LIMIT_WITHIN
    assert row["amount"] == 45.0 and 0 <= row["risk_score"] <= 100
    assert len(at.get("plotly_chart")) == 1                       # the risk gauge
    assert "SAFE" in texts(at) and "Credit-limit check" in texts(at) and "Security indicators" in texts(at)
    assert row["transaction_id"] in texts(at)


def test_suspicious_preset_is_high_risk_with_reasons_and_otp_note():
    at = open_page(PAGE)
    at.button(key="preset_OTP verified but suspicious").click().run()
    submit(at)
    row = database.fetch_transactions()[0]
    assert row["prediction"] == config.LABEL_HIGH_RISK and row["otp_status"] == "verified"
    assert row["explanations"]                                    # model-based reasons were stored
    assert any("does not guarantee safety" in i.value for i in at.info)       # OTP note shown
    assert "HIGH RISK" in texts(at)


def test_limit_exceeded_is_separate_from_the_ai_result():
    at = open_page(PAGE)
    at.button(key="preset_Limit exceeded").click().run()
    submit(at)
    row = database.fetch_transactions()[0]
    assert row["limit_status"] == config.LIMIT_EXCEEDED
    assert row["prediction"] == config.LABEL_SAFE                 # exceeding the limit is not fraud by itself
    assert "LIMIT EXCEEDED" in texts(at)


@pytest.mark.parametrize("field,value,fragment", [
    ("mt_amount", -5.0, "greater than zero"),
    ("mt_amount", 0.0, "greater than zero"),
    ("mt_limit", 0.0, "limit must be greater than zero"),
    ("mt_limit", -10.0, "limit must be greater than zero"),
    ("mt_freq", -1, "cannot be negative"),
    ("mt_timestamp", "not a date", "Timestamp is not valid"),
])
def test_invalid_input_shows_error_and_saves_nothing(field, value, fragment):
    at = open_page(PAGE)
    widget = at.text_input(key=field) if field == "mt_timestamp" else at.number_input(key=field)
    widget.set_value(value)                                       # form widgets are sent together with the submit click
    submit(at)
    assert any(fragment in e.value for e in at.error), [e.value for e in at.error]
    assert database.count_transactions() == 0
    assert len(at.get("plotly_chart")) == 0                       # no prediction was shown


def test_warnings_are_shown_but_do_not_block():
    at = open_page(PAGE)
    at.number_input(key="mt_amount").set_value(60000.0)
    at.number_input(key="mt_limit").set_value(100000.0)
    submit(at)
    assert any("Unusually large amount" in w.value for w in at.warning)
    assert database.count_transactions() == 1                     # saved anyway


def test_valid_demo_timestamp_is_stored():
    at = open_page(PAGE)
    at.text_input(key="mt_timestamp").set_value("2025-01-31 14:30:00")
    submit(at)
    assert database.fetch_transactions()[0]["timestamp"] == "2025-01-31T14:30:00"


def test_threshold_override_changes_a_borderline_prediction():
    """The 'OTP not verified' preset scores 33: HIGH RISK at the default threshold (27)."""
    at = open_page(PAGE)
    at.button(key="preset_OTP not verified").click().run()
    submit(at)
    default_row = database.fetch_transactions()[0]
    assert default_row["prediction"] == config.LABEL_HIGH_RISK and default_row["risk_score"] == 33
    assert default_row["threshold"] == pytest.approx(0.2745580671542859, abs=1e-9)

    at.session_state["threshold_override"] = 0.60                 # what the Settings slider does
    submit(at)
    strict_row = database.fetch_transactions()[0]
    assert strict_row["prediction"] == config.LABEL_SAFE          # same transaction, same probability ...
    assert strict_row["probability"] == pytest.approx(default_row["probability"])
    assert strict_row["threshold"] == 0.60                         # ... different decision
    assert "override from Settings" in texts(at)


def test_missing_model_shows_message_instead_of_form(monkeypatch, tmp_path):
    monkeypatch.setenv("FRAUD_MODELS_DIR", str(tmp_path))
    at = open_page(PAGE)
    no_exception(at)
    assert "not available" in texts(at) and len(at.button) == 0
    assert any("python -m src.train_model --track all" in e.value for e in at.error)


def test_presets_show_honest_descriptions():
    at = open_page(PAGE)
    shown = " ".join(c.value for c in at.caption)
    for name, description in config.MANUAL_PRESET_DESCRIPTIONS.items():
        assert description in shown, name
