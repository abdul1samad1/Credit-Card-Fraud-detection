"""AppTest tests for pages/transaction_history.py and pages/fraud_alerts.py."""
import csv
import io
from datetime import date

import pytest

from apptest_helpers import fill_database, matching_count, no_exception, open_page, texts
from src import config, database

HISTORY = "pages/transaction_history.py"
ALERTS = "pages/fraud_alerts.py"


# ---------------------------------------------------------------- history ------------------------------
def test_history_empty_database_shows_empty_state():
    at = open_page(HISTORY)
    no_exception(at)
    assert "No transactions stored yet" in texts(at) and len(at.dataframe) == 0


def test_history_shows_all_rows_with_pagination():
    fill_database(30)
    at = open_page(HISTORY)
    no_exception(at)
    assert matching_count(at) == 30
    assert len(at.dataframe[0].value) == 25                        # default page size
    at.selectbox(key="th_size").select(10).run()
    assert len(at.dataframe[0].value) == 10 and "page 1 of 3" in texts(at)
    first_page_ids = list(at.dataframe[0].value["transaction_id"])
    at.number_input(key="th_page").set_value(2).run()
    second_page_ids = list(at.dataframe[0].value["transaction_id"])
    assert len(second_page_ids) == 10 and not set(first_page_ids) & set(second_page_ids)
    at.number_input(key="th_page").set_value(3).run()
    assert len(at.dataframe[0].value) == 10
    assert second_page_ids[0] == "TXN-0019" and first_page_ids[0] == "TXN-0029"       # newest first


@pytest.mark.parametrize("widget,value,expected_filters", [
    ("th_prediction", "HIGH RISK", {"prediction": "HIGH RISK"}),
    ("th_prediction", "SAFE", {"prediction": "SAFE"}),
    ("th_source", "manual", {"source": "manual"}),
    ("th_source", "simulation", {"source": "simulation"}),
    ("th_limit", "LIMIT EXCEEDED", {"limit_status": "LIMIT EXCEEDED"}),
    ("th_otp", "not_verified", {"otp_status": "not_verified"}),
    ("th_device", "unusual", {"device_status": "unusual"}),
])
def test_select_filters_reduce_the_rows_correctly(widget, value, expected_filters):
    fill_database(30)
    at = open_page(HISTORY)
    at.selectbox(key=widget).select(value).run()
    no_exception(at)
    expected = database.count_transactions(**expected_filters)
    assert 0 < expected < 30
    assert matching_count(at) == expected == len(at.dataframe[0].value)


def test_session_id_filter():
    fill_database(30)
    at = open_page(HISTORY)
    at.text_input(key="th_session").set_value("S1").run()
    assert matching_count(at) == 10 == len(at.dataframe[0].value)
    assert set(at.dataframe[0].value["session_id"]) == {"S1"}


def test_search_by_id_and_by_text():
    fill_database(30)
    at = open_page(HISTORY)
    at.text_input(key="th_search").set_value("TXN-0007").run()
    assert matching_count(at) == 1 and at.dataframe[0].value.iloc[0]["transaction_id"] == "TXN-0007"
    at.text_input(key="th_search").set_value("Reason 12").run()              # text inside the stored reasons
    assert matching_count(at) == 1 and at.dataframe[0].value.iloc[0]["transaction_id"] == "TXN-0012"
    at.text_input(key="th_search").set_value("no such text").run()
    assert matching_count(at) == 0 and "No transactions match" in texts(at)


def test_date_range_filter():
    fill_database(30)
    at = open_page(HISTORY)
    at.date_input(key="th_from").set_value(date(2025, 3, 11)).run()
    at.date_input(key="th_to").set_value(date(2025, 3, 11)).run()
    assert matching_count(at) == 10                                          # rows 10-19 are dated 2025-03-11
    assert set(at.dataframe[0].value["timestamp"].str[:10]) == {"2025-03-11"}


def test_combined_filters():
    fill_database(30)
    at = open_page(HISTORY)
    at.selectbox(key="th_prediction").select("HIGH RISK").run()
    at.selectbox(key="th_source").select("simulation").run()
    expected = database.count_transactions(prediction="HIGH RISK", source="simulation")
    assert matching_count(at) == expected == 6


def test_csv_export_matches_filtered_rows_and_has_no_label_column():
    fill_database(30)
    at = open_page(HISTORY)
    assert len(at.get("download_button")) == 1
    at.selectbox(key="th_prediction").select("HIGH RISK").run()
    at.selectbox(key="th_source").select("simulation").run()
    # The page passes exactly these filters to database.export_csv_text() for the download.
    text = database.export_csv_text(prediction="HIGH RISK", source="simulation")
    rows = list(csv.DictReader(io.StringIO(text)))
    assert len(rows) == matching_count(at) == 6
    assert all(r["prediction"] == "HIGH RISK" and r["source"] == "simulation" for r in rows)
    assert list(rows[0]) == database.TRANSACTION_COLUMNS
    assert config.HIDDEN_LABEL_COL not in text and "is_fraud" not in text


def test_no_download_button_when_nothing_matches():
    fill_database(30)
    at = open_page(HISTORY)
    at.text_input(key="th_search").set_value("no such text").run()
    assert len(at.get("download_button")) == 0


def test_transaction_details_show_all_fields_and_reasons():
    fill_database(30)
    at = open_page(HISTORY)
    at.selectbox(key="th_prediction").select("HIGH RISK").run()
    at.selectbox(key="th_detail").select("TXN-0012").run()
    no_exception(at)
    fields = at.dataframe[1].value
    shown = dict(zip(fields["field"], fields["value"]))
    assert shown["transaction_id"] == "TXN-0012" and shown["amount"] == "62.0" and shown["source"] == "simulation"
    assert {"timestamp", "available_limit", "otp_status", "limit_status", "risk_score", "probability",
            "session_id"} <= set(shown)
    assert config.HIDDEN_LABEL_COL not in shown
    assert "Reason 12" in texts(at)


# ---------------------------------------------------------------- alerts ------------------------------
def test_alerts_empty_database():
    at = open_page(ALERTS)
    no_exception(at)
    assert "No fraud alerts yet" in texts(at)


def test_alerts_kpis_charts_and_feed():
    fill_database(30)
    at = open_page(ALERTS)
    no_exception(at)
    summary = database.alert_summary()
    assert summary["total"] == 10                                  # every 3rd of 30
    t = texts(at)
    assert ">10<" in t.replace(" ", "") or "10</div>" in t
    assert len(at.get("plotly_chart")) == 2                         # alerts by device, alerts by OTP
    assert "Reason 27" in t                                          # explanations appear in the feed
    assert len(at.dataframe) == 1 and len(at.dataframe[0].value) == 10


def test_alert_source_filter_reduces_table():
    fill_database(30)
    at = open_page(ALERTS)
    at.selectbox(key="fa_source").select("manual").run()
    assert len(at.dataframe[0].value) == database.count_transactions(prediction="HIGH RISK", source="manual") == 4
    at.selectbox(key="fa_source").select("simulation").run()
    assert len(at.dataframe[0].value) == 6
    assert set(at.dataframe[0].value["source"]) == {"simulation"}


def test_alerts_only_contain_high_risk():
    fill_database(30)
    at = open_page(ALERTS)
    assert set(at.dataframe[0].value["prediction"]) == {"HIGH RISK"}
