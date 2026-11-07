"""Tests for src/database.py. conftest.py gives every test its own temporary FRAUD_DB_PATH."""
import csv
import sqlite3
from contextlib import closing

import pytest

from src import config, database


def record(**changes):
    row = {"amount": 100.0, "available_limit": 2000.0, "otp_status": "verified", "device_status": "known",
           "time_context": "day", "location_context": "usual", "txn_frequency": 1,
           "limit_status": config.LIMIT_WITHIN, "prediction": config.LABEL_SAFE, "risk_score": 3,
           "probability": 0.03, "threshold": 0.27, "explanations": [], "source": "manual", "session_id": None}
    row.update(changes)
    return row


def test_db_path_comes_from_environment(temp_database):
    assert database.get_db_path() == temp_database
    assert database.init_db() == temp_database and temp_database.exists()


def test_default_path_is_data_transactions_db(monkeypatch):
    monkeypatch.delenv("FRAUD_DB_PATH", raising=False)
    assert database.get_db_path() == config.DATA_DIR / "transactions.db"


def test_empty_database_never_crashes():
    assert database.fetch_transactions() == []
    assert database.filter_transactions(prediction="SAFE") == []
    assert database.search_transactions("abc") == []
    assert database.count_transactions() == 0
    stats = database.summary_stats()
    assert stats["total"] == stats["safe"] == stats["high_risk"] == stats["limit_exceeded"] == 0
    assert stats["fraud_risk_pct"] == 0.0
    assert stats["synthetic_evaluation"]["labelled_rows"] == 0
    assert stats["synthetic_evaluation"]["agreement_pct"] == 0.0
    assert database.delete_transaction("nope") is False


def test_insert_and_fetch_roundtrip():
    tid = database.insert_transaction(record(explanations=[{"text": "device"}]))
    assert tid.startswith("TXN-")
    rows = database.fetch_transactions()
    assert len(rows) == 1 and rows[0]["transaction_id"] == tid
    assert rows[0]["explanations"] == [{"text": "device"}]          # stored as JSON text, read back as list
    assert rows[0]["amount"] == 100.0 and rows[0]["timestamp"]


def test_all_required_fields_are_stored():
    required = {"transaction_id", "timestamp", "amount", "available_limit", "otp_status", "device_status",
                "time_context", "location_context", "txn_frequency", "limit_status", "prediction",
                "risk_score", "probability", "explanations", "source", "session_id"}
    database.insert_transaction(record())
    assert required <= set(database.fetch_transactions()[0])


def test_fetch_is_newest_first_with_paging():
    ids = [database.insert_transaction(record(amount=float(i + 1))) for i in range(5)]
    assert [r["transaction_id"] for r in database.fetch_transactions()] == ids[::-1]
    page = database.fetch_transactions(limit=2, offset=1)
    assert [r["transaction_id"] for r in page] == [ids[3], ids[2]]


def test_duplicate_id_rejected():
    database.insert_transaction(record(transaction_id="TXN-1"))
    with pytest.raises(sqlite3.IntegrityError):
        database.insert_transaction(record(transaction_id="TXN-1"))
    assert database.count_transactions() == 1


def test_filters():
    database.insert_transactions([
        record(prediction="HIGH RISK", source="simulation", session_id="S1", otp_status="not_verified",
               device_status="new", limit_status=config.LIMIT_EXCEEDED, timestamp="2025-03-10T10:00:00"),
        record(prediction="SAFE", source="manual", timestamp="2025-03-11T10:00:00"),
        record(prediction="SAFE", source="simulation", session_id="S2", timestamp="2025-03-12T10:00:00"),
    ])
    assert len(database.filter_transactions(prediction="HIGH RISK")) == 1
    assert len(database.filter_transactions(source="simulation")) == 2
    assert len(database.filter_transactions(limit_status=config.LIMIT_EXCEEDED)) == 1
    assert len(database.filter_transactions(otp_status="not_verified")) == 1
    assert len(database.filter_transactions(device_status="new")) == 1
    assert len(database.filter_transactions(session_id="S2")) == 1
    assert len(database.filter_transactions(date_from="2025-03-11")) == 2
    assert len(database.filter_transactions(date_to="2025-03-11")) == 2          # whole day included
    assert len(database.filter_transactions(date_from="2025-03-11", date_to="2025-03-11")) == 1
    assert len(database.filter_transactions(source="simulation", prediction="SAFE")) == 1
    assert database.count_transactions(source="simulation") == 2
    with pytest.raises(ValueError):
        database.filter_transactions(color="red")


def test_search_by_id_and_text():
    a = database.insert_transaction(record(transaction_id="TXN-ABC123", device_status="unusual"))
    database.insert_transaction(record(transaction_id="TXN-ZZZ999"))
    assert [r["transaction_id"] for r in database.search_transactions("abc123")] == [a]
    assert len(database.search_transactions("unusual")) == 1
    assert database.search_transactions("no-such-text") == []
    assert len(database.search_transactions("TXN-", prediction="SAFE")) == 2


def test_search_treats_sql_characters_as_text():
    database.insert_transaction(record())
    assert database.search_transactions("'; DROP TABLE transactions; --") == []
    assert database.search_transactions("%") == []                       # '%' is not a wildcard
    assert database.count_transactions() == 1


def test_summary_stats():
    database.insert_transactions([
        record(prediction="HIGH RISK", limit_status=config.LIMIT_EXCEEDED, source="simulation", session_id="S1"),
        record(prediction="HIGH RISK", source="simulation", session_id="S1"),
        record(prediction="SAFE", source="simulation", session_id="S1"),
        record(prediction="SAFE", source="manual"),
    ], labels=[1, 0, 0, None])
    s = database.summary_stats()
    assert (s["total"], s["safe"], s["high_risk"], s["limit_exceeded"]) == (4, 2, 2, 1)
    assert s["fraud_risk_pct"] == 50.0 and s["manual"] == 1 and s["simulation"] == 3
    e = s["synthetic_evaluation"]
    assert e["labelled_rows"] == 3
    assert (e["true_positive"], e["false_positive"], e["true_negative"], e["false_negative"]) == (1, 1, 1, 0)
    assert e["agreement_pct"] == pytest.approx(66.67)
    assert database.summary_stats(source="manual")["total"] == 1
    assert database.summary_stats(session_id="S1")["synthetic_evaluation"]["labelled_rows"] == 3
    assert database.summary_stats(session_id="OTHER")["total"] == 0


def test_synthetic_label_is_only_in_its_own_table(temp_database):
    tid = database.insert_transaction(record(source="simulation"), synthetic_label=1)
    with closing(sqlite3.connect(temp_database)) as conn:
        tx_columns = [r[1] for r in conn.execute("PRAGMA table_info(transactions)")]
        label_columns = [r[1] for r in conn.execute("PRAGMA table_info(synthetic_labels)")]
        stored = conn.execute("SELECT transaction_id, is_fraud_synthetic FROM synthetic_labels").fetchall()
    assert config.HIDDEN_LABEL_COL not in tx_columns
    assert label_columns == ["transaction_id", config.HIDDEN_LABEL_COL]
    assert stored == [(tid, 1)]
    assert config.HIDDEN_LABEL_COL not in database.fetch_transactions()[0]     # not returned with transactions


def test_manual_transaction_has_no_label():
    database.insert_transaction(record())
    assert database.summary_stats()["synthetic_evaluation"]["labelled_rows"] == 0


def test_invalid_label_rejected():
    with pytest.raises(sqlite3.IntegrityError):
        database.insert_transaction(record(), synthetic_label=5)
    assert database.count_transactions() == 0                              # rolled back


def test_labels_length_must_match():
    with pytest.raises(ValueError):
        database.insert_transactions([record(), record()], labels=[1])


def test_export_csv(tmp_path):
    database.insert_transactions([record(source="simulation", prediction="HIGH RISK"), record()], labels=[1, None])
    path = tmp_path / "out" / "export.csv"
    assert database.export_csv(path) == 2
    with open(path, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 2 and list(rows[0]) == database.TRANSACTION_COLUMNS
    assert config.HIDDEN_LABEL_COL not in rows[0]                           # labels are not exported
    assert database.export_csv(tmp_path / "high.csv", prediction="HIGH RISK") == 1


def test_export_empty_database(tmp_path):
    assert database.export_csv(tmp_path / "empty.csv") == 0
    assert (tmp_path / "empty.csv").read_text(encoding="utf-8").strip().split(",") == database.TRANSACTION_COLUMNS


def test_delete_transaction_also_deletes_its_label(temp_database):
    tid = database.insert_transaction(record(), synthetic_label=0)
    other = database.insert_transaction(record())
    assert database.delete_transaction(tid) is True
    assert database.delete_transaction(tid) is False
    assert [r["transaction_id"] for r in database.fetch_transactions()] == [other]
    with closing(sqlite3.connect(temp_database)) as conn:
        assert conn.execute("SELECT COUNT(*) FROM synthetic_labels").fetchone()[0] == 0


def test_reset_needs_confirmation(temp_database):
    database.insert_transaction(record(), synthetic_label=1)
    for not_confirmed in (False, None, "yes", 1):
        assert database.reset_database(not_confirmed) is False
    assert database.reset_database() is False
    assert database.count_transactions() == 1
    assert database.reset_database(confirm=True) is True
    assert database.count_transactions() == 0
    with closing(sqlite3.connect(temp_database)) as conn:
        assert conn.execute("SELECT COUNT(*) FROM synthetic_labels").fetchone()[0] == 0
    assert database.fetch_transactions() == []                              # still usable afterwards


def test_new_transaction_ids_are_unique():
    assert len({database.new_transaction_id() for _ in range(5000)}) == 5000


def test_alert_summary_empty_and_filled():
    empty = database.alert_summary()
    assert empty["total"] == 0 and empty["by_device"] == {} and empty["avg_risk_score"] == 0.0
    database.insert_transactions([
        record(prediction="HIGH RISK", risk_score=80, source="manual", device_status="new", otp_status="not_verified"),
        record(prediction="HIGH RISK", risk_score=60, source="simulation", device_status="new",
               limit_status=config.LIMIT_EXCEEDED),
        record(prediction="HIGH RISK", risk_score=40, source="simulation", device_status="unusual"),
        record(prediction="SAFE", risk_score=1, device_status="new"),
    ])
    s = database.alert_summary()
    assert (s["total"], s["manual"], s["simulation"], s["limit_exceeded"]) == (3, 1, 2, 1)
    assert s["avg_risk_score"] == 60.0
    assert s["by_device"] == {"new": 2, "unusual": 1} and s["by_otp"] == {"not_verified": 1, "verified": 2}


def test_export_csv_text_matches_export_csv(tmp_path):
    database.insert_transactions([record(prediction="HIGH RISK", source="simulation"), record()], labels=[1, None])
    text = database.export_csv_text(prediction="HIGH RISK")
    database.export_csv(tmp_path / "x.csv", prediction="HIGH RISK")
    assert text == (tmp_path / "x.csv").read_text(encoding="utf-8").replace("\r\n", "\n")
    assert len(text.strip().splitlines()) == 2 and config.HIDDEN_LABEL_COL not in text
    assert database.export_csv_text(prediction="nothing").strip().split(",") == database.TRANSACTION_COLUMNS
