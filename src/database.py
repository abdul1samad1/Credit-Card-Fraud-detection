"""SQLite storage for transactions (no Streamlit). All queries use ? parameters.

Two tables:
  transactions      - everything the app shows (inputs, limit status, AI result, ...)
  synthetic_labels  - the hidden synthetic ground truth, kept SEPARATE so it is obvious
                      it is not a model input.

The database file is data/transactions.db unless the FRAUD_DB_PATH environment variable
is set. The variable is read on every call, so tests can point to a temporary file.
"""
import csv
import json
import os
import sqlite3
import uuid
from contextlib import contextmanager
from datetime import date, datetime
from pathlib import Path

from src import config

TRANSACTION_COLUMNS = [
    "transaction_id", "timestamp", "amount", "available_limit", "otp_status", "device_status",
    "time_context", "location_context", "txn_frequency", "limit_status", "prediction",
    "risk_score", "probability", "threshold", "explanations", "source", "session_id",
]

_SCHEMA = """
CREATE TABLE IF NOT EXISTS transactions (
    transaction_id   TEXT PRIMARY KEY,
    timestamp        TEXT NOT NULL,
    amount           REAL NOT NULL,
    available_limit  REAL NOT NULL,
    otp_status       TEXT NOT NULL,
    device_status    TEXT NOT NULL,
    time_context     TEXT NOT NULL,
    location_context TEXT NOT NULL,
    txn_frequency    INTEGER NOT NULL,
    limit_status     TEXT NOT NULL,
    prediction       TEXT NOT NULL,
    risk_score       INTEGER NOT NULL,
    probability      REAL NOT NULL,
    threshold        REAL,
    explanations     TEXT NOT NULL DEFAULT '[]',
    source           TEXT NOT NULL,
    session_id       TEXT
);
CREATE TABLE IF NOT EXISTS synthetic_labels (
    transaction_id     TEXT PRIMARY KEY REFERENCES transactions(transaction_id) ON DELETE CASCADE,
    is_fraud_synthetic INTEGER NOT NULL CHECK (is_fraud_synthetic IN (0, 1))
);
CREATE INDEX IF NOT EXISTS idx_tx_session ON transactions(session_id);
CREATE INDEX IF NOT EXISTS idx_tx_timestamp ON transactions(timestamp);
"""

# Allowed filters: keyword -> column (a fixed whitelist, so no user text becomes SQL).
_FILTER_COLUMNS = {"prediction": "prediction", "source": "source", "limit_status": "limit_status",
                   "otp_status": "otp_status", "device_status": "device_status", "session_id": "session_id"}
_SEARCH_COLUMNS = ["transaction_id", "otp_status", "device_status", "time_context", "location_context",
                   "limit_status", "prediction", "source", "session_id", "explanations",
                   "CAST(amount AS TEXT)", "timestamp"]


# --------------------------------------------------------------------------- #
# Connection helpers
# --------------------------------------------------------------------------- #
def get_db_path(db_path=None):
    """Path used for the database: argument > FRAUD_DB_PATH > data/transactions.db."""
    return Path(db_path or os.environ.get("FRAUD_DB_PATH") or config.DEFAULT_DB_PATH)


@contextmanager
def _connect(db_path=None):
    path = get_db_path(db_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(path)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")      # needed so deleting a transaction deletes its label
    conn.executescript(_SCHEMA)                   # harmless if tables exist -> empty DB never crashes
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def init_db(db_path=None):
    """Create the database file and tables (safe to call many times). Returns the path."""
    with _connect(db_path):
        pass
    return get_db_path(db_path)


def new_transaction_id():
    """Unique ID such as TXN-3F2A9C1B7D4E8A60 (random UUID4)."""
    return "TXN-" + uuid.uuid4().hex[:16].upper()


def _now():
    return datetime.now().isoformat(timespec="milliseconds")


# --------------------------------------------------------------------------- #
# Insert / delete
# --------------------------------------------------------------------------- #
def _prepare(record):
    """Fill defaults and convert explanations to JSON text."""
    row = dict(record)
    row.setdefault("transaction_id", None)
    row["transaction_id"] = row["transaction_id"] or new_transaction_id()
    row["timestamp"] = row.get("timestamp") or _now()
    row.setdefault("threshold", None)
    row.setdefault("session_id", None)
    explanations = row.get("explanations", [])
    row["explanations"] = explanations if isinstance(explanations, str) else json.dumps(explanations)
    return {c: row.get(c) for c in TRANSACTION_COLUMNS}


def insert_transactions(records, labels=None, db_path=None):
    """Insert many transactions in one database transaction.

    records : list of dicts with the TRANSACTION_COLUMNS keys (ID and timestamp optional)
    labels  : optional list (same length) of synthetic labels 0/1 or None. They go to the
              separate synthetic_labels table.
    Returns the list of transaction IDs.
    """
    prepared = [_prepare(r) for r in records]
    if labels is not None and len(labels) != len(prepared):
        raise ValueError("labels must have the same length as records.")
    placeholders = ", ".join("?" for _ in TRANSACTION_COLUMNS)
    sql = f"INSERT INTO transactions ({', '.join(TRANSACTION_COLUMNS)}) VALUES ({placeholders})"
    with _connect(db_path) as conn:
        for row in prepared:
            conn.execute(sql, [row[c] for c in TRANSACTION_COLUMNS])
        if labels is not None:
            for row, label in zip(prepared, labels):
                if label is not None:
                    conn.execute("INSERT INTO synthetic_labels (transaction_id, is_fraud_synthetic) VALUES (?, ?)",
                                 (row["transaction_id"], int(label)))
    return [r["transaction_id"] for r in prepared]


def insert_transaction(record, synthetic_label=None, db_path=None):
    """Insert one transaction (optionally with its synthetic label). Returns its ID."""
    labels = None if synthetic_label is None else [synthetic_label]
    return insert_transactions([record], labels, db_path)[0]


def delete_transaction(transaction_id, db_path=None):
    """Delete one transaction (and its synthetic label). Returns True if it existed."""
    with _connect(db_path) as conn:
        cur = conn.execute("DELETE FROM transactions WHERE transaction_id = ?", (transaction_id,))
        return cur.rowcount > 0


def reset_database(confirm=False, db_path=None):
    """Delete ALL transactions and labels - only when confirm is exactly True.

    Returns True if the data was deleted, False if nothing was done.
    """
    if confirm is not True:
        return False
    with _connect(db_path) as conn:
        conn.execute("DELETE FROM synthetic_labels")
        conn.execute("DELETE FROM transactions")
    return True


# --------------------------------------------------------------------------- #
# Query helpers
# --------------------------------------------------------------------------- #
def _iso(value, end_of_day=False):
    if isinstance(value, datetime):
        return value.isoformat()
    if isinstance(value, date):
        return value.isoformat() + ("T23:59:59.999" if end_of_day else "")
    text = str(value)
    return text + "T23:59:59.999" if (end_of_day and len(text) == 10) else text


def _build_where(filters, alias=""):
    """Turn keyword filters into a WHERE clause + parameters.

    alias: optional table alias ("t") when the query joins another table.
    """
    pre = alias + "." if alias else ""
    clauses, params = [], []
    for key, value in filters.items():
        if value is None or value == "":
            continue
        if key in _FILTER_COLUMNS:
            clauses.append(f"{pre}{_FILTER_COLUMNS[key]} = ?")
            params.append(value)
        elif key == "date_from":
            clauses.append(f"{pre}timestamp >= ?")
            params.append(_iso(value))
        elif key == "date_to":
            clauses.append(f"{pre}timestamp <= ?")
            params.append(_iso(value, end_of_day=True))
        elif key == "text":
            escaped = str(value).replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")
            clauses.append("(" + " OR ".join(f"{c} LIKE ? ESCAPE '\\'" for c in _SEARCH_COLUMNS) + ")")
            params.extend([f"%{escaped}%"] * len(_SEARCH_COLUMNS))
        else:
            raise ValueError(f"Unknown filter: {key}")
    return (" WHERE " + " AND ".join(clauses)) if clauses else "", params


def _row_to_dict(row):
    d = dict(row)
    try:
        d["explanations"] = json.loads(d.get("explanations") or "[]")
    except ValueError:
        d["explanations"] = []
    return d


def filter_transactions(limit=100, offset=0, db_path=None, **filters):
    """Newest first. Filters: prediction, source, limit_status, otp_status, device_status,
    session_id, date_from, date_to, text (search). Empty database -> []."""
    where, params = _build_where(filters)
    sql = f"SELECT * FROM transactions{where} ORDER BY rowid DESC LIMIT ? OFFSET ?"
    with _connect(db_path) as conn:
        return [_row_to_dict(r) for r in conn.execute(sql, params + [int(limit), int(offset)])]


def fetch_transactions(limit=100, offset=0, db_path=None):
    """Newest transactions first (paged)."""
    return filter_transactions(limit=limit, offset=offset, db_path=db_path)


def search_transactions(query, limit=100, offset=0, db_path=None, **filters):
    """Search a transaction ID or any text/number field (case-insensitive, partial match)."""
    return filter_transactions(limit=limit, offset=offset, db_path=db_path, text=query, **filters)


def count_transactions(db_path=None, **filters):
    """How many rows match the filters (for paging)."""
    where, params = _build_where(filters)
    with _connect(db_path) as conn:
        return conn.execute(f"SELECT COUNT(*) FROM transactions{where}", params).fetchone()[0]


# --------------------------------------------------------------------------- #
# Statistics and export
# --------------------------------------------------------------------------- #
def summary_stats(db_path=None, session_id=None, source=None):
    """Totals and, for simulation rows, how well predictions match the synthetic labels.

    Everything is 0 for an empty database.
    """
    where, params = _build_where({"session_id": session_id, "source": source})
    with _connect(db_path) as conn:
        r = conn.execute(
            "SELECT COUNT(*) AS total,"
            " COALESCE(SUM(prediction = ?), 0) AS safe,"
            " COALESCE(SUM(prediction = ?), 0) AS high_risk,"
            " COALESCE(SUM(limit_status = ?), 0) AS limit_exceeded,"
            " COALESCE(SUM(source = ?), 0) AS manual,"
            " COALESCE(SUM(source = ?), 0) AS simulation"
            f" FROM transactions{where}",
            [config.LABEL_SAFE, config.LABEL_HIGH_RISK, config.LIMIT_EXCEEDED,
             config.SOURCE_MANUAL, config.SOURCE_SIMULATION] + params).fetchone()
        join_where, join_params = _build_where({"session_id": session_id, "source": source}, alias="t")
        a = conn.execute(
            "SELECT COUNT(*) AS n,"
            " COALESCE(SUM(t.prediction = ? AND s.is_fraud_synthetic = 1), 0) AS tp,"
            " COALESCE(SUM(t.prediction = ? AND s.is_fraud_synthetic = 0), 0) AS fp,"
            " COALESCE(SUM(t.prediction = ? AND s.is_fraud_synthetic = 0), 0) AS tn,"
            " COALESCE(SUM(t.prediction = ? AND s.is_fraud_synthetic = 1), 0) AS fn"
            " FROM transactions t JOIN synthetic_labels s ON s.transaction_id = t.transaction_id"
            + join_where,
            [config.LABEL_HIGH_RISK, config.LABEL_HIGH_RISK, config.LABEL_SAFE, config.LABEL_SAFE]
            + join_params).fetchone()

    total = int(r["total"])
    n_lab = int(a["n"])
    return {
        "total": total,
        "safe": int(r["safe"]),
        "high_risk": int(r["high_risk"]),
        "limit_exceeded": int(r["limit_exceeded"]),
        "manual": int(r["manual"]),
        "simulation": int(r["simulation"]),
        "fraud_risk_pct": round(100.0 * r["high_risk"] / total, 2) if total else 0.0,
        "synthetic_evaluation": {
            "labelled_rows": n_lab,
            "true_positive": int(a["tp"]), "false_positive": int(a["fp"]),
            "true_negative": int(a["tn"]), "false_negative": int(a["fn"]),
            "agreement_pct": round(100.0 * (a["tp"] + a["tn"]) / n_lab, 2) if n_lab else 0.0,
        },
    }


def alert_summary(db_path=None):
    """Numbers for the Fraud Alerts page: HIGH RISK transactions only.

    Returns total, manual, simulation, average risk score, how many were also LIMIT EXCEEDED,
    and counts per device status and OTP status. All zero/empty for an empty database.
    """
    high = config.LABEL_HIGH_RISK
    with _connect(db_path) as conn:
        r = conn.execute(
            "SELECT COUNT(*) AS total, COALESCE(SUM(source = ?), 0) AS manual,"
            " COALESCE(SUM(source = ?), 0) AS simulation, COALESCE(AVG(risk_score), 0) AS avg_risk,"
            " COALESCE(SUM(limit_status = ?), 0) AS limit_exceeded FROM transactions WHERE prediction = ?",
            (config.SOURCE_MANUAL, config.SOURCE_SIMULATION, config.LIMIT_EXCEEDED, high)).fetchone()
        by_device = {row[0]: row[1] for row in conn.execute(
            "SELECT device_status, COUNT(*) FROM transactions WHERE prediction = ? GROUP BY device_status", (high,))}
        by_otp = {row[0]: row[1] for row in conn.execute(
            "SELECT otp_status, COUNT(*) FROM transactions WHERE prediction = ? GROUP BY otp_status", (high,))}
    return {"total": int(r["total"]), "manual": int(r["manual"]), "simulation": int(r["simulation"]),
            "avg_risk_score": round(float(r["avg_risk"]), 1), "limit_exceeded": int(r["limit_exceeded"]),
            "by_device": by_device, "by_otp": by_otp}


def export_csv_text(db_path=None, **filters):
    """Same content as export_csv, returned as text (for st.download_button). No synthetic labels."""
    import io
    where, params = _build_where(filters)
    with _connect(db_path) as conn:
        rows = conn.execute(f"SELECT {', '.join(TRANSACTION_COLUMNS)} FROM transactions{where} "
                            "ORDER BY rowid DESC", params).fetchall()
    buffer = io.StringIO()
    writer = csv.writer(buffer, lineterminator="\n")
    writer.writerow(TRANSACTION_COLUMNS)
    writer.writerows([list(r) for r in rows])
    return buffer.getvalue()


def export_csv(path, db_path=None, **filters):
    """Write matching transactions to a CSV file (without the synthetic labels).

    Returns the number of rows written (0 for an empty database - the header is still written).
    """
    where, params = _build_where(filters)
    with _connect(db_path) as conn:
        rows = conn.execute(f"SELECT {', '.join(TRANSACTION_COLUMNS)} FROM transactions{where} "
                            "ORDER BY rowid DESC", params).fetchall()
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(TRANSACTION_COLUMNS)
        writer.writerows([list(r) for r in rows])
    return len(rows)
