"""Unit tests for the helpers in src/ui.py that return values or figures (no running app needed)."""
import pytest

from src import config, ui

REAL_THEME_KEYS = {"background", "secondary_background", "text", "primary", "safe", "danger", "warning", "neutral"}


# --- badges ---------------------------------------------------------------------------
@pytest.mark.parametrize("status,expected", [
    ("SAFE", "fd-badge-safe"), ("safe", "fd-badge-safe"),
    ("HIGH RISK", "fd-badge-danger"),
    ("LIMIT EXCEEDED", "fd-badge-warning"),
    ("WITHIN LIMIT", "fd-badge-neutral"),
    ("idle", "fd-badge-neutral"), ("running", "fd-badge-safe"),
    ("paused", "fd-badge-warning"), ("stopped", "fd-badge-danger"),
    ("something else", "fd-badge-neutral"),
])
def test_badge_class_mapping(status, expected):
    assert ui.badge_class(status) == expected


def test_badge_html_and_escaping():
    assert 'class="fd-badge fd-badge-danger"' in ui.badge_html("HIGH RISK")
    assert ">RUNNING<" in ui.badge_html("running")
    assert ">READY<" in ui.badge_html("SAFE", "ready") and "fd-badge-safe" in ui.badge_html("SAFE", "ready")
    assert "<script>" not in ui.badge_html("<script>alert(1)</script>")


def test_badges_for_every_model_label_and_simulator_state():
    from src.simulator import IDLE, PAUSED, RUNNING, STOPPED
    for label in (config.LABEL_SAFE, config.LABEL_HIGH_RISK, config.LIMIT_EXCEEDED, config.LIMIT_WITHIN,
                  IDLE, RUNNING, PAUSED, STOPPED):
        assert ui.badge_class(label) != "fd-badge-neutral" or label in (config.LIMIT_WITHIN, IDLE)


# --- theme -------------------------------------------------------------------------------
def test_theme_colours_match_streamlit_config_file():
    tomllib = pytest.importorskip("tomllib")
    with open(config.PROJECT_ROOT / ".streamlit" / "config.toml", "rb") as f:
        theme = tomllib.load(f)["theme"]
    assert theme["base"] == "dark"
    assert theme["primaryColor"].lower() == config.THEME["primary"].lower()
    assert theme["backgroundColor"].lower() == config.THEME["background"].lower()
    assert theme["secondaryBackgroundColor"].lower() == config.THEME["secondary_background"].lower()
    assert theme["textColor"].lower() == config.THEME["text"].lower()
    assert REAL_THEME_KEYS <= set(config.THEME)


def test_disclaimer_text():
    assert config.DISCLAIMER_SHORT == "Academic prototype, NOT REAL BANK TRANSACTIONS"
    assert not hasattr(ui, "disclaimer_banner")                 # the large banner was removed


# --- charts -----------------------------------------------------------------------------------
def test_risk_gauge():
    fig = ui.risk_gauge(95, threshold=0.27)
    assert fig.data[0].value == 95 and fig.data[0].gauge.axis.range == (0, 100)
    assert fig.data[0].gauge.bar.color == config.THEME["danger"]
    assert ui.risk_gauge(3, threshold=0.27).data[0].gauge.bar.color == config.THEME["safe"]
    assert ui.risk_gauge(250).data[0].value == 100 and ui.risk_gauge(-4).data[0].value == 0   # clamped


def test_risk_histogram():
    fig = ui.risk_histogram([1, 4, 5, 90, 95], threshold=0.27)
    assert len(fig.data) == 1 and len(fig.layout.shapes) == 1
    empty = ui.risk_histogram([])
    assert len(empty.data) == 0 and empty.layout.annotations[0].text == "No data yet"


def make_rows(n=30):
    return [{"timestamp": f"2025-01-01T10:00:{i:02d}.000", "prediction": "HIGH RISK" if i % 5 == 0 else "SAFE"}
            for i in range(n)]


def test_transactions_over_time():
    fig = ui.transactions_over_time(make_rows())
    assert {t.name for t in fig.data} == {"SAFE", "HIGH RISK"}
    assert sum(sum(t.y) for t in fig.data) == 30
    assert len(ui.transactions_over_time([]).data) == 0
    assert len(ui.transactions_over_time([{"timestamp": "not a date", "prediction": "SAFE"}]).data) == 0


def test_transactions_over_time_long_span_uses_coarser_bucket():
    rows = [{"timestamp": "2025-01-01T00:00:00", "prediction": "SAFE"},
            {"timestamp": "2025-01-01T23:00:00", "prediction": "SAFE"}]
    assert sum(sum(t.y) for t in ui.transactions_over_time(rows).data) == 2


def test_prediction_breakdown():
    fig = ui.prediction_breakdown({"SAFE": 40, "HIGH RISK": 5, "LIMIT EXCEEDED": 2})
    assert list(fig.data[0].x) == ["SAFE", "HIGH RISK", "LIMIT EXCEEDED"]
    assert list(fig.data[0].marker.color) == [config.THEME["safe"], config.THEME["danger"], config.THEME["warning"]]
    assert len(ui.prediction_breakdown({}).data) == 0 and len(ui.prediction_breakdown({"SAFE": 0}).data) == 0


@pytest.mark.parametrize("track", ["A", "B", "a"])
def test_pr_curve_reads_saved_reports(track):
    fig = ui.pr_curve_figure(track)
    assert len(fig.data) == 1 and "(selected)" in fig.data[0].name       # only the selected model
    assert 2 <= len(fig.data[0].x) <= config.PR_CURVE_MAX_POINTS
    assert all(0 <= v <= 1 for v in fig.data[0].y)
    assert len(ui.pr_curve_figure(track, show_all=True).data) >= 3
    assert len(ui.pr_curve_figure(track, split="validation").data) == 1


def test_pr_curve_without_saved_reports(tmp_path):
    fig = ui.pr_curve_figure("A", reports_dir=tmp_path)
    assert len(fig.data) == 0 and "python -m src.train_model --track all" in fig.layout.annotations[0].text
    (tmp_path / config.TRACK_A_METRICS_FILE).write_text("{ not json", encoding="utf-8")
    assert len(ui.pr_curve_figure("A", reports_dir=tmp_path).data) == 0       # corrupt file: no crash


# --- tables ---------------------------------------------------------------------------------------
def test_transactions_to_dataframe():
    rows = [{"timestamp": "t", "transaction_id": "TXN-1", "amount": 5.0, "prediction": "HIGH RISK", "risk_score": 90,
             "explanations": [{"text": "The device is new"}, {"text": "The location is foreign"}], "source": "manual",
             "extra_column": 1}]
    df = ui.transactions_to_dataframe(rows)
    assert df.loc[0, "reasons"] == "The device is new | The location is foreign"
    assert "extra_column" not in df.columns and "explanations" not in df.columns
    empty = ui.transactions_to_dataframe([])
    assert empty.empty and list(empty.columns) == ui.TABLE_COLUMNS


def test_models_dir_override(monkeypatch, tmp_path):
    assert config.get_models_dir() == config.MODELS_DIR
    monkeypatch.setenv("FRAUD_MODELS_DIR", str(tmp_path))
    assert config.get_models_dir() == tmp_path


# --- Phase 6 helpers ---------------------------------------------------------------------------
ROW = {"timestamp": "2025-01-01T10:20:30.123", "transaction_id": "TXN-<b>1</b>", "amount": 1234.5,
       "prediction": "HIGH RISK", "risk_score": 88, "limit_status": "LIMIT EXCEEDED", "source": "simulation",
       "explanations": [{"text": "The device is <new>"}, {"text": "second"}, {"text": "third"}, {"text": "fourth"}]}


def test_feed_html_has_badges_and_escapes_text():
    out = ui.feed_html([ROW])
    assert "fd-badge-danger" in out and "fd-badge-warning" in out and "10:20:30" in out and "1,234.50" in out
    assert "<b>1</b>" not in out and "&lt;b&gt;1&lt;/b&gt;" in out and "&lt;new&gt;" in out


def test_alert_feed_html_limits_reasons():
    out = ui.alert_feed_html([ROW], max_reasons=2)
    assert out.count("<li>") == 2 and "third" not in out and "fd-alert" in out
    assert ui.alert_feed_html([]) == ""


def test_security_indicator_tones():
    calm = dict(otp_status="verified", device_status="known", time_context="day", location_context="usual",
                txn_frequency=1)
    tones = {i["label"]: i["tone"] for i in ui.security_indicators(calm)}
    assert set(tones.values()) == {"safe"}
    risky = dict(otp_status="not_verified", device_status="unusual", time_context="night", location_context="foreign",
                 txn_frequency=9)
    tones = {i["label"]: i["tone"] for i in ui.security_indicators(risky)}
    assert tones["OTP"] == tones["Device"] == tones["Location"] == tones["Frequency (last hour)"] == "danger"
    assert tones["Time of day"] == "warning"
    assert ui.security_indicators(dict(calm, txn_frequency=4))[-1]["tone"] == "warning"


def test_evaluation_readout():
    ev = {"labelled_rows": 10, "true_positive": 3, "false_positive": 1, "true_negative": 5, "false_negative": 1,
          "agreement_pct": 80.0}
    r = ui.evaluation_readout(ev)
    assert r["precision"] == 0.75 and r["recall"] == 0.75 and r["agreement_pct"] == 80.0
    none = ui.evaluation_readout({"labelled_rows": 0, "true_positive": 0, "false_positive": 0, "true_negative": 0,
                                  "false_negative": 0, "agreement_pct": 0.0})
    assert none["precision"] is None and none["recall"] is None


def test_new_charts_build_and_handle_empty():
    rows = [{"transaction_id": f"T{i}", "prediction": "HIGH RISK" if i % 2 else "SAFE", "risk_score": i * 10}
            for i in range(8)]
    assert len(ui.risk_over_time(rows, 0.27).data) == 1 and len(ui.risk_over_time([]).data) == 0
    assert list(ui.category_bar({"new": 3, "unusual": 1}, "t").data[0].y) == [3, 1]
    assert len(ui.category_bar({}, "t").data) == 0
    cm = {"tn": 90, "fp": 5, "fn": 3, "tp": 2}
    assert [list(r) for r in ui.confusion_matrix_figure(cm).data[0].z] == [[90, 5], [3, 2]]
    per_k = [{"k": 2, "inertia": 10.0, "silhouette": 0.1}, {"k": 3, "inertia": 8.0, "silhouette": 0.2}]
    assert len(ui.elbow_figure(per_k).data[0].x) == 2
    assert list(ui.silhouette_figure(per_k, 3).data[0].marker.color)[1] == config.THEME["safe"]
    clusters = [{"cluster": 0, "fraud_rate": 0.02}, {"cluster": 1, "fraud_rate": 0.001}]
    assert len(ui.cluster_fraud_figure(clusters, 0.0017).data[0].x) == 2


def test_pill_and_kpi_badge_helpers():
    assert 'fd-badge-warning' in ui.pill_html("x", "warning") and "fd-badge-neutral" in ui.pill_html("x", "bogus")
    assert ui.load_json("does/not/exist.json") is None


def test_every_preset_has_a_description():
    assert set(config.MANUAL_PRESET_DESCRIPTIONS) == set(config.MANUAL_PRESETS)
    assert all(len(text) > 20 for text in config.MANUAL_PRESET_DESCRIPTIONS.values())


def test_sim_seed_environment_variable(monkeypatch):
    monkeypatch.delenv("FRAUD_SIM_SEED", raising=False)
    assert config.get_sim_seed() is None
    monkeypatch.setenv("FRAUD_SIM_SEED", "99")
    assert config.get_sim_seed() == 99
