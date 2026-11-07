"""AppTest tests for pages/overview.py, pages/model_performance.py and pages/settings.py."""
import json
import shutil

import pandas as pd
import pytest

from apptest_helpers import (click, drive, drive_steps, fill_database, no_exception, open_page, texts, use_fake_clock)
from src import config, database, predict

OVERVIEW = "pages/overview.py"
PERFORMANCE = "pages/model_performance.py"
SETTINGS = "pages/settings.py"


def kpi_values(at):
    """{label: value} for the KPI cards on the page."""
    import re
    found = {}
    for m in at.markdown:
        match = re.search(r'fd-kpi-label">([^<]+)</div><div class="fd-kpi-value[^"]*">(?:<span[^>]*>)?([^<]*)', m.value)
        if match:
            found[match.group(1)] = match.group(2)
    return found


# ---------------------------------------------------------------- overview ------------------------------
def test_overview_empty_database():
    at = open_page(OVERVIEW)
    no_exception(at)
    kpis = kpi_values(at)
    assert kpis["Total transactions"] == "0" and kpis["High risk"] == "0" and kpis["Fraud-risk share"] == "0.00%"
    assert "No transactions yet" in texts(at) and len(at.get("plotly_chart")) == 0


def test_overview_filled_database():
    fill_database(30)
    at = open_page(OVERVIEW)
    no_exception(at)
    kpis = kpi_values(at)
    assert kpis["Total transactions"] == "30" and kpis["High risk"] == "10" and kpis["Safe"] == "20"
    assert kpis["Limit exceeded"] == "5" and kpis["Fraud-risk share"] == "33.33%"
    assert kpis["Simulator"] == "IDLE"                              # state badge
    assert len(at.get("plotly_chart")) == 3                          # over time, histogram, breakdown
    assert "Recent alerts" in texts(at) and "Reason 27" in texts(at)  # newest alert's top reason
    assert texts(at).count("fd-alert") == 5                           # last 5 alerts only


def test_overview_follows_a_running_simulation():
    at = open_page(OVERVIEW)
    at.session_state["simulator"].set_speed(5)
    at.session_state["simulator"].start()
    clock = use_fake_clock(at)
    drive(at, clock, 2)                                              # the overview's live section ticks
    assert kpi_values(at)["Total transactions"] == "10"
    assert kpi_values(at)["Simulator"] == "RUNNING"


# ---------------------------------------------------------------- model performance ------------------------
def test_performance_renders_three_tabs_with_real_results():
    at = open_page(PERFORMANCE)
    no_exception(at)
    assert [t.label for t in at.tabs] == ["Track A - Kaggle data", "Track B - behavioural data", "Unsupervised"]
    t = texts(at)
    assert "Random Forest + SMOTE was selected" in t and "Gradient Boosting was selected" in t
    assert "highest validation PR-AUC" in t and "Chosen k = 4" in t
    assert "SYNTHETIC" in t and "DEMO DATA WARNING" not in t         # real Kaggle data -> no demo warning
    assert len(at.dataframe) == 5                                    # 2 comparison tables + 3 unsupervised tables
    meta = json.loads((config.MODELS_DIR / config.TRACK_A_METADATA_FILE).read_text(encoding="utf-8"))
    assert f"{meta['threshold']:.4f}" in t


def test_performance_numbers_match_the_saved_files():
    at = open_page(PERFORMANCE)
    metrics = json.loads((config.REPORTS_DIR / config.TRACK_A_METRICS_FILE).read_text(encoding="utf-8"))
    best = metrics["models"][metrics["selected_model"]]["test"]
    assert f"{best['pr_auc']:.4f}" in texts(at) and f"{best['recall']:.4f}" in texts(at)


def test_holdout_button_scores_the_kaggle_sample():
    at = open_page(PERFORMANCE)
    at.button(key="score_holdout").click().run()
    no_exception(at)
    sample = pd.read_csv(config.DATA_DIR / config.HOLDOUT_SAMPLE_FILE)
    scored = predict.predict_track_a(sample)
    flagged = scored["prediction"] == config.LABEL_HIGH_RISK
    kpis = kpi_values(at)
    assert kpis["Rows scored"] == str(len(sample))
    assert kpis["Real frauds in sample"] == str(int((sample["Class"] == 1).sum()))
    assert kpis["Frauds caught"] == str(int((flagged & (sample["Class"] == 1)).sum()))
    assert kpis["False alarms"] == str(int((flagged & (sample["Class"] == 0)).sum()))
    table = next(d.value for d in at.dataframe if "true Class (1 = fraud)" in d.value.columns)
    assert len(table) == len(sample)
    assert "anonymised PCA features" in texts(at)


def test_performance_missing_reports_show_helpful_message(monkeypatch, tmp_path):
    monkeypatch.setenv("FRAUD_REPORTS_DIR", str(tmp_path / "reports"))
    monkeypatch.setenv("FRAUD_MODELS_DIR", str(tmp_path / "models"))
    at = open_page(PERFORMANCE)
    no_exception(at)
    assert texts(at).count("No saved results found") == 3          # one per tab
    assert "python -m src.train_model --track all" in texts(at)


def test_performance_shows_big_warning_for_synthetic_fallback(monkeypatch, tmp_path):
    models, reports = tmp_path / "models", tmp_path / "reports"
    shutil.copytree(config.MODELS_DIR, models, ignore=shutil.ignore_patterns("*.joblib"))
    shutil.copytree(config.REPORTS_DIR, reports)
    meta_path = models / config.TRACK_A_METADATA_FILE
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    meta["data_source"] = config.DATA_SOURCE_FALLBACK
    meta_path.write_text(json.dumps(meta), encoding="utf-8")
    monkeypatch.setenv("FRAUD_MODELS_DIR", str(models))
    monkeypatch.setenv("FRAUD_REPORTS_DIR", str(reports))
    at = open_page(PERFORMANCE)
    no_exception(at)
    assert any("DEMO DATA WARNING" in e.value for e in at.error)


# ---------------------------------------------------------------- settings -------------------------------
def test_settings_renders_with_status_tables():
    at = open_page(SETTINGS)
    no_exception(at)
    t = texts(at)
    assert "Kaggle file" in t and "present" in t and "Project limitations" in t
    assert "NOT a real banking system" in t and "python -m src.train_model --track A" in " ".join(c.value for c in at.code)
    datasets, files = at.dataframe[0].value, at.dataframe[1].value
    assert set(datasets["Data source"]) == {config.DATA_SOURCE_REAL, config.DATA_SOURCE_TRACK_B}
    assert (files["Present"] == "yes").all() and len(files) == 6


def test_threshold_slider_sets_override_and_reset_clears_it():
    at = open_page(SETTINGS)
    default = at.session_state["threshold_override"]
    assert default is None and "model default threshold 0.2746" in texts(at)
    at.slider(key="w_threshold").set_value(0.5).run()
    assert at.session_state["threshold_override"] == 0.5 and "Override active: 0.50" in texts(at)
    click(at, "reset_threshold")
    assert at.session_state["threshold_override"] is None
    assert at.slider(key="w_threshold").value == pytest.approx(0.27)
    assert "model default threshold" in texts(at)


def test_threshold_override_affects_simulation():
    at = open_page(SETTINGS)
    at.slider(key="w_threshold").set_value(0.01).run()               # flag almost everything
    at.switch_page("pages/live_simulation.py").run()
    click(at, "sim_start")
    clock = use_fake_clock(at)
    at.radio(key="w_speed").set_value(5).run()
    drive_steps(at, clock, 6)
    c = at.session_state["simulator"].counters
    assert c["generated"] == 30
    rows = database.fetch_transactions()
    assert {r["threshold"] for r in rows} == {0.01}                  # every decision used the override
    for r in rows:                                                   # ... and the label follows probability >= 0.01
        assert (r["prediction"] == config.LABEL_HIGH_RISK) == (r["probability"] >= 0.01)
    default = predict.load_track_b()["metadata"]["threshold"]
    # Some rows are flagged only because of the override (probability between 0.01 and the default threshold).
    # The rule is checked on every row instead of relying on exact counts.
    flagged_only_by_override = [r for r in rows if 0.01 <= r["probability"] < default]
    assert all(r["prediction"] == config.LABEL_HIGH_RISK for r in flagged_only_by_override)
    assert c["high_risk"] == sum(r["probability"] >= 0.01 for r in rows)


def test_default_threshold_flags_far_fewer_than_override():
    at = open_page("pages/live_simulation.py")
    click(at, "sim_start")
    clock = use_fake_clock(at)
    at.radio(key="w_speed").set_value(5).run()
    drive_steps(at, clock, 6)
    assert at.session_state["simulator"].counters["high_risk"] < 15       # default threshold: mostly SAFE


def _generated_non_known_device_share(share):
    at = open_page(SETTINGS)
    at.slider(key="w_share").set_value(share).run()
    assert at.session_state["sim_suspicious_share"] == share
    assert at.session_state["simulator"].suspicious_share == share
    at.switch_page("pages/live_simulation.py").run()
    click(at, "sim_start")
    clock = use_fake_clock(at)
    at.radio(key="w_speed").set_value(5).run()
    drive_steps(at, clock, 12)
    rows = database.fetch_transactions(limit=500)
    assert len(rows) == 60
    return sum(r["device_status"] != "known" for r in rows) / len(rows)


def test_suspicious_share_slider_changes_generation(temp_database, monkeypatch, tmp_path):
    low = _generated_non_known_device_share(0.0)
    database.reset_database(confirm=True)
    high = _generated_non_known_device_share(1.0)
    assert high > low + 0.3


def test_data_deletion_needs_two_step_confirmation():
    fill_database(30)
    at = open_page(SETTINGS)
    click(at, "delete_all")                                          # step 1: only asks
    assert any("permanently deletes" in w.value for w in at.warning)
    assert database.count_transactions() == 30
    click(at, "delete_no")                                           # cancel keeps the data
    assert database.count_transactions() == 30 and not at.warning
    click(at, "delete_all")
    click(at, "delete_yes")                                          # step 2: really deletes
    assert database.count_transactions() == 0
    assert "Deleted 30 transactions" in texts(at)
    assert at.session_state["simulator"].counters["generated"] == 0


def test_retraining_updates_models_and_clears_caches(monkeypatch, tmp_path):
    monkeypatch.setenv("FRAUD_MODELS_DIR", str(tmp_path / "models"))
    monkeypatch.setenv("FRAUD_REPORTS_DIR", str(tmp_path / "reports"))
    at = open_page(SETTINGS)
    assert any("python -m src.train_model --track all" in e.value for e in at.error)       # no models yet
    click(at, "retrain_b")                                                                  # real training run
    assert any("Retrained. Selected model" in s.value for s in at.success)
    kpis = kpi_values(at)
    assert {"Validation PR-AUC", "Test PR-AUC", "Test precision", "Test recall", "Threshold"} <= set(kpis)
    assert (tmp_path / "models" / config.TRACK_B_MODEL_FILE).exists()
    assert (tmp_path / "reports" / config.TRACK_B_METRICS_FILE).exists()
    at.run()                                                                                # next page load
    assert not any("Track B" in e.value and "not found" in e.value for e in at.error)       # new model is used
    meta = json.loads((tmp_path / "models" / config.TRACK_B_METADATA_FILE).read_text(encoding="utf-8"))
    assert predict.load_track_b()["metadata"]["training_date"] == meta["training_date"]


def test_settings_with_missing_models_does_not_crash(monkeypatch, tmp_path):
    monkeypatch.setenv("FRAUD_MODELS_DIR", str(tmp_path))
    at = open_page(SETTINGS)
    no_exception(at)
    assert "The Track B model is not available" in texts(at)
    assert (at.dataframe[0].value["Model"] == "not trained").all()
