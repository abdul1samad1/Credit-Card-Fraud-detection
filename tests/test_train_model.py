"""Tests for the Phase 3 training pipeline (fast mode, small data, temporary folders)."""
import json

import joblib
import numpy as np
import pandas as pd
import pytest
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score

from src import config
from src.data_loader import generate_synthetic_fallback
from src.preprocessing import build_track_a_preprocessor
from src.train_model import (compute_metrics, make_track_a_pipeline, pr_curve_points,
                             run_track_a, run_track_b, select_threshold, split_60_20_20,
                             write_training_report)


@pytest.fixture(scope="module")
def out(tmp_path_factory):
    """Run both tracks once in fast mode, writing only to temporary folders."""
    base = tmp_path_factory.mktemp("train")
    dirs = {"models_dir": base / "models", "reports_dir": base / "reports"}
    df, meta = generate_synthetic_fallback()
    a = run_track_a(fast=True, df=df, meta=meta, data_dir=base / "data", **dirs)
    b = run_track_b(fast=True, **dirs)
    report = write_training_report(**dirs)
    return {"base": base, "a": a, "b": b, "report": report, **dirs}


def test_models_and_files_saved(out):
    for name in (config.TRACK_A_MODEL_FILE, config.TRACK_B_MODEL_FILE, config.ISOLATION_FOREST_FILE,
                 config.KMEANS_FILE, config.TRACK_A_METADATA_FILE, config.TRACK_B_METADATA_FILE):
        assert (out["models_dir"] / name).exists(), name
    for name in (config.TRACK_A_METRICS_FILE, config.TRACK_B_METRICS_FILE, config.TRACK_A_COMPARISON_FILE,
                 config.TRACK_B_COMPARISON_FILE, config.UNSUPERVISED_FILE, config.TRAINING_REPORT_FILE):
        assert (out["reports_dir"] / name).exists(), name
    assert (out["base"] / "data" / config.HOLDOUT_SAMPLE_FILE).exists()


def test_saved_models_predict_probabilities(out):
    a = joblib.load(out["models_dir"] / config.TRACK_A_MODEL_FILE)
    b = joblib.load(out["models_dir"] / config.TRACK_B_MODEL_FILE)
    df, _ = generate_synthetic_fallback()
    pa = a.predict_proba(df[config.TRACK_A_FEATURES].head(20))[:, 1]
    assert ((pa >= 0) & (pa <= 1)).all()
    row = pd.DataFrame([{"amount": 80.0, "otp_status": "verified", "device_status": "known",
                         "time_context": "day", "location_context": "usual", "txn_frequency": 1}])
    assert 0 <= b.predict_proba(row)[0, 1] <= 1


@pytest.mark.parametrize("track,file", [("A", config.TRACK_A_METADATA_FILE), ("B", config.TRACK_B_METADATA_FILE)])
def test_metadata_is_valid(out, track, file):
    meta = json.loads((out["models_dir"] / file).read_text(encoding="utf-8"))
    assert 0.0 <= meta["threshold"] <= 1.0
    for key in ("selected_model", "feature_list", "data_source", "training_date", "library_versions", "splits"):
        assert meta[key]
    assert set(meta["splits"]) == {"train", "validation", "test"}
    assert meta["feature_list"] == (config.TRACK_A_FEATURES if track == "A" else config.TRACK_B_FEATURES)
    if track == "B":   # Phase 4 addition: ranges of the training data, used by validation.py
        for col in (config.AMOUNT_COL, config.FREQ_COL):
            r = meta["training_ranges"][col]
            assert r["min"] <= r["p01"] <= r["p99"] <= r["max"]
    if track == "A":   # the test data here is the fallback, and must be labelled as such
        assert meta["data_source"] == config.DATA_SOURCE_FALLBACK and meta["is_real_data"] is False
    else:
        assert meta["data_source"] == config.DATA_SOURCE_TRACK_B


def test_label_not_in_feature_lists(out):
    assert config.TRACK_A_TARGET not in config.TRACK_A_FEATURES
    for track_file in (config.TRACK_A_METADATA_FILE, config.TRACK_B_METADATA_FILE):
        meta = json.loads((out["models_dir"] / track_file).read_text(encoding="utf-8"))
        assert config.HIDDEN_LABEL_COL not in meta["feature_list"]
        assert config.TRACK_A_TARGET not in meta["feature_list"]
        assert not set(config.INTERNAL_COLS) & set(meta["feature_list"])
    b = joblib.load(out["models_dir"] / config.TRACK_B_MODEL_FILE)
    assert config.HIDDEN_LABEL_COL not in " ".join(b.named_steps["prep"].get_feature_names_out())


def test_thresholds_between_0_and_1_and_selection_on_validation(out):
    for key in ("a", "b"):
        results = out[key]["results"]
        for r in results.values():
            assert 0.0 <= r["threshold"] <= 1.0
        best_val = max(results, key=lambda n: results[n]["validation"]["pr_auc"])
        assert out[key]["selected"] == best_val          # chosen by validation PR-AUC only


def test_metrics_files_have_required_content(out):
    metrics = json.loads((out["reports_dir"] / config.TRACK_A_METRICS_FILE).read_text(encoding="utf-8"))
    model = metrics["models"][metrics["selected_model"]]
    for part in ("validation", "test"):
        assert {"precision", "recall", "f1", "pr_auc", "confusion_matrix"} <= set(model[part])
        assert "accuracy" not in model[part]
    curve = model["test_pr_curve"]
    assert len(curve["precision"]) == len(curve["recall"]) <= config.PR_CURVE_MAX_POINTS


def test_five_supervised_models_and_unsupervised_results(out):
    table = pd.read_csv(out["reports_dir"] / config.TRACK_A_COMPARISON_FILE)
    assert (table["type"] == "supervised").sum() == 5
    assert table["selected"].sum() == 1
    uns = json.loads((out["reports_dir"] / config.UNSUPERVISED_FILE).read_text(encoding="utf-8"))
    assert uns["kmeans"]["chosen_k"] in [r["k"] for r in uns["kmeans"]["per_k"]]
    assert all({"inertia", "silhouette"} <= set(r) for r in uns["kmeans"]["per_k"])
    assert len(uns["kmeans"]["cluster_fraud_rates"]) == uns["kmeans"]["chosen_k"]
    assert uns["isolation_forest"]["validation"]["pr_auc"] >= 0


def test_holdout_sample_has_fraud_rows(out):
    sample = pd.read_csv(out["base"] / "data" / config.HOLDOUT_SAMPLE_FILE)
    assert config.TRACK_A_TARGET in sample.columns
    assert sample[config.TRACK_A_TARGET].sum() > 0 and len(sample) <= 60


def test_report_mentions_fallback_warning(out):
    text = out["report"].read_text(encoding="utf-8")
    assert "SYNTHETIC FALLBACK" in text and "Selected model" in text


# --------------------------------------------------------------------------- #
# SMOTE must only act on training data
# --------------------------------------------------------------------------- #
class SpySMOTE(SMOTE):
    """SMOTE that records how many rows it is asked to resample."""
    calls = []

    def fit_resample(self, X, y, **kwargs):
        SpySMOTE.calls.append(len(X))
        return super().fit_resample(X, y, **kwargs)


def test_smote_only_runs_on_training_rows_inside_pipeline():
    df, _ = generate_synthetic_fallback()
    df = df.sample(6000, random_state=1)
    X_train, X_val, X_test, y_train, y_val, y_test = split_60_20_20(df[config.TRACK_A_FEATURES],
                                                                    df[config.TRACK_A_TARGET])
    pipe = ImbPipeline([("prep", build_track_a_preprocessor()),
                        ("smote", SpySMOTE(sampling_strategy=0.2, k_neighbors=3, random_state=0)),
                        ("model", LogisticRegression(max_iter=200))])
    SpySMOTE.calls.clear()
    pipe.fit(X_train, y_train)
    assert SpySMOTE.calls == [len(X_train)]                       # fit: SMOTE saw only training rows
    pipe.predict_proba(X_val)
    pipe.predict_proba(X_test)
    assert SpySMOTE.calls == [len(X_train)]                       # predict: SMOTE never ran again

    # Inside cross-validation SMOTE sees only the training folds, never the held-out fold
    SpySMOTE.calls.clear()
    cross_val_score(pipe, X_train, y_train, cv=3, scoring="average_precision")
    assert len(SpySMOTE.calls) == 3
    assert all(n < len(X_train) for n in SpySMOTE.calls)


def test_smote_step_position_in_candidate_pipelines():
    with_smote = make_track_a_pipeline(LogisticRegression(), True, n_train_fraud=50)
    without = make_track_a_pipeline(LogisticRegression(), False, n_train_fraud=50)
    assert [name for name, _ in with_smote.steps] == ["prep", "smote", "model"]
    assert [name for name, _ in without.steps] == ["prep", "model"]


# --------------------------------------------------------------------------- #
# Small unit tests of the helpers
# --------------------------------------------------------------------------- #
def test_split_is_stratified_60_20_20():
    y = pd.Series([1] * 100 + [0] * 900)
    X = pd.DataFrame({"a": np.arange(1000)})
    X_tr, X_va, X_te, y_tr, y_va, y_te = split_60_20_20(X, y)
    assert (len(y_tr), len(y_va), len(y_te)) == (600, 200, 200)
    assert (y_tr.sum(), y_va.sum(), y_te.sum()) == (60, 20, 20)
    assert not set(X_tr.index) & set(X_va.index) and not set(X_va.index) & set(X_te.index)


def test_threshold_maximises_validation_f1():
    y = np.array([0, 0, 0, 0, 1, 1])
    scores = np.array([0.1, 0.2, 0.3, 0.6, 0.7, 0.9])
    thr, f1 = select_threshold(y, scores)
    assert thr == pytest.approx(0.7) and f1 == pytest.approx(1.0)
    m = compute_metrics(y, scores, thr)
    assert m["confusion_matrix"] == {"tn": 4, "fp": 0, "fn": 0, "tp": 2}


def test_pr_curve_downsampling():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 5000)
    curve = pr_curve_points(y, rng.random(5000))
    assert len(curve["precision"]) <= config.PR_CURVE_MAX_POINTS


def test_report_skips_a_track_with_missing_result_files(tmp_path):
    """Found while measuring memory: metadata present but the comparison CSV missing must not crash the report."""
    models, reports = tmp_path / "models", tmp_path / "reports"
    models.mkdir()
    reports.mkdir()
    (models / config.TRACK_B_METADATA_FILE).write_text("{}", encoding="utf-8")        # metadata only
    text = write_training_report(models_dir=models, reports_dir=reports).read_text(encoding="utf-8")
    assert text.count("_Not trained yet._") == 2
