"""Phase 3: train, compare, evaluate and save the models for BOTH tracks.

Run:
    python -m src.train_model --track A        # Kaggle data (or labelled fallback)
    python -m src.train_model --track B        # synthetic behavioural data
    python -m src.train_model --track all
    add --fast for a quick test run (smaller data, fewer trees / search iterations)

Rules followed (important for the viva)
---------------------------------------
* Stratified 60/20/20 train / validation / test split, fixed seed.
* Preprocessing (and SMOTE) live INSIDE one imblearn Pipeline together with the
  model. The pipeline is fitted on training data only, and SMOTE is only run
  while fitting - never when predicting - so validation/test data are never
  oversampled. This also holds inside cross-validation folds.
* The decision threshold is chosen on the VALIDATION set (maximum F1).
* The best model is chosen on VALIDATION PR-AUC only.
* The TEST set is scored only after the choice has been made, for reporting.
* Accuracy is not used as a metric (with ~0.2 % fraud it is meaningless).
"""
import argparse
import datetime
import json
import platform
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
import imblearn
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
from sklearn.cluster import KMeans
from sklearn.ensemble import (GradientBoostingClassifier, IsolationForest,
                              RandomForestClassifier)
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, confusion_matrix,
                             precision_recall_curve, precision_score,
                             recall_score, f1_score, silhouette_score)
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold, train_test_split

from src import config
from src.data_loader import load_track_a
from src.preprocessing import build_track_a_preprocessor, build_track_b_preprocessor
from src.synthetic_data import assert_no_leakage, generate_behavioural_data, split_features_labels

SEED = config.RANDOM_STATE


def log(message):
    """Print progress immediately (training can take several minutes)."""
    print(message, flush=True)


# =========================================================================== #
# 1. Splitting, thresholds and metrics (shared by both tracks)
# =========================================================================== #
def split_60_20_20(X, y, seed=SEED):
    """Stratified train/validation/test split of 60/20/20 (stratified = same fraud share in each part)."""
    X_train, X_rest, y_train, y_rest = train_test_split(
        X, y, test_size=config.VAL_FRAC + config.TEST_FRAC, stratify=y, random_state=seed)
    X_val, X_test, y_val, y_test = train_test_split(
        X_rest, y_rest, test_size=config.TEST_FRAC / (config.VAL_FRAC + config.TEST_FRAC),
        stratify=y_rest, random_state=seed)
    return X_train, X_val, X_test, y_train, y_val, y_test


def select_threshold(y_true, scores):
    """Return the threshold with the highest F1 on the data given (use VALIDATION data only).

    A row is predicted fraud when score >= threshold.
    """
    precision, recall, thresholds = precision_recall_curve(y_true, scores)
    precision, recall = precision[:-1], recall[:-1]          # align with `thresholds`
    f1 = 2 * precision * recall / np.maximum(precision + recall, 1e-12)
    best = int(np.argmax(f1))
    return float(thresholds[best]), float(f1[best])


def compute_metrics(y_true, scores, threshold):
    """Precision, recall, F1, PR-AUC and confusion matrix at a given threshold (no accuracy)."""
    y_true = np.asarray(y_true)
    pred = (np.asarray(scores) >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, pred, labels=[0, 1]).ravel()
    return {
        "threshold": float(threshold),
        "precision": float(precision_score(y_true, pred, zero_division=0)),
        "recall": float(recall_score(y_true, pred, zero_division=0)),
        "f1": float(f1_score(y_true, pred, zero_division=0)),
        "pr_auc": float(average_precision_score(y_true, scores)),     # threshold-free
        "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
        "n_samples": int(len(y_true)),
        "n_fraud": int(y_true.sum()),
    }


def pr_curve_points(y_true, scores, max_points=config.PR_CURVE_MAX_POINTS):
    """Precision-recall curve downsampled to about 200 points (small JSON, easy to plot)."""
    precision, recall, _ = precision_recall_curve(y_true, scores)
    idx = np.unique(np.linspace(0, len(precision) - 1, num=min(max_points, len(precision))).astype(int))
    return {"precision": np.round(precision[idx], 5).tolist(), "recall": np.round(recall[idx], 5).tolist()}


def class_summary(y_train, y_val, y_test):
    """Row count and fraud rate of every split (stored in the metadata)."""
    out = {}
    for name, y in (("train", y_train), ("validation", y_val), ("test", y_test)):
        out[name] = {"rows": int(len(y)), "fraud": int(np.sum(y)), "fraud_rate": float(np.mean(y))}
    return out


def library_versions():
    return {"python": platform.python_version(), "scikit-learn": sklearn.__version__,
            "imbalanced-learn": imblearn.__version__, "pandas": pd.__version__,
            "numpy": np.__version__, "joblib": joblib.__version__}


def training_ranges(X_train):
    """Min, max, 1st and 99th percentile of the numeric Track B features in the TRAINING split.

    validation.py uses these to warn about inputs outside the range the model has seen.
    """
    out = {}
    for col in (config.AMOUNT_COL, config.FREQ_COL):
        values = X_train[col].astype(float)
        out[col] = {"min": float(values.min()), "max": float(values.max()),
                    "p01": float(values.quantile(0.01)), "p99": float(values.quantile(0.99))}
    return out


def write_json(path, obj):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, default=str)


# =========================================================================== #
# 2. Fit candidates, choose on validation, report on test (shared by both tracks)
# =========================================================================== #
def fit_and_compare(candidates, data, extra_seconds=None):
    """Fit every candidate pipeline on TRAIN, then choose the best on VALIDATION PR-AUC.

    candidates    : dict  name -> unfitted imblearn Pipeline
    data          : (X_train, X_val, X_test, y_train, y_val, y_test)
    extra_seconds : dict  name -> extra time to add (e.g. the tuning search)
    Returns (results, selected_name, fitted_pipelines).
    """
    X_train, X_val, X_test, y_train, y_val, y_test = data
    extra_seconds = extra_seconds or {}
    results, fitted = {}, {}

    # Step 1: train + validation scores + validation threshold
    for name, pipe in candidates.items():
        start = time.time()
        pipe.fit(X_train, y_train)
        seconds = time.time() - start + extra_seconds.get(name, 0.0)
        val_scores = pipe.predict_proba(X_val)[:, 1]
        threshold, _ = select_threshold(y_val, val_scores)
        results[name] = {
            "type": "supervised",
            "train_seconds": round(seconds, 1),
            "threshold": threshold,
            "validation": compute_metrics(y_val, val_scores, threshold),
            "validation_pr_curve": pr_curve_points(y_val, val_scores),
        }
        fitted[name] = pipe
        v = results[name]["validation"]
        log(f"  {name:28s} val PR-AUC={v['pr_auc']:.4f}  F1={v['f1']:.4f}  ({seconds:.0f}s)")

    # Step 2: choose the model - validation PR-AUC ONLY
    selected = max(results, key=lambda n: results[n]["validation"]["pr_auc"])
    log(f"  -> selected on validation PR-AUC: {selected}")

    # Step 3: only now score the test set (final report; nothing is chosen from it)
    for name, pipe in fitted.items():
        test_scores = pipe.predict_proba(X_test)[:, 1]
        results[name]["test"] = compute_metrics(y_test, test_scores, results[name]["threshold"])
        results[name]["test_pr_curve"] = pr_curve_points(y_test, test_scores)
    return results, selected, fitted


def comparison_table(results, selected):
    """One row per model: validation and test numbers side by side."""
    rows = []
    for name, r in results.items():
        row = {"model": name, "type": r["type"], "selected": name == selected,
               "threshold": round(r["threshold"], 5)}
        for part in ("validation", "test"):
            short = "val" if part == "validation" else "test"
            for metric in ("pr_auc", "precision", "recall", "f1"):
                row[f"{short}_{metric}"] = round(r[part][metric], 4)
        row["train_seconds"] = r.get("train_seconds")
        rows.append(row)
    return pd.DataFrame(rows)


def model_hyperparameters(pipe):
    """Parameters of the final estimator (stored in metadata)."""
    params = pipe.named_steps["model"].get_params()
    return {k: (v if isinstance(v, (int, float, str, bool, type(None))) else str(v)) for k, v in params.items()}


# =========================================================================== #
# 3. TRACK A
# =========================================================================== #
def make_track_a_pipeline(model, use_smote, n_train_fraud):
    """prep -> (SMOTE) -> model, all in one imblearn Pipeline.

    SMOTE sits AFTER the preprocessing and BEFORE the model. imblearn only runs it
    inside fit(), so predict()/predict_proba() never touch it.
    """
    steps = [("prep", build_track_a_preprocessor())]
    if use_smote:
        # k_neighbors must be smaller than the number of fraud rows (matters in tiny test runs)
        k = max(1, min(config.SMOTE_K_NEIGHBORS, n_train_fraud - 1))
        steps.append(("smote", SMOTE(sampling_strategy=config.SMOTE_SAMPLING_STRATEGY,
                                     k_neighbors=k, random_state=SEED)))
    steps.append(("model", model))
    return ImbPipeline(steps)


def logistic(settings, balanced):
    return LogisticRegression(max_iter=settings["lr_max_iter"], solver="lbfgs", random_state=SEED,
                              class_weight="balanced" if balanced else None)


def forest(settings, balanced, **overrides):
    params = {**settings["rf_params"], **overrides}
    return RandomForestClassifier(class_weight="balanced_subsample" if balanced else None,
                                  n_jobs=config.N_JOBS, random_state=SEED, **params)


def tune_random_forest(X_train, y_train, settings):
    """Randomised hyper-parameter search for the Random Forest.

    To keep RAM and time low the search runs on a SUBSAMPLE of the training set:
    all fraud rows + a random sample of normal rows. 3-fold stratified CV scored by
    PR-AUC (average_precision). Only training data is used here. The best
    parameters are then re-fitted on the FULL training set by the caller.
    """
    rng = np.random.default_rng(SEED)
    fraud_idx = np.flatnonzero(np.asarray(y_train) == 1)
    normal_idx = np.flatnonzero(np.asarray(y_train) == 0)
    n_normal = min(len(normal_idx), settings["tuning_normal_rows"])
    keep = np.concatenate([fraud_idx, rng.choice(normal_idx, size=n_normal, replace=False)])
    X_sub, y_sub = X_train.iloc[keep], y_train.iloc[keep]

    pipe = make_track_a_pipeline(forest(settings, balanced=True), use_smote=False, n_train_fraud=len(fraud_idx))
    search = RandomizedSearchCV(
        pipe, param_distributions=settings["tuning_grid"], n_iter=settings["tuning_n_iter"],
        scoring="average_precision", cv=StratifiedKFold(3, shuffle=True, random_state=SEED),
        random_state=SEED, n_jobs=1, refit=False)
    start = time.time()
    search.fit(X_sub, y_sub)
    seconds = time.time() - start
    best = {k.replace("model__", ""): v for k, v in search.best_params_.items()}
    info = {"best_params": best, "cv_best_pr_auc": float(search.best_score_),
            "n_iter": settings["tuning_n_iter"], "cv_folds": 3,
            "tuning_rows": int(len(keep)), "tuning_fraud_rows": int(len(fraud_idx)),
            "tuning_seconds": round(seconds, 1)}
    log(f"  tuning done in {seconds:.0f}s on {len(keep)} rows, best params: {best}")
    return best, info


def isolation_scores(bundle, X):
    """Anomaly score in [0, 1] (higher = more unusual). Scaled with TRAINING min/max."""
    raw = -bundle["model"].score_samples(bundle["prep"].transform(X))
    scaled = (raw - bundle["score_min"]) / (bundle["score_max"] - bundle["score_min"])
    return np.clip(scaled, 0.0, 1.0)


def train_isolation_forest(settings, X_train, y_train, X_val, y_val, X_test, y_test):
    """Unsupervised anomaly detector. It never sees labels while fitting.

    Labels are only used afterwards to pick the threshold (validation) and to measure it.
    """
    prep = build_track_a_preprocessor().fit(X_train)
    model = IsolationForest(n_estimators=settings["iso_n_estimators"],
                            contamination=float(np.mean(y_train)),
                            n_jobs=config.N_JOBS, random_state=SEED)
    start = time.time()
    model.fit(prep.transform(X_train))
    raw_train = -model.score_samples(prep.transform(X_train))
    bundle = {"prep": prep, "model": model,
              "score_min": float(raw_train.min()), "score_max": float(raw_train.max())}
    val_scores = isolation_scores(bundle, X_val)
    threshold, _ = select_threshold(y_val, val_scores)
    bundle["threshold"] = threshold
    test_scores = isolation_scores(bundle, X_test)
    result = {
        "type": "unsupervised", "train_seconds": round(time.time() - start, 1), "threshold": threshold,
        "validation": compute_metrics(y_val, val_scores, threshold),
        "test": compute_metrics(y_test, test_scores, threshold),
        "validation_pr_curve": pr_curve_points(y_val, val_scores),
        "test_pr_curve": pr_curve_points(y_test, test_scores),
    }
    log(f"  Isolation Forest val PR-AUC={result['validation']['pr_auc']:.4f} "
        f"F1={result['validation']['f1']:.4f}")
    return bundle, result


def train_kmeans(settings, X_train, y_train):
    """K-Means = unsupervised ANALYSIS of the data, not the deployed classifier.

    Tries several k, reports inertia (within-cluster squared distance) and the
    silhouette score (-1..1, higher = better separated clusters) on a sample, then
    keeps the k with the highest silhouette. Finally reports the fraud rate in each
    cluster (labels are used only for this description, never for fitting).
    """
    prep = build_track_a_preprocessor().fit(X_train)
    rng = np.random.default_rng(SEED)
    n_fit = min(len(X_train), settings["kmeans_fit_rows"])
    fit_idx = rng.choice(len(X_train), size=n_fit, replace=False)
    X_fit = prep.transform(X_train.iloc[fit_idx])

    per_k, models = [], {}
    for k in settings["kmeans_k_values"]:
        km = KMeans(n_clusters=k, n_init=3, random_state=SEED).fit(X_fit)
        sil = silhouette_score(X_fit, km.labels_, sample_size=min(settings["silhouette_rows"], n_fit),
                               random_state=SEED)
        per_k.append({"k": k, "inertia": float(km.inertia_), "silhouette": float(sil)})
        models[k] = km
        log(f"  K-Means k={k}: inertia={km.inertia_:.0f}  silhouette={sil:.4f}")

    best = max(per_k, key=lambda r: r["silhouette"])
    best_k = best["k"]
    reason = (f"k={best_k} has the highest silhouette score ({best['silhouette']:.4f}) among "
              f"k={settings['kmeans_k_values'][0]}..{settings['kmeans_k_values'][-1]}. Inertia always "
              f"falls as k grows, so it cannot be used alone to pick k.")

    pipe = ImbPipeline([("prep", prep), ("kmeans", models[best_k])])
    clusters = pipe.predict(X_train)
    y_arr = np.asarray(y_train)
    cluster_stats = []
    for c in range(best_k):
        mask = clusters == c
        cluster_stats.append({"cluster": c, "rows": int(mask.sum()), "fraud": int(y_arr[mask].sum()),
                              "fraud_rate": float(y_arr[mask].mean()) if mask.any() else 0.0})
    result = {"per_k": per_k, "chosen_k": best_k, "reason": reason, "fit_rows": int(n_fit),
              "silhouette_sample_rows": int(min(settings["silhouette_rows"], n_fit)),
              "cluster_fraud_rates": cluster_stats,
              "overall_train_fraud_rate": float(y_arr.mean()),
              "note": "K-Means is unsupervised analysis only; it is not the deployed classifier."}
    return pipe, result


def save_holdout_sample(X_test, y_test, rows, data_dir):
    """Small hand-out sample from the TEST split (with Class) for demos."""
    rng = np.random.default_rng(SEED)
    y_arr = np.asarray(y_test)
    fraud_idx = np.flatnonzero(y_arr == 1)
    normal_idx = np.flatnonzero(y_arr == 0)
    n_fraud = min(len(fraud_idx), max(1, round(config.HOLDOUT_FRAUD_SHARE * rows)))
    n_normal = min(len(normal_idx), rows - n_fraud)
    idx = np.concatenate([rng.choice(fraud_idx, n_fraud, replace=False),
                          rng.choice(normal_idx, n_normal, replace=False)])
    sample = pd.concat([X_test.iloc[idx], y_test.iloc[idx]], axis=1).sample(frac=1, random_state=SEED)
    path = Path(data_dir) / config.HOLDOUT_SAMPLE_FILE
    path.parent.mkdir(parents=True, exist_ok=True)
    sample.to_csv(path, index=False)
    return len(sample), int(sample[config.TRACK_A_TARGET].sum())


def run_track_a(fast=False, df=None, meta=None, models_dir=None,
                reports_dir=None, data_dir=config.DATA_DIR):
    """Train and evaluate everything for Track A and save the results."""
    start_all = time.time()
    settings = config.TRACK_A_SETTINGS["fast" if fast else "full"]
    if df is None:
        df, meta = load_track_a()
    log(f"[Track A] data_source={meta['data_source']}  rows={len(df)}  fraud_rate={meta['fraud_rate']:.4%}")
    if meta["data_source"] != config.DATA_SOURCE_REAL:
        log("[Track A] WARNING: using SYNTHETIC FALLBACK demo data, NOT the Kaggle dataset.")

    # Fast mode: stratified subsample of the whole dataset
    if settings["sample_rows"] and len(df) > settings["sample_rows"]:
        df, _ = train_test_split(df, train_size=settings["sample_rows"],
                                 stratify=df[config.TRACK_A_TARGET], random_state=SEED)
        log(f"[Track A] fast mode: using a stratified sample of {len(df)} rows")

    X, y = df[config.TRACK_A_FEATURES], df[config.TRACK_A_TARGET]
    data = split_60_20_20(X, y)
    X_train, X_val, X_test, y_train, y_val, y_test = data
    splits = class_summary(y_train, y_val, y_test)
    n_fraud_train = int(y_train.sum())
    log(f"[Track A] split rows: train={len(y_train)} val={len(y_val)} test={len(y_test)}; "
        f"train frauds={n_fraud_train}")

    log("[Track A] training supervised models ...")
    best_params, tuning_info = tune_random_forest(X_train, y_train, settings)
    candidates = {
        "Logistic Regression (class weight)": make_track_a_pipeline(logistic(settings, True), False, n_fraud_train),
        "Logistic Regression + SMOTE": make_track_a_pipeline(logistic(settings, False), True, n_fraud_train),
        "Random Forest (class weight)": make_track_a_pipeline(forest(settings, True), False, n_fraud_train),
        "Random Forest + SMOTE": make_track_a_pipeline(forest(settings, False), True, n_fraud_train),
        "Random Forest (tuned)": make_track_a_pipeline(forest(settings, True, **best_params), False, n_fraud_train),
    }
    results, selected, fitted = fit_and_compare(
        candidates, data, extra_seconds={"Random Forest (tuned)": tuning_info["tuning_seconds"]})

    log("[Track A] Isolation Forest ...")
    iso_bundle, iso_result = train_isolation_forest(settings, X_train, y_train, X_val, y_val, X_test, y_test)
    log("[Track A] K-Means ...")
    kmeans_pipe, kmeans_result = train_kmeans(settings, X_train, y_train)

    # ---- save everything ---------------------------------------------------
    models_dir, reports_dir = Path(models_dir or config.get_models_dir()), Path(reports_dir or config.get_reports_dir())
    models_dir.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(fitted[selected], models_dir / config.TRACK_A_MODEL_FILE, compress=3)
    joblib.dump(iso_bundle, models_dir / config.ISOLATION_FOREST_FILE, compress=3)
    joblib.dump(kmeans_pipe, models_dir / config.KMEANS_FILE, compress=3)
    n_hold, n_hold_fraud = save_holdout_sample(X_test, y_test, settings["holdout_rows"], data_dir)

    all_for_table = {**results, "Isolation Forest (unsupervised)": iso_result}
    comparison_table(all_for_table, selected).to_csv(reports_dir / config.TRACK_A_COMPARISON_FILE, index=False)
    write_json(reports_dir / config.TRACK_A_METRICS_FILE, {"track": "A", "selected_model": selected,
                                                           "models": results})
    write_json(reports_dir / config.UNSUPERVISED_FILE, {
        "data_source": meta["data_source"],
        "isolation_forest": {"params": {"n_estimators": settings["iso_n_estimators"],
                                        "contamination": float(np.mean(y_train))}, **iso_result},
        "kmeans": kmeans_result})

    elapsed = time.time() - start_all
    write_json(models_dir / config.TRACK_A_METADATA_FILE, {
        "track": "A",
        "selected_model": selected,
        "selection_rule": "highest validation PR-AUC",
        "threshold": results[selected]["threshold"],
        "threshold_rule": "maximum F1 on the validation set",
        "feature_list": config.TRACK_A_FEATURES,
        "target": config.TRACK_A_TARGET,
        "data_source": meta["data_source"],
        "is_real_data": meta["is_real_data"],
        "data_note": meta["note"],
        "training_date": datetime.datetime.now().isoformat(timespec="seconds"),
        "fast_mode": fast,
        "random_state": SEED,
        "splits": splits,
        "smote": {"sampling_strategy": config.SMOTE_SAMPLING_STRATEGY, "k_neighbors": config.SMOTE_K_NEIGHBORS},
        "tuning": tuning_info,
        "model_hyperparameters": model_hyperparameters(fitted[selected]),
        "holdout_sample": {"file": config.HOLDOUT_SAMPLE_FILE, "rows": n_hold, "fraud_rows": n_hold_fraud},
        "files": {"best_model": config.TRACK_A_MODEL_FILE, "isolation_forest": config.ISOLATION_FOREST_FILE,
                  "kmeans": config.KMEANS_FILE},
        "library_versions": library_versions(),
        "training_seconds": round(elapsed, 1),
    })
    log(f"[Track A] finished in {elapsed:.0f}s. Selected: {selected}")
    return {"selected": selected, "results": results, "iso": iso_result, "kmeans": kmeans_result,
            "elapsed": elapsed}


# =========================================================================== #
# 4. TRACK B
# =========================================================================== #
def run_track_b(fast=False, models_dir=None, reports_dir=None):
    """Train and evaluate the Track B models on the synthetic behavioural data."""
    start_all = time.time()
    settings = config.TRACK_B_SETTINGS["fast" if fast else "full"]
    df = generate_behavioural_data(n_samples=settings["n_samples"])
    X, y = split_features_labels(df)            # X has ONLY the feature columns; y is the hidden label
    assert_no_leakage(X.columns)                # hard stop if a hidden/helper column ever slipped in
    log(f"[Track B] SYNTHETIC data  rows={len(df)}  fraud_rate={y.mean():.4%}")

    data = split_60_20_20(X, y)
    X_train, X_val, X_test, y_train, y_val, y_test = data
    splits = class_summary(y_train, y_val, y_test)

    def pipe(model):
        return ImbPipeline([("prep", build_track_b_preprocessor()), ("model", model)])   # no SMOTE for Track B

    candidates = {
        "Logistic Regression": pipe(LogisticRegression(max_iter=settings["lr_max_iter"], class_weight="balanced",
                                                       random_state=SEED)),
        "Random Forest": pipe(RandomForestClassifier(class_weight="balanced_subsample", n_jobs=config.N_JOBS,
                                                     random_state=SEED, **settings["rf_params"])),
        "Gradient Boosting": pipe(GradientBoostingClassifier(random_state=SEED, **settings["gb_params"])),
    }
    log("[Track B] training models ...")
    results, selected, fitted = fit_and_compare(candidates, data)

    models_dir, reports_dir = Path(models_dir or config.get_models_dir()), Path(reports_dir or config.get_reports_dir())
    models_dir.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(fitted[selected], models_dir / config.TRACK_B_MODEL_FILE, compress=3)
    comparison_table(results, selected).to_csv(reports_dir / config.TRACK_B_COMPARISON_FILE, index=False)
    write_json(reports_dir / config.TRACK_B_METRICS_FILE, {"track": "B", "selected_model": selected,
                                                           "models": results})
    elapsed = time.time() - start_all
    write_json(models_dir / config.TRACK_B_METADATA_FILE, {
        "track": "B",
        "selected_model": selected,
        "selection_rule": "highest validation PR-AUC",
        "threshold": results[selected]["threshold"],
        "threshold_rule": "maximum F1 on the validation set",
        "feature_list": config.TRACK_B_FEATURES,
        "categories": config.CATEGORY_VALUES,
        "training_ranges": training_ranges(X_train),
        "hidden_label_column": config.HIDDEN_LABEL_COL,
        "hidden_label_in_features": config.HIDDEN_LABEL_COL in config.TRACK_B_FEATURES,
        "data_source": config.DATA_SOURCE_TRACK_B,
        "is_real_data": False,
        "data_note": "Fully synthetic behavioural data. NOT real bank transactions.",
        "training_date": datetime.datetime.now().isoformat(timespec="seconds"),
        "fast_mode": fast,
        "random_state": SEED,
        "splits": splits,
        "generation": {"n_samples": settings["n_samples"], "suspicious_boost": config.DEFAULT_SUSPICIOUS_BOOST,
                       "base_bias": config.BASE_BIAS, "noise_sd": config.NOISE_SD},
        "model_hyperparameters": model_hyperparameters(fitted[selected]),
        "files": {"best_model": config.TRACK_B_MODEL_FILE},
        "library_versions": library_versions(),
        "training_seconds": round(elapsed, 1),
    })
    log(f"[Track B] finished in {elapsed:.0f}s. Selected: {selected}")
    return {"selected": selected, "results": results, "elapsed": elapsed}


# =========================================================================== #
# 5. Human-readable report (built only from the saved files = real results)
# =========================================================================== #
def _md_table(df, columns, headers):
    lines = ["| " + " | ".join(headers) + " |", "|" + "|".join(["---"] * len(headers)) + "|"]
    for _, row in df.iterrows():
        cells = []
        for c in columns:
            v = row[c]
            cells.append(("**yes**" if v else "") if c == "selected" else (f"{v:.4f}" if isinstance(v, float) and c != "train_seconds" else str(v)))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def write_training_report(models_dir=None, reports_dir=None):
    """Create reports/training_report.md from the saved JSON/CSV files (no hand-typed numbers)."""
    models_dir, reports_dir = Path(models_dir or config.get_models_dir()), Path(reports_dir or config.get_reports_dir())
    cols = ["model", "selected", "threshold", "val_pr_auc", "val_precision", "val_recall", "val_f1",
            "test_pr_auc", "test_precision", "test_recall", "test_f1", "train_seconds"]
    heads = ["Model", "Selected", "Threshold", "Val PR-AUC", "Val Prec", "Val Recall", "Val F1",
             "Test PR-AUC", "Test Prec", "Test Recall", "Test F1", "Train s"]
    out = ["# Training and Evaluation Report", "",
           "All numbers below are read from the files saved by `python -m src.train_model`. "
           "Models are chosen on **validation PR-AUC**; thresholds maximise **validation F1**; "
           "test results are for final reporting only. Accuracy is deliberately not reported.", ""]

    for track, meta_file, cmp_file, metrics_file, title in (
            ("A", config.TRACK_A_METADATA_FILE, config.TRACK_A_COMPARISON_FILE, config.TRACK_A_METRICS_FILE,
             "Track A - European credit-card data (V1-V28)"),
            ("B", config.TRACK_B_METADATA_FILE, config.TRACK_B_COMPARISON_FILE, config.TRACK_B_METRICS_FILE,
             "Track B - synthetic behavioural data")):
        meta_path = models_dir / meta_file
        needed = [meta_path, reports_dir / cmp_file, reports_dir / metrics_file]
        if not all(path.exists() for path in needed):      # a track that is missing any result file is "not trained yet"
            out += [f"## {title}", "", "_Not trained yet._", ""]
            continue
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        table = pd.read_csv(reports_dir / cmp_file)
        metrics = json.loads((reports_dir / metrics_file).read_text(encoding="utf-8"))
        out += [f"## {title}", ""]
        if meta["data_source"] == config.DATA_SOURCE_FALLBACK:
            out += ["> **WARNING: SYNTHETIC FALLBACK DATA. These results are NOT from the Kaggle dataset.**", ""]
        if meta.get("fast_mode"):
            out += ["> **FAST MODE run (reduced data / trees). Not the final training run.**", ""]
        out += [f"- Data source: `{meta['data_source']}` - {meta['data_note']}",
                f"- Trained: {meta['training_date']}  (total {meta['training_seconds']} s)",
                "- Split rows (fraud rate): " + "; ".join(
                    f"{k} {v['rows']} ({v['fraud_rate']:.3%})" for k, v in meta["splits"].items()), "",
                f"**Selected model: {meta['selected_model']}** - highest validation PR-AUC. "
                f"Threshold {meta['threshold']:.4f} (maximum validation F1).", "",
                _md_table(table, cols, heads), ""]
        sel = metrics["models"][meta["selected_model"]]
        for part in ("validation", "test"):
            cm = sel[part]["confusion_matrix"]
            out.append(f"- Selected model, {part} confusion matrix: TN={cm['tn']}, FP={cm['fp']}, "
                       f"FN={cm['fn']}, TP={cm['tp']}")
        out.append("")
        if track == "A":
            t = meta["tuning"]
            out += ["**Random Forest tuning:** RandomizedSearchCV, "
                    f"{t['n_iter']} iterations, {t['cv_folds']}-fold stratified CV, scoring average_precision. "
                    f"To save memory the search used a training subsample of {t['tuning_rows']} rows "
                    f"(all {t['tuning_fraud_rows']} training fraud rows + a sample of normal rows); the best "
                    f"parameters {t['best_params']} (CV PR-AUC {t['cv_best_pr_auc']:.4f}) were then refitted "
                    "on the full training set.", "",
                    f"**SMOTE:** sampling_strategy={meta['smote']['sampling_strategy']}, "
                    f"k_neighbors={meta['smote']['k_neighbors']}, applied only to training data inside the pipeline.", ""]

    uns_path = reports_dir / config.UNSUPERVISED_FILE
    if uns_path.exists():
        uns = json.loads(uns_path.read_text(encoding="utf-8"))
        out += ["## Unsupervised learning (Track A)", "", "### Isolation Forest", ""]
        iso = uns["isolation_forest"]
        out += ["| Split | PR-AUC | Precision | Recall | F1 |", "|---|---|---|---|---|"]
        for part in ("validation", "test"):
            m = iso[part]
            out.append(f"| {part} | {m['pr_auc']:.4f} | {m['precision']:.4f} | {m['recall']:.4f} | {m['f1']:.4f} |")
        out += ["", f"Threshold {iso['threshold']:.4f} chosen on validation (max F1). Fitted without labels.", "",
                "### K-Means", "", "| k | Inertia | Silhouette |", "|---|---|---|"]
        for r in uns["kmeans"]["per_k"]:
            out.append(f"| {r['k']} | {r['inertia']:.1f} | {r['silhouette']:.4f} |")
        km = uns["kmeans"]
        out += ["", f"Chosen k = {km['chosen_k']}. {km['reason']}",
                f"Silhouette computed on {km['silhouette_sample_rows']} rows; fitted on {km['fit_rows']} training rows.", "",
                "| Cluster | Rows | Frauds | Fraud rate |", "|---|---|---|---|"]
        for c in km["cluster_fraud_rates"]:
            out.append(f"| {c['cluster']} | {c['rows']} | {c['fraud']} | {c['fraud_rate']:.4%} |")
        out += ["", f"Overall training fraud rate: {km['overall_train_fraud_rate']:.4%}. {km['note']}", ""]

    out += ["## Limitations", "",
            "- The Random Forest search used a training subsample (see above), not the full training set.",
            "- Track B data is synthetic with noisy labels; its scores show the pipeline works, not real-world performance.",
            "- Thresholds and scores come from one fixed split and seed; no confidence intervals were computed.",
            "- With very few fraud rows in the validation/test sets, metrics such as recall move a lot with a single transaction.", ""]
    path = reports_dir / config.TRAINING_REPORT_FILE
    reports_dir.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(out), encoding="utf-8")
    return path


# =========================================================================== #
# 6. Command line
# =========================================================================== #
def main(argv=None):
    parser = argparse.ArgumentParser(description="Train fraud-detection models (Phase 3).")
    parser.add_argument("--track", choices=["A", "B", "all"], required=True)
    parser.add_argument("--fast", action="store_true", help="smaller data and fewer iterations (quick test)")
    args = parser.parse_args(argv)

    start = time.time()
    if args.track in ("A", "all"):
        run_track_a(fast=args.fast)
    if args.track in ("B", "all"):
        run_track_b(fast=args.fast)
    report = write_training_report()
    log(f"Report written: {report}")
    log(f"Total runtime: {time.time() - start:.0f}s")


if __name__ == "__main__":
    main()
