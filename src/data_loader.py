"""Track A data loading.

Loads the real Kaggle European credit-card file (data/creditcard.csv) when it
exists. If the file is missing, a clearly labelled SYNTHETIC FALLBACK with the
same columns is generated so the rest of the project can still run.

Every call returns (dataframe, metadata). The metadata field ``data_source`` is
"KAGGLE_REAL" only for the genuine file and "SYNTHETIC_FALLBACK" otherwise.
"""
import logging
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.datasets import make_classification

from src import config

logger = logging.getLogger(__name__)


class DataLoadError(Exception):
    """Raised when the dataset file exists but is not usable."""


def _build_metadata(df, source, path, rows_dropped, note):
    n_fraud = int((df[config.TRACK_A_TARGET] == 1).sum())
    return {
        "data_source": source,
        "is_real_data": source == config.DATA_SOURCE_REAL,
        "path": str(path) if path is not None else None,
        "n_rows": int(len(df)),
        "n_fraud": n_fraud,
        "fraud_rate": n_fraud / len(df) if len(df) else 0.0,
        "rows_dropped_missing": int(rows_dropped),
        "note": note,
    }


def load_kaggle_csv(path=None):
    """Read and validate the real Kaggle file. Raises DataLoadError if it is invalid.

    Checks: required columns, numeric dtypes, missing values, Class in {0, 1}.
    Numeric columns are stored as float32 to save memory (4 GB laptops).
    """
    path = Path(path) if path is not None else config.KAGGLE_CSV_PATH

    # 1. Required columns (read only the header first - cheap).
    header = pd.read_csv(path, nrows=0).columns
    missing_cols = [c for c in config.TRACK_A_REQUIRED_COLUMNS if c not in header]
    if missing_cols:
        raise DataLoadError(f"{path.name} is missing required columns: {missing_cols}")

    # 2. Read only the needed columns as float32 (Class is read as float32 so
    #    that missing values do not break the read; it becomes int8 below).
    dtypes = {c: "float32" for c in config.TRACK_A_REQUIRED_COLUMNS}
    try:
        df = pd.read_csv(path, usecols=config.TRACK_A_REQUIRED_COLUMNS, dtype=dtypes)
    except (ValueError, TypeError) as exc:
        raise DataLoadError(f"{path.name} has non-numeric values in a numeric column: {exc}") from exc
    df = df[config.TRACK_A_REQUIRED_COLUMNS]          # fixed column order

    # 3. Missing values: rows with any missing value or infinity cannot be used
    #    by the models, so they are dropped (and counted in the metadata).
    values = df.to_numpy()
    bad_rows = ~np.isfinite(values).all(axis=1)
    rows_dropped = int(bad_rows.sum())
    if rows_dropped:
        logger.warning("Dropping %d row(s) with missing/infinite values.", rows_dropped)
        df = df.loc[~bad_rows].reset_index(drop=True)
    if df.empty:
        raise DataLoadError(f"{path.name} has no usable rows.")

    # 4. Class must be exactly 0 or 1.
    bad_labels = ~df[config.TRACK_A_TARGET].isin([0, 1])
    if bad_labels.any():
        raise DataLoadError("Column 'Class' must contain only 0 and 1.")
    df[config.TRACK_A_TARGET] = df[config.TRACK_A_TARGET].astype("int8")

    note = "Real Kaggle 'Credit Card Fraud Detection' file (mlg-ulb)."
    return df, _build_metadata(df, config.DATA_SOURCE_REAL, path, rows_dropped, note)


def generate_synthetic_fallback(seed=config.RANDOM_STATE):
    """Create the SYNTHETIC FALLBACK (not Kaggle data) with the same columns as Track A.

    Built with sklearn.make_classification, so every number in it is artificial.
    """
    X, y = make_classification(
        n_samples=config.FALLBACK_N_SAMPLES,
        n_features=config.FALLBACK_N_FEATURES,
        n_informative=config.FALLBACK_N_INFORMATIVE,
        n_redundant=config.FALLBACK_N_REDUNDANT,
        n_clusters_per_class=config.FALLBACK_N_CLUSTERS_PER_CLASS,
        class_sep=config.FALLBACK_CLASS_SEP,
        flip_y=config.FALLBACK_FLIP_Y,
        weights=[1 - config.FALLBACK_FRAUD_RATE, config.FALLBACK_FRAUD_RATE],
        random_state=seed,
    )
    rng = np.random.default_rng(seed)
    df = pd.DataFrame(X.astype("float32"), columns=config.V_COLUMNS)

    # Time: seconds from 0 to 172,800, sorted like a real transaction log.
    df.insert(0, "Time", np.sort(rng.uniform(0, config.FALLBACK_TIME_MAX_SECONDS, len(df))).astype("float32"))
    # Amount: log-normal (many small values, a few large ones).
    amount = rng.lognormal(config.FALLBACK_AMOUNT_LOG_MEAN, config.FALLBACK_AMOUNT_LOG_SIGMA, len(df))
    df.insert(1, "Amount", np.clip(amount, 0.01, config.FALLBACK_AMOUNT_MAX).round(2).astype("float32"))
    df[config.TRACK_A_TARGET] = y.astype("int8")
    df = df[config.TRACK_A_REQUIRED_COLUMNS]

    note = ("SYNTHETIC FALLBACK generated with sklearn make_classification. "
            "This is artificial demo data and is NOT the Kaggle dataset.")
    return df, _build_metadata(df, config.DATA_SOURCE_FALLBACK, None, 0, note)


def load_track_a(path=None, allow_fallback=True):
    """Main entry point for Track A data.

    - File exists  -> validated real data (data_source = KAGGLE_REAL).
    - File missing -> labelled synthetic fallback (data_source = SYNTHETIC_FALLBACK).
    An existing but invalid file is never silently replaced: DataLoadError is raised.
    """
    path = Path(path) if path is not None else config.KAGGLE_CSV_PATH
    if path.exists():
        return load_kaggle_csv(path)
    if not allow_fallback:
        raise FileNotFoundError(f"Dataset file not found: {path}")
    logger.warning("%s not found. Using the SYNTHETIC FALLBACK (demo data, not Kaggle data).", path)
    return generate_synthetic_fallback()


if __name__ == "__main__":
    data, meta = load_track_a()
    print("Track A summary")
    for key, value in meta.items():
        print(f"  {key}: {value}")
    print(f"  columns: {len(data.columns)}  memory: {data.memory_usage(deep=True).sum() / 1e6:.1f} MB")
