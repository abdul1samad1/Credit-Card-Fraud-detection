"""Preprocessing pipelines for both tracks.

Only the UNFITTED pipelines are built here. They must be fitted on the
TRAINING split only (Phase 3), then reused to transform validation/test data.
Columns that are not listed (for example the hidden label) are dropped by the
ColumnTransformer, so they can never reach a model.
"""
import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

from src import config


def build_track_a_preprocessor():
    """Track A: StandardScaler on Time and Amount; V1..V28 pass through unchanged
    (they are already PCA-scaled)."""
    return ColumnTransformer(
        transformers=[
            ("scale_time_amount", StandardScaler(), config.TRACK_A_SCALED_COLUMNS),
            ("pass_v_features", "passthrough", config.V_COLUMNS),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )


def _log1p_then_scale():
    """log1p squeezes long right tails (big amounts), then StandardScaler centres the result."""
    return Pipeline([
        ("log1p", FunctionTransformer(np.log1p, feature_names_out="one-to-one")),
        ("scale", StandardScaler()),
    ])


def build_track_b_preprocessor():
    """Track B: log1p + StandardScaler for amount and for frequency (both are skewed
    non-negative numbers); one-hot encoding for the categorical columns.
    Unknown categories become all-zeros instead of crashing (handle_unknown='ignore')."""
    one_hot = OneHotEncoder(
        categories=[config.CATEGORY_VALUES[c] for c in config.CATEGORICAL_COLS],
        handle_unknown="ignore",
        sparse_output=False,
    )
    return ColumnTransformer(
        transformers=[
            ("amount", _log1p_then_scale(), [config.AMOUNT_COL]),
            ("frequency", _log1p_then_scale(), [config.FREQ_COL]),
            ("categorical", one_hot, config.CATEGORICAL_COLS),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )
