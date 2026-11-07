"""Central configuration: every path, seed, column list and generation parameter lives here.

Keeping constants in ONE file means that the data generator, the preprocessing
pipelines, the trainer and the UI all agree on the same names and values.
"""
import os
from pathlib import Path

# --------------------------------------------------------------------------- #
# Paths
# --------------------------------------------------------------------------- #
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
MODELS_DIR = PROJECT_ROOT / "models"
REPORTS_DIR = PROJECT_ROOT / "reports"

KAGGLE_CSV_PATH = DATA_DIR / "creditcard.csv"          # real file, downloaded by the user


def get_models_dir():
    """Folder with the saved models. FRAUD_MODELS_DIR overrides models/ (read on every call,
    so tests can point to an empty folder to check the 'model missing' behaviour)."""
    return Path(os.environ.get("FRAUD_MODELS_DIR") or MODELS_DIR)


def get_sim_seed():
    """Optional fixed seed for the app's simulator (environment variable FRAUD_SIM_SEED).

    None (default) = a different random stream every run. Tests set it so that results are repeatable.
    """
    value = os.environ.get("FRAUD_SIM_SEED")
    return int(value) if value not in (None, "") else None


def get_reports_dir():
    """Folder with saved metrics/reports. FRAUD_REPORTS_DIR overrides reports/ (used by tests)."""
    return Path(os.environ.get("FRAUD_REPORTS_DIR") or REPORTS_DIR)


# SQLite file (Phase 4). The FRAUD_DB_PATH environment variable overrides this default;
# database.py reads the variable every time it connects (so tests can use a temporary file).
DEFAULT_DB_PATH = DATA_DIR / "transactions.db"

# --------------------------------------------------------------------------- #
# General
# --------------------------------------------------------------------------- #
RANDOM_STATE = 42                      # one fixed seed => reproducible results

DATA_SOURCE_REAL = "KAGGLE_REAL"
DATA_SOURCE_FALLBACK = "SYNTHETIC_FALLBACK"
DATA_SOURCE_TRACK_B = "SYNTHETIC_BEHAVIOURAL"

# =========================================================================== #
# TRACK A  (European credit-card dataset: Time, Amount, V1..V28, Class)
# =========================================================================== #
V_COLUMNS = [f"V{i}" for i in range(1, 29)]          # anonymised PCA features
TRACK_A_SCALED_COLUMNS = ["Time", "Amount"]          # these two get StandardScaler
TRACK_A_FEATURES = TRACK_A_SCALED_COLUMNS + V_COLUMNS
TRACK_A_TARGET = "Class"                             # 0 = normal, 1 = fraud
TRACK_A_REQUIRED_COLUMNS = TRACK_A_FEATURES + [TRACK_A_TARGET]

# Settings of the clearly-labelled synthetic fallback (used only if the CSV is missing)
FALLBACK_N_SAMPLES = 40_000
FALLBACK_N_FEATURES = 28
FALLBACK_N_INFORMATIVE = 12
FALLBACK_N_REDUNDANT = 4
FALLBACK_N_CLUSTERS_PER_CLASS = 1
FALLBACK_CLASS_SEP = 1.2
FALLBACK_FLIP_Y = 0
FALLBACK_FRAUD_RATE = 0.005                          # about 0.5 percent fraud
FALLBACK_TIME_MAX_SECONDS = 172_800                  # 2 days, like the real dataset
FALLBACK_AMOUNT_LOG_MEAN = 3.0                       # log-normal Amount: median ~ 20
FALLBACK_AMOUNT_LOG_SIGMA = 1.4
FALLBACK_AMOUNT_MAX = 25_000.0

# =========================================================================== #
# TRACK B  (synthetic behavioural dataset)
# =========================================================================== #
# --- column names ---------------------------------------------------------- #
AMOUNT_COL = "amount"
FREQ_COL = "txn_frequency"                  # transactions made in the last hour
CATEGORICAL_COLS = ["otp_status", "device_status", "time_context", "location_context"]

# The ONLY columns a Track B model may see.
TRACK_B_FEATURES = [AMOUNT_COL] + CATEGORICAL_COLS + [FREQ_COL]

# Hidden ground truth. It is NEVER part of TRACK_B_FEATURES.
HIDDEN_LABEL_COL = "is_fraud_synthetic"
# Helper columns that may exist for debugging (only if asked); also never features.
INTERNAL_COLS = ["risk_logit", "fraud_probability"]
DATA_SOURCE_COL = "data_source"             # marks every Track B row as synthetic

# --- category values ------------------------------------------------------- #
CATEGORY_VALUES = {
    "otp_status": ["verified", "not_verified", "not_required"],
    "device_status": ["known", "new", "unusual"],
    "time_context": ["day", "evening", "night"],           # night = 00:00-05:59
    "location_context": ["usual", "new_city", "foreign"],
}

# --- feature distributions for NORMAL-looking transactions ---------------- #
# Probabilities in the same order as CATEGORY_VALUES.
NORMAL_PROFILE = {
    "otp_status": [0.80, 0.15, 0.05],
    "device_status": [0.85, 0.12, 0.03],
    "time_context": [0.55, 0.30, 0.15],
    "location_context": [0.88, 0.09, 0.03],
    "amount_log_mean": 4.0,        # log-normal: median amount ~ 55
    "amount_log_sigma": 1.0,
    "freq_poisson_lambda": 1.2,
}
# Distributions for SUSPICIOUS-looking transactions (new device, foreign, night ...).
SUSPICIOUS_PROFILE = {
    "otp_status": [0.35, 0.55, 0.10],
    "device_status": [0.20, 0.50, 0.30],
    "time_context": [0.15, 0.25, 0.60],
    "location_context": [0.20, 0.40, 0.40],
    "amount_log_mean": 5.0,
    "amount_log_sigma": 1.0,
    "freq_poisson_lambda": 4.0,
}
AMOUNT_MIN = 1.0
AMOUNT_MAX = 50_000.0
FREQ_MAX = 15                               # cap on transactions per hour

# --- noisy logistic label model ------------------------------------------- #
# logit = BASE_BIAS + amount term + category weights + frequency term
#         + interaction terms + Gaussian noise
# probability = sigmoid(logit); label ~ Bernoulli(probability)
BASE_BIAS = -5.1             # chosen so the default data has about 6-7 % fraud
NOISE_SD = 0.5                # random noise added to every row's logit

AMOUNT_WEIGHT = 0.6           # per standard deviation of log(amount) above the normal mean
FREQ_WEIGHT = 0.35            # per transaction above FREQ_FREE_LIMIT in the last hour
FREQ_FREE_LIMIT = 3

# Weight added to the logit for each category value (positive = riskier).
# OTP "verified" is NEGATIVE (lowers risk) but never so negative that fraud is
# impossible: other factors can still push the logit up.
RISK_WEIGHTS = {
    "otp_status": {"verified": -0.8, "not_verified": 1.5, "not_required": 0.5},
    "device_status": {"known": 0.0, "new": 1.0, "unusual": 1.8},
    "time_context": {"day": 0.0, "evening": 0.2, "night": 0.8},
    "location_context": {"usual": 0.0, "new_city": 0.9, "foreign": 1.6},
}

# Thresholds used by the interaction terms
HIGH_AMOUNT = 300.0           # roughly the 95th percentile of normal amounts
HIGH_FREQUENCY = 5            # 5 or more transactions in the last hour

# Extra logit added when two risky conditions happen TOGETHER.
INTERACTION_WEIGHTS = {
    "unfamiliar_device_and_unusual_location": 0.8,   # device != known AND location != usual
    "otp_not_verified_and_high_amount": 1.0,         # otp == not_verified AND amount >= HIGH_AMOUNT
    "high_frequency_and_unusual_time": 0.8,          # frequency >= HIGH_FREQUENCY AND night
}

# --- generation defaults --------------------------------------------------- #
TRACK_B_N_SAMPLES = 20_000
# Share of rows drawn from the SUSPICIOUS profile instead of the normal one (0 to 1).
DEFAULT_SUSPICIOUS_BOOST = 0.10
# Allowed range for the default dataset's fraud rate (used by tests and checks).
TRACK_B_FRAUD_RATE_RANGE = (0.05, 0.08)

# --- credit limit (rule-based, NOT a model feature) ------------------------ #
# The simulator draws each transaction's available credit from a log-normal distribution.
# Median ~ e^7.0 = 1,100 with a wide spread (sigma 1.3) and a floor of 100, which makes
# about 3-5 % of simulated transactions LIMIT EXCEEDED (measured in the tests).
CREDIT_LIMIT_LOG_MEAN = 7.0
CREDIT_LIMIT_LOG_SIGMA = 1.3
CREDIT_LIMIT_MIN = 100.0
SIM_LIMIT_EXCEEDED_RATE_RANGE = (0.03, 0.05)   # expected share of LIMIT EXCEEDED rows (used by tests)

# =========================================================================== #
# TRAINING (Phase 3)
# =========================================================================== #
TRAIN_FRAC, VAL_FRAC, TEST_FRAC = 0.6, 0.2, 0.2     # stratified 60/20/20 split

# --- output file names ------------------------------------------------------ #
TRACK_A_MODEL_FILE = "track_a_best_model.joblib"
TRACK_B_MODEL_FILE = "track_b_best_model.joblib"
ISOLATION_FOREST_FILE = "track_a_isolation_forest.joblib"
KMEANS_FILE = "track_a_kmeans.joblib"
TRACK_A_METADATA_FILE = "track_a_metadata.json"
TRACK_B_METADATA_FILE = "track_b_metadata.json"
TRACK_A_METRICS_FILE = "metrics_track_a.json"
TRACK_B_METRICS_FILE = "metrics_track_b.json"
TRACK_A_COMPARISON_FILE = "model_comparison_track_a.csv"
TRACK_B_COMPARISON_FILE = "model_comparison_track_b.csv"
UNSUPERVISED_FILE = "unsupervised_results.json"
TRAINING_REPORT_FILE = "training_report.md"
HOLDOUT_SAMPLE_FILE = "track_a_holdout_sample.csv"

# --- shared ------------------------------------------------------------------ #
PR_CURVE_MAX_POINTS = 200          # PR curves are downsampled to this many points
N_JOBS = 2                         # CPU cores used by forests (kept low for 4 GB laptops)

# SMOTE (Track A only). Applied inside the pipeline, so only to training data.
SMOTE_SAMPLING_STRATEGY = 0.2      # minority becomes 20 % of the majority count
SMOTE_K_NEIGHBORS = 5

# --- Track A model settings --------------------------------------------------- #
# "full" = normal run, "fast" = quick test run (smaller data, fewer trees/iterations).
TRACK_A_SETTINGS = {
    "full": {
        "sample_rows": None,               # use all rows
        "lr_max_iter": 1000,
        "rf_params": {"n_estimators": 100, "max_depth": 12, "min_samples_leaf": 2},
        "tuning_normal_rows": 30_000,      # tune on all training frauds + this many normals
        "tuning_n_iter": 8,
        "tuning_grid": {
            "model__n_estimators": [100, 150, 200],
            "model__max_depth": [8, 12, 16, None],
            "model__min_samples_leaf": [1, 2, 5],
            "model__max_features": ["sqrt", 0.3],
        },
        "iso_n_estimators": 100,
        "kmeans_fit_rows": 50_000,
        "kmeans_k_values": list(range(2, 9)),
        "silhouette_rows": 5_000,
        "holdout_rows": 200,
    },
    "fast": {
        "sample_rows": 15_000,
        "lr_max_iter": 300,
        "rf_params": {"n_estimators": 30, "max_depth": 8, "min_samples_leaf": 2},
        "tuning_normal_rows": 4_000,
        "tuning_n_iter": 2,
        "tuning_grid": {
            "model__n_estimators": [20, 40],
            "model__max_depth": [6, 10, None],
            "model__min_samples_leaf": [1, 2],
            "model__max_features": ["sqrt", 0.3],
        },
        "iso_n_estimators": 50,
        "kmeans_fit_rows": 5_000,
        "kmeans_k_values": [2, 3, 4],
        "silhouette_rows": 2_000,
        "holdout_rows": 60,
    },
}
HOLDOUT_FRAUD_SHARE = 0.25         # up to 25 % of the hold-out sample are fraud rows

# --- Track B model settings --------------------------------------------------- #
TRACK_B_SETTINGS = {
    "full": {
        "n_samples": TRACK_B_N_SAMPLES,
        "lr_max_iter": 1000,
        "rf_params": {"n_estimators": 150, "max_depth": 10, "min_samples_leaf": 3},
        "gb_params": {"n_estimators": 150, "learning_rate": 0.1, "max_depth": 3},
    },
    "fast": {
        "n_samples": 4_000,
        "lr_max_iter": 300,
        "rf_params": {"n_estimators": 30, "max_depth": 8, "min_samples_leaf": 3},
        "gb_params": {"n_estimators": 30, "learning_rate": 0.1, "max_depth": 3},
    },
}

# =========================================================================== #
# BACKEND (Phase 4)
# =========================================================================== #
LABEL_SAFE = "SAFE"
LABEL_HIGH_RISK = "HIGH RISK"
LIMIT_EXCEEDED = "LIMIT EXCEEDED"
LIMIT_WITHIN = "WITHIN LIMIT"
SOURCE_MANUAL = "manual"
SOURCE_SIMULATION = "simulation"

# Explanations: each feature is replaced by its "lowest-risk / typical" value and the
# transaction is re-scored. The features whose replacement lowers the probability
# most are reported.
EXPLAIN_BASELINES = {
    "amount": 54.6,                  # about e^4.0, the median normal amount
    "otp_status": "verified",
    "device_status": "known",
    "time_context": "day",
    "location_context": "usual",
    "txn_frequency": 1,
}
EXPLAIN_TOP_N = 3
EXPLAIN_MIN_DROP = 0.01              # ignore drops smaller than 1 percentage point

# Simulator
SIM_SPEEDS = (1, 2, 5)               # transactions per second
SIM_MAX_PER_TICK = 20                # flood protection after a long gap
DEFAULT_SIM_SUSPICIOUS_SHARE = 0.15  # share of simulated rows drawn from the suspicious profile

# =========================================================================== #
# USER INTERFACE (Phase 5)  - colours approved in docs/OPEN_DECISIONS.md (E1)
# =========================================================================== #
THEME = {
    "background": "#0B1220",
    "secondary_background": "#111B2E",
    "text": "#E6EDF7",
    "primary": "#2DD4BF",
    "safe": "#22C55E",
    "danger": "#EF4444",
    "warning": "#F59E0B",
    "neutral": "#94A3B8",
}
APP_TITLE = "Fraud Detection & Transaction Monitoring"
DISCLAIMER = ("ACADEMIC PROTOTYPE - NOT REAL BANK TRANSACTIONS. All data shown is synthetic or from a public "
              "research dataset. No real bank, payment or customer account is connected.")

# =========================================================================== #
# PAGES (Phase 6)
# =========================================================================== #
# Manual-testing presets (docs/OPEN_DECISIONS.md, E4). Each fills the whole form.
MANUAL_PRESETS = {
    "Normal purchase": dict(amount=45.0, available_limit=3000.0, otp_status="verified", device_status="known",
                            time_context="day", location_context="usual", txn_frequency=1),
    "Limit exceeded": dict(amount=1500.0, available_limit=800.0, otp_status="verified", device_status="known",
                           time_context="day", location_context="usual", txn_frequency=1),
    "OTP verified but suspicious": dict(amount=900.0, available_limit=5000.0, otp_status="verified",
                                        device_status="new", time_context="night", location_context="foreign",
                                        txn_frequency=4),
    "OTP not verified": dict(amount=1500.0, available_limit=5000.0, otp_status="not_verified",
                             device_status="known", time_context="day", location_context="usual", txn_frequency=1),
    "Unusual device": dict(amount=900.0, available_limit=5000.0, otp_status="verified", device_status="unusual",
                           time_context="day", location_context="new_city", txn_frequency=3),
    "Unusual time": dict(amount=800.0, available_limit=5000.0, otp_status="verified", device_status="known",
                         time_context="night", location_context="usual", txn_frequency=6),
    "High frequency": dict(amount=800.0, available_limit=5000.0, otp_status="verified", device_status="known",
                           time_context="day", location_context="usual", txn_frequency=12),
}

# One line per preset, shown in the UI, saying which factors it combines (so the names are honest).
MANUAL_PRESET_DESCRIPTIONS = {
    "Normal purchase": "Small amount + verified OTP + known device + daytime + usual location.",
    "Limit exceeded": "Amount 1,500 above the available credit of 800; everything else normal.",
    "OTP verified but suspicious": "Verified OTP + new device + foreign location + late night + large amount.",
    "OTP not verified": "OTP not verified + large amount (1,500); everything else normal.",
    "Unusual device": "Unusual device + new city + large amount + 3 transactions in the last hour.",
    "Unusual time": "Late night + 6 transactions in the last hour + larger amount (800).",
    "High frequency": "12 transactions in the last hour + larger amount (800); everything else normal.",
}
