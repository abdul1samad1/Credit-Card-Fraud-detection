"""Input validation and the credit-limit rule (no Streamlit, no ML here).

validate_transaction() cleans a raw transaction and returns
    cleaned_values : the cleaned numbers/text (what the model will receive)
    errors         : problems that BLOCK prediction
    warnings       : unusual-but-possible inputs that do NOT block prediction

check_credit_limit() is a plain rule. It is NOT a model feature and it never
changes the AI prediction.
"""
import json
import math
from dataclasses import dataclass, field
from datetime import datetime
from functools import lru_cache

from src import config

CATEGORICAL_FIELDS = config.CATEGORICAL_COLS          # otp_status, device_status, ...


@dataclass
class ValidationResult:
    cleaned_values: dict = field(default_factory=dict)
    errors: list = field(default_factory=list)
    warnings: list = field(default_factory=list)

    @property
    def is_valid(self):
        """True when there are no errors (warnings are allowed)."""
        return not self.errors

    def to_dict(self):
        return {"cleaned_values": self.cleaned_values, "errors": self.errors,
                "warnings": self.warnings, "is_valid": self.is_valid}


# --------------------------------------------------------------------------- #
# Credit-limit rule
# --------------------------------------------------------------------------- #
def check_credit_limit(amount, available_limit):
    """'LIMIT EXCEEDED' if amount is above the available credit, else 'WITHIN LIMIT'.

    Pure rule: an amount equal to the limit is still within the limit.
    """
    return config.LIMIT_EXCEEDED if float(amount) > float(available_limit) else config.LIMIT_WITHIN


# --------------------------------------------------------------------------- #
# Training ranges (saved by train_model.py in the Track B metadata)
# --------------------------------------------------------------------------- #
@lru_cache(maxsize=4)
def _read_ranges(path):
    try:
        with open(path, encoding="utf-8") as f:
            return json.load(f).get("training_ranges") or {}
    except (OSError, ValueError):
        return {}


def load_training_ranges(models_dir=None):
    """Amount / frequency ranges of the Track B training data ({} if not available)."""
    path = (models_dir or config.get_models_dir()) / config.TRACK_B_METADATA_FILE
    return _read_ranges(str(path))


# --------------------------------------------------------------------------- #
# Small helpers
# --------------------------------------------------------------------------- #
def _is_missing(value):
    return value is None or (isinstance(value, str) and value.strip() == "")


def _to_number(value):
    """Convert to float. Returns (number, problem) where problem is None or a short reason."""
    if isinstance(value, bool):
        return None, "must be a number"
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None, "must be a number"
    if math.isnan(number) or math.isinf(number):
        return None, "must be a finite number (not NaN or infinity)"
    return number, None


def _parse_timestamp(value):
    if isinstance(value, datetime):
        return value
    if isinstance(value, str):
        try:
            return datetime.fromisoformat(value.strip())
        except ValueError:
            return None
    return None


# --------------------------------------------------------------------------- #
# Main function
# --------------------------------------------------------------------------- #
def validate_transaction(raw, training_ranges=None):
    """Validate and clean one raw transaction (a dict).

    Expected keys: amount, available_limit, otp_status, device_status, time_context,
    location_context, txn_frequency, and optionally timestamp.
    training_ranges: dict from the Track B metadata; None = load it from disk,
                     {} = skip the distribution warnings.
    """
    result = ValidationResult()
    errors, warnings, cleaned = result.errors, result.warnings, result.cleaned_values
    if not isinstance(raw, dict):
        errors.append("Transaction must be a dictionary of values.")
        return result
    if training_ranges is None:
        training_ranges = load_training_ranges()

    # --- amount ------------------------------------------------------------
    amount = None
    if _is_missing(raw.get("amount")):
        errors.append("Amount is missing.")
    else:
        amount, problem = _to_number(raw["amount"])
        if problem:
            errors.append(f"Amount {problem}.")
            amount = None
        elif amount <= 0:
            errors.append("Amount must be greater than zero (negative or zero amounts are not allowed).")
            amount = None
    if amount is not None:
        cleaned["amount"] = round(amount, 2)

    # --- available credit limit ---------------------------------------------
    if _is_missing(raw.get("available_limit")):
        errors.append("Available credit limit is missing.")
    else:
        limit, problem = _to_number(raw["available_limit"])
        if problem:
            errors.append(f"Available credit limit {problem}.")
        elif limit <= 0:
            errors.append("Available credit limit must be greater than zero.")
        else:
            cleaned["available_limit"] = round(limit, 2)

    # --- categorical fields -----------------------------------------------------
    for name in CATEGORICAL_FIELDS:
        value = raw.get(name)
        allowed = config.CATEGORY_VALUES[name]
        if _is_missing(value):
            errors.append(f"{name} is missing (choose one of: {', '.join(allowed)}).")
        elif not isinstance(value, str):
            errors.append(f"{name} must be text, one of: {', '.join(allowed)}.")
        else:
            text = value.strip().lower().replace(" ", "_").replace("-", "_")
            if text in allowed:
                cleaned[name] = text
            else:
                errors.append(f"{name} '{value}' is not valid (allowed: {', '.join(allowed)}).")

    # --- frequency --------------------------------------------------------------
    frequency = None
    if _is_missing(raw.get(config.FREQ_COL)):
        errors.append("Transaction frequency is missing.")
    else:
        number, problem = _to_number(raw[config.FREQ_COL])
        if problem:
            errors.append(f"Transaction frequency {problem}.")
        elif number < 0:
            errors.append("Transaction frequency cannot be negative.")
        elif number != int(number):
            errors.append("Transaction frequency must be a whole number.")
        else:
            frequency = int(number)
            cleaned[config.FREQ_COL] = frequency

    # --- optional timestamp -------------------------------------------------------
    if not _is_missing(raw.get("timestamp")):
        parsed = _parse_timestamp(raw["timestamp"])
        if parsed is None:
            errors.append("Timestamp is not valid (use a format like 2025-01-31 14:30:00).")
        else:
            cleaned["timestamp"] = parsed.isoformat(timespec="seconds")

    # --- warnings (never block prediction) -------------------------------------------
    if amount is not None and training_ranges:
        r = training_ranges.get(config.AMOUNT_COL)
        if r:
            if amount > r["p99"]:
                warnings.append(f"Unusually large amount: {amount:,.2f} is above the 99th percentile "
                                f"of the training data ({r['p99']:,.2f}).")
            if amount < r["min"] or amount > r["max"]:
                warnings.append(f"Amount {amount:,.2f} is outside the range seen in training "
                                f"({r['min']:,.2f} to {r['max']:,.2f}); the prediction may be less reliable.")
    if frequency is not None and training_ranges:
        r = training_ranges.get(config.FREQ_COL)
        if r and (frequency < r["min"] or frequency > r["max"]):
            warnings.append(f"Transaction frequency {frequency} is outside the range seen in training "
                            f"({r['min']:.0f} to {r['max']:.0f}); the prediction may be less reliable.")
    return result
