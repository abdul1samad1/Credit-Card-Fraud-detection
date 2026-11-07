"""Tests for src/validation.py (input checks and the credit-limit rule)."""
import pytest

from src import config
from src.validation import check_credit_limit, load_training_ranges, validate_transaction

RANGES = {"amount": {"min": 1.0, "max": 5000.0, "p01": 5.0, "p99": 700.0},
          "txn_frequency": {"min": 0.0, "max": 12.0, "p01": 0.0, "p99": 7.0}}


def good(**changes):
    raw = {"amount": 120.5, "available_limit": 3000, "otp_status": "verified", "device_status": "known",
           "time_context": "day", "location_context": "usual", "txn_frequency": 2}
    raw.update(changes)
    return raw


def check(raw, ranges=RANGES):
    return validate_transaction(raw, training_ranges=ranges)


def test_valid_input_is_cleaned_and_has_no_messages():
    r = check(good(amount="120.504", otp_status="  Verified ", txn_frequency=2.0))
    assert r.is_valid and r.errors == [] and r.warnings == []
    assert r.cleaned_values["amount"] == 120.5
    assert r.cleaned_values["otp_status"] == "verified"
    assert r.cleaned_values["txn_frequency"] == 2 and isinstance(r.cleaned_values["txn_frequency"], int)


def test_labels_with_spaces_are_normalised():
    assert check(good(otp_status="Not Verified")).cleaned_values["otp_status"] == "not_verified"


@pytest.mark.parametrize("changes,fragment", [
    ({"amount": None}, "Amount is missing"),
    ({"amount": ""}, "Amount is missing"),
    ({"amount": -5}, "greater than zero"),
    ({"amount": 0}, "greater than zero"),
    ({"amount": "abc"}, "Amount must be a number"),
    ({"amount": float("nan")}, "finite"),
    ({"amount": float("inf")}, "finite"),
    ({"available_limit": None}, "limit is missing"),
    ({"available_limit": 0}, "limit must be greater than zero"),
    ({"available_limit": -100}, "limit must be greater than zero"),
    ({"available_limit": "x"}, "limit must be a number"),
    ({"available_limit": float("nan")}, "finite"),
    ({"otp_status": None}, "otp_status is missing"),
    ({"device_status": ""}, "device_status is missing"),
    ({"time_context": "midnight"}, "time_context 'midnight' is not valid"),
    ({"location_context": 5}, "location_context must be text"),
    ({"txn_frequency": None}, "frequency is missing"),
    ({"txn_frequency": -1}, "cannot be negative"),
    ({"txn_frequency": "many"}, "frequency must be a number"),
    ({"txn_frequency": 2.5}, "whole number"),
    ({"txn_frequency": float("inf")}, "finite"),
    ({"timestamp": "yesterday-ish"}, "Timestamp is not valid"),
    ({"timestamp": 12345}, "Timestamp is not valid"),
])
def test_each_error_type_blocks(changes, fragment):
    r = check(good(**changes))
    assert not r.is_valid
    assert any(fragment in e for e in r.errors), r.errors


def test_missing_keys_are_errors():
    assert len(check({}).errors) == 7                 # amount, limit, 4 categories, frequency


def test_non_dict_input():
    assert not check("not a dict").is_valid


def test_valid_timestamp_is_accepted():
    assert check(good(timestamp="2025-01-31 14:30:00")).cleaned_values["timestamp"] == "2025-01-31T14:30:00"


def test_unusually_large_amount_warns_but_does_not_block():
    r = check(good(amount=900))
    assert r.is_valid and any("Unusually large amount" in w for w in r.warnings)
    assert not any("outside the range" in w for w in r.warnings)


def test_out_of_training_range_warns_but_does_not_block():
    r = check(good(amount=9000, txn_frequency=30))
    assert r.is_valid
    assert any("Amount" in w and "outside the range" in w for w in r.warnings)
    assert any("frequency" in w and "outside the range" in w for w in r.warnings)


def test_warnings_do_not_block_prediction_input():
    r = check(good(amount=60000))
    assert r.is_valid and r.warnings and "amount" in r.cleaned_values


def test_no_range_warnings_when_ranges_disabled():
    assert check(good(amount=60000), ranges={}).warnings == []


def test_real_training_ranges_are_saved_in_metadata():
    ranges = load_training_ranges()
    assert {"min", "max", "p01", "p99"} <= set(ranges["amount"])
    assert {"min", "max", "p01", "p99"} <= set(ranges["txn_frequency"])
    assert ranges["amount"]["min"] < ranges["amount"]["p99"] <= ranges["amount"]["max"]
    assert validate_transaction(good(amount=50000)).warnings        # default: the real ranges are used


def test_credit_limit_rule():
    assert check_credit_limit(100, 500) == config.LIMIT_WITHIN == "WITHIN LIMIT"
    assert check_credit_limit(500, 500) == "WITHIN LIMIT"            # equal is still within
    assert check_credit_limit(500.01, 500) == config.LIMIT_EXCEEDED == "LIMIT EXCEEDED"
