"""Shared pytest settings: every test gets its own temporary database file."""
import pytest


@pytest.fixture(autouse=True)
def temp_database(tmp_path, monkeypatch):
    """Point FRAUD_DB_PATH to a fresh temporary file so tests never touch data/transactions.db."""
    path = tmp_path / "test_transactions.db"
    monkeypatch.setenv("FRAUD_DB_PATH", str(path))
    return path


@pytest.fixture(autouse=True)
def fixed_simulator_seed(monkeypatch):
    """The app's simulator uses this seed in every test, so generated transactions are repeatable."""
    monkeypatch.setenv("FRAUD_SIM_SEED", "12345")
