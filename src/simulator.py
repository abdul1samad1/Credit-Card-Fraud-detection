"""Simulated real-time transaction generator (no Streamlit). NOT REAL BANK TRANSACTIONS.

States:   idle -> running <-> paused -> stopped      (reset() returns to idle)

            start()           pause()          resume()
   idle ----------> running ----------> paused ----------> running
   stopped ---------^   |                 |
                        +-------stop()----+--> stopped

Every tick():
  1. adds  elapsed_seconds x speed  to a time accumulator,
  2. creates floor(accumulator) transactions (keeping the fractional remainder),
  3. sends ONLY the model feature columns to the real Track B model,
  4. applies the separate credit-limit rule,
  5. stores the transaction in SQLite - the hidden synthetic label goes to a
     separate table and is never part of the model input.
"""
import math
import time
import uuid
from datetime import datetime

import numpy as np

from src import config, database
from src.predict import predict_track_b_batch
from src.synthetic_data import assert_no_leakage, generate_behavioural_data
from src.validation import check_credit_limit

IDLE, RUNNING, PAUSED, STOPPED = "idle", "running", "paused", "stopped"


def new_session_id():
    """Session ID such as SIM-20260101-120000-a3f9."""
    return f"SIM-{datetime.now():%Y%m%d-%H%M%S}-{uuid.uuid4().hex[:4]}"


class TransactionSimulator:
    """State machine + time-accumulator transaction generator."""

    def __init__(self, speed=1, suspicious_share=config.DEFAULT_SIM_SUSPICIOUS_SHARE,
                 clock=time.monotonic, seed=None, predictor=None, db_path=None,
                 max_per_tick=config.SIM_MAX_PER_TICK):
        """
        clock     : function returning seconds (inject a fake one in tests)
        predictor : function(features DataFrame) -> results DataFrame
                    (default: the real predict_track_b_batch)
        """
        self._clock = clock
        self._rng = np.random.default_rng(seed)
        self._predictor = predictor or predict_track_b_batch
        self._db_path = db_path
        self.max_per_tick = int(max_per_tick)
        self.speed = 1
        self.suspicious_share = config.DEFAULT_SIM_SUSPICIOUS_SHARE
        self.set_speed(speed)
        self.set_suspicious_share(suspicious_share)
        self._clear()

    # ---- internal ---------------------------------------------------------
    def _clear(self):
        """Back to a clean idle state with a new session ID and zero counters."""
        self.state = IDLE
        self.session_id = new_session_id()
        self._accumulator = 0.0
        self._last_tick = None
        self.counters = {"generated": 0, "safe": 0, "high_risk": 0, "limit_exceeded": 0}

    # ---- settings -----------------------------------------------------------
    def set_speed(self, speed):
        """Transactions per second: only 1, 2 or 5."""
        if speed not in config.SIM_SPEEDS or isinstance(speed, bool):
            raise ValueError(f"speed must be one of {config.SIM_SPEEDS}")
        if self.state_is(RUNNING):                      # keep time already earned at the old speed
            now = self._clock()
            self._accumulator += max(0.0, now - self._last_tick) * self.speed
            self._last_tick = now
        self.speed = int(speed)

    def set_suspicious_share(self, share):
        """Share (0-1) of generated transactions drawn from the suspicious-looking profile."""
        if not 0.0 <= float(share) <= 1.0:
            raise ValueError("suspicious_share must be between 0 and 1.")
        self.suspicious_share = float(share)

    def state_is(self, state):
        return getattr(self, "state", None) == state

    # ---- state transitions (return True if it happened, False if not allowed) --
    def start(self):
        """idle or stopped -> running. Starting after a stop begins a NEW session."""
        if self.state not in (IDLE, STOPPED):
            return False
        if self.state == STOPPED:
            self._clear()
        self.state = RUNNING
        self._accumulator = 0.0
        self._last_tick = self._clock()
        return True

    def pause(self):
        """running -> paused."""
        if self.state != RUNNING:
            return False
        self.state = PAUSED
        self._last_tick = None                          # nothing accumulates while paused
        return True

    def resume(self):
        """paused -> running. The clock restarts now, so paused time creates no burst."""
        if self.state != PAUSED:
            return False
        self.state = RUNNING
        self._last_tick = self._clock()
        return True

    def stop(self):
        """running or paused -> stopped."""
        if self.state not in (RUNNING, PAUSED):
            return False
        self.state = STOPPED
        self._last_tick = None
        return True

    def reset(self, confirm=False):
        """Any state -> idle with new session ID and cleared counters. Needs confirm=True."""
        if confirm is not True:
            return False
        self._clear()
        return True

    # ---- generating transactions ---------------------------------------------------
    def tick(self, now=None):
        """Create the transactions that are due. Returns the list of stored transaction dicts.

        Does nothing (returns []) unless the simulator is running.
        """
        if self.state != RUNNING:
            return []
        now = self._clock() if now is None else now
        elapsed = max(0.0, now - self._last_tick)
        self._last_tick = now
        self._accumulator += elapsed * self.speed

        due = math.floor(self._accumulator + 1e-9)       # whole transactions owed
        count = min(due, self.max_per_tick)              # flood protection
        self._accumulator -= math.floor(self._accumulator + 1e-9)   # keep only the fraction
        if count <= 0:
            return []
        return self._generate(count)

    def _generate(self, count):
        """Create `count` transactions, predict, check limit, store."""
        data = generate_behavioural_data(n_samples=count, suspicious_boost=self.suspicious_share,
                                         rng=self._rng)
        hidden_labels = data[config.HIDDEN_LABEL_COL].astype(int).tolist()   # kept aside
        features = data[config.TRACK_B_FEATURES].copy()                      # the ONLY model input
        assert_no_leakage(features.columns)

        limits = np.maximum(self._rng.lognormal(config.CREDIT_LIMIT_LOG_MEAN, config.CREDIT_LIMIT_LOG_SIGMA,
                                                count), config.CREDIT_LIMIT_MIN).round(2)
        result = self._predictor(features)

        records = []
        for i in range(count):
            row = features.iloc[i]
            amount = float(row[config.AMOUNT_COL])
            limit_status = check_credit_limit(amount, limits[i])         # separate rule
            records.append({
                "transaction_id": database.new_transaction_id(),
                "timestamp": datetime.now().isoformat(timespec="milliseconds"),
                "amount": amount,
                "available_limit": float(limits[i]),
                "otp_status": row["otp_status"],
                "device_status": row["device_status"],
                "time_context": row["time_context"],
                "location_context": row["location_context"],
                "txn_frequency": int(row[config.FREQ_COL]),
                "limit_status": limit_status,
                "prediction": str(result["prediction"].iloc[i]),
                "risk_score": int(result["risk_score"].iloc[i]),
                "probability": float(result["probability"].iloc[i]),
                "threshold": float(result["threshold"].iloc[i]),
                "explanations": result["explanations"].iloc[i],
                "source": config.SOURCE_SIMULATION,
                "session_id": self.session_id,
            })
        database.insert_transactions(records, labels=hidden_labels, db_path=self._db_path)

        for rec in records:
            self.counters["generated"] += 1
            self.counters["high_risk" if rec["prediction"] == config.LABEL_HIGH_RISK else "safe"] += 1
            if rec["limit_status"] == config.LIMIT_EXCEEDED:
                self.counters["limit_exceeded"] += 1
        return records
