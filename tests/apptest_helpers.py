"""Small helpers shared by the AppTest-based tests."""
import re

from streamlit.testing.v1 import AppTest

from src import config, database

APP = str(config.PROJECT_ROOT / "app.py")


class FakeClock:
    """Controllable clock: the simulator stored in the app's session state uses it for tick()."""

    def __init__(self):
        self.t = 1000.0

    def __call__(self):
        return self.t

    def advance(self, seconds):
        self.t += seconds


def open_page(page=None, timeout=90):
    """Start the app and (optionally) switch to a page. Returns the AppTest."""
    at = AppTest.from_file(APP, default_timeout=timeout).run()
    if page:
        at.switch_page(page).run()
    return at


def no_exception(at):
    assert not at.exception, [str(e.value)[:400] for e in at.exception]


def texts(at):
    """All visible text of the page (markdown, errors, warnings, info, success, captions)."""
    parts = [m.value for m in at.markdown] + [c.value for c in at.caption]
    for kind in (at.error, at.warning, at.info, at.success, at.subheader, at.header):
        parts += [e.value for e in kind]
    return " ".join(str(p) for p in parts)


def use_fake_clock(at):
    """Give the app's simulator a fake clock (call right after START). Returns the clock."""
    clock = FakeClock()
    sim = at.session_state["simulator"]
    sim._clock = clock
    sim._last_tick = clock.t if sim.state == "running" else None
    return clock


def drive(at, clock, seconds):
    """Let `seconds` of fake time pass and re-run the page (the live area then ticks)."""
    clock.advance(seconds)
    at.run()
    no_exception(at)


def drive_steps(at, clock, seconds):
    """Like drive(), but one second at a time (one tick per run, like the real 1-second refresh)."""
    for _ in range(int(seconds)):
        drive(at, clock, 1)


def click(at, key):
    at.button(key=key).click().run()
    no_exception(at)


def record(**changes):
    row = {"amount": 100.0, "available_limit": 2000.0, "otp_status": "verified", "device_status": "known",
           "time_context": "day", "location_context": "usual", "txn_frequency": 1,
           "limit_status": config.LIMIT_WITHIN, "prediction": config.LABEL_SAFE, "risk_score": 3,
           "probability": 0.03, "threshold": 0.27, "explanations": [], "source": "manual"}
    row.update(changes)
    return row


def fill_database(n=30):
    """30 deterministic rows: every 3rd is HIGH RISK, every 7th LIMIT EXCEEDED, 10 manual + 20 simulation."""
    otp, device = config.CATEGORY_VALUES["otp_status"], config.CATEGORY_VALUES["device_status"]
    rows = []
    for i in range(n):
        high = i % 3 == 0
        rows.append(record(
            transaction_id=f"TXN-{i:04d}", timestamp=f"2025-03-{10 + i // 10:02d}T10:{i:02d}:00",
            amount=50.0 + i, otp_status=otp[i % 3], device_status=device[i % 3],
            limit_status=config.LIMIT_EXCEEDED if i % 7 == 0 else config.LIMIT_WITHIN,
            prediction=config.LABEL_HIGH_RISK if high else config.LABEL_SAFE,
            risk_score=80 if high else 5, probability=0.8 if high else 0.05,
            explanations=[{"text": f"Reason {i}"}] if high else [],
            source=config.SOURCE_MANUAL if i < 10 else config.SOURCE_SIMULATION,
            session_id=None if i < 10 else ("S1" if i < 20 else "S2")))
    database.insert_transactions(rows)
    return rows


def matching_count(at):
    """Number shown in 'N matching transactions' on the history page."""
    for m in at.markdown:
        found = re.search(r"\*\*([\d,]+)\*\* matching transactions", m.value)
        if found:
            return int(found.group(1).replace(",", ""))
    raise AssertionError("matching-transactions line not found")
