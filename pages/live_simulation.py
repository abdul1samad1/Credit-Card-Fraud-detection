"""Live transaction simulation: START / PAUSE / RESUME / STOP / RESET and a live dashboard.

The simulator object lives in st.session_state (created once by ui.init_session_state()).
The buttons only change its state. The live area below is an st.fragment that re-runs every
second while the simulator is running; each re-run calls simulator.tick(), which creates the
transactions that are due (time accumulator) and does nothing when paused or stopped.
ALL TRANSACTIONS HERE ARE SYNTHETIC.
"""
import streamlit as st

from src import config, database, ui
from src.simulator import IDLE, PAUSED, RUNNING, STOPPED

ui.page_header("Live Simulation", "Simulated transaction stream - every transaction goes through the real model.")
state = st.session_state
sim = state.simulator


# ---- button callbacks (they run BEFORE the page is drawn, so the page already shows the new state) ----
def start():
    sim.set_speed(state.sim_speed)
    sim.set_suspicious_share(state.sim_suspicious_share)       # from Settings
    sim.start()


def ask_reset():
    state.confirm_reset_sim = True                             # step 1: only asks, clears nothing


def confirm_reset():
    sim.reset(confirm=True)                                    # step 2: really resets the simulator
    state.confirm_reset_sim = False


def cancel_reset():
    state.confirm_reset_sim = False


def change_speed():
    state.sim_speed = state.w_speed
    sim.set_speed(state.sim_speed)                             # takes effect immediately, even while running


model_ready = ui.models_ready("B")
if not model_ready:
    ui.empty_state("The Track B model is not available, so the simulation cannot be started.")

# ---- controls: each button is enabled only when the state machine allows the action ----
st.markdown("**All transactions on this page are SYNTHETIC - NOT REAL BANK TRANSACTIONS.**")
cols = st.columns(5)
cols[0].button("START", key="sim_start", on_click=start, type="primary", width="stretch",
               disabled=not (model_ready and sim.state in (IDLE, STOPPED)))
cols[1].button("PAUSE", key="sim_pause", on_click=sim.pause, width="stretch", disabled=sim.state != RUNNING)
cols[2].button("RESUME", key="sim_resume", on_click=sim.resume, width="stretch", disabled=sim.state != PAUSED)
cols[3].button("STOP", key="sim_stop", on_click=sim.stop, width="stretch",
               disabled=sim.state not in (RUNNING, PAUSED))
cols[4].button("RESET", key="sim_reset", on_click=ask_reset, width="stretch")

if state.confirm_reset_sim:
    st.warning("Reset the simulator? This clears the counters and starts a NEW session ID. "
               "Transactions already stored in the database are kept (use Settings to delete them).")
    yes, no, _ = st.columns([1, 1, 3])
    yes.button("Yes, reset", key="sim_reset_yes", on_click=confirm_reset, type="primary", width="stretch")
    no.button("Cancel", key="sim_reset_no", on_click=cancel_reset, width="stretch")

speed_col, info_col = st.columns([1, 2])
with speed_col:
    st.radio("Speed (transactions per second)", config.SIM_SPEEDS, index=config.SIM_SPEEDS.index(state.sim_speed),
             key="w_speed", horizontal=True, on_change=change_speed, format_func=lambda s: f"{s} / second")
with info_col:
    share = state.sim_suspicious_share
    override = state.threshold_override
    st.caption(f"Suspicious share: {share:.0%} of generated transactions look suspicious. "
               f"Decision threshold: {'override ' + format(override, '.2f') if override is not None else 'model default'}. "
               "Both can be changed in Settings.")


# ---- the live area ----
def live_area():
    """Re-runs every second while the simulator is running."""
    ui.advance_simulation(sim)                                  # tick(): creates due transactions (only if running)
    c = sim.counters
    ui.kpi_row([
        {"label": "State", "badge": sim.state, "note": sim.session_id},
        {"label": "Generated", "value": c["generated"]},
        {"label": "Safe", "value": c["safe"], "tone": "safe"},
        {"label": "High risk", "value": c["high_risk"], "tone": "danger"},
        {"label": "Limit exceeded", "value": c["limit_exceeded"], "tone": "warning"},
    ])
    st.write("")
    session_rows = database.filter_transactions(session_id=sim.session_id, limit=300)    # newest first

    feed_col, alert_col = st.columns([3, 2])
    with feed_col:
        st.subheader("Live transaction feed")
        ui.transactions_feed(session_rows[:20], "Press START to generate transactions.")
    with alert_col:
        st.subheader("Fraud alerts")
        alerts = database.filter_transactions(session_id=sim.session_id, prediction=config.LABEL_HIGH_RISK, limit=6)
        ui.alert_feed(alerts, "No alerts in this session yet.", max_reasons=2)

    status = ui.model_status()["B"]
    threshold = None
    if status["available"]:
        threshold = status["threshold"] if state.threshold_override is None else state.threshold_override
    st.plotly_chart(ui.risk_over_time(list(reversed(session_rows)), threshold), width="stretch")

    st.subheader("Synthetic evaluation (this session)")
    st.caption("The simulator knows a hidden SYNTHETIC label for every transaction it creates. This compares the "
               "model's predictions with those labels. They are not real fraud labels, and the label was never "
               "given to the model.")
    summary = database.summary_stats(session_id=sim.session_id)["synthetic_evaluation"]
    read = ui.evaluation_readout(summary)
    if read["labelled_rows"] == 0:
        ui.empty_state("No labelled transactions in this session yet.")
    else:
        fmt = lambda v: "n/a" if v is None else f"{v:.1%}"
        ui.kpi_row([
            {"label": "Precision", "value": fmt(read["precision"]), "note": "alerts that matched the synthetic label"},
            {"label": "Recall", "value": fmt(read["recall"]), "note": "synthetic frauds that were flagged"},
            {"label": "Agreement", "value": f"{read['agreement_pct']:.1f}%", "note": "prediction == synthetic label"},
            {"label": "Counts (TP / FP / FN / TN)", "value": f"{read['tp']} / {read['fp']} / {read['fn']} / {read['tn']}"},
        ])


# Refresh every second ONLY while running; paused/stopped/idle have no timer and tick() creates nothing.
ui.live_section(live_area, run_every="1s", active=sim.state == RUNNING)
