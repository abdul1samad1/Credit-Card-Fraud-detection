"""Overview dashboard: KPIs, charts and the latest alerts.

While the simulator is running this page keeps itself fresh with an st.fragment that refreshes
every 2 seconds (and also advances the simulation, so "running" really means transactions keep
being created even when you look at this page).
"""
import streamlit as st

from src import config, database, ui

ui.page_header("Overview", "Summary of all stored transactions (manual tests and simulation).")


def dashboard():
    """The part of the page that refreshes. Everything is read from the database."""
    sim = st.session_state.simulator
    ui.advance_simulation(sim)                                  # no-op unless the simulator is running
    stats = database.summary_stats()

    ui.kpi_row([
        {"label": "Total transactions", "value": f"{stats['total']:,}"},
        {"label": "Safe", "value": f"{stats['safe']:,}", "tone": "safe"},
        {"label": "High risk", "value": f"{stats['high_risk']:,}", "tone": "danger"},
        {"label": "Limit exceeded", "value": f"{stats['limit_exceeded']:,}", "tone": "warning"},
        {"label": "Fraud-risk share", "value": f"{stats['fraud_risk_pct']:.2f}%",
         "note": "HIGH RISK / all transactions"},
        {"label": "Simulator", "badge": sim.state, "note": sim.session_id},
    ])
    st.write("")
    if stats["total"] == 0:
        ui.empty_state("No transactions yet. Use Manual Testing or start the Live Simulation.")
        return

    rows = database.fetch_transactions(limit=500)               # newest 500 are enough for the charts
    threshold = None
    status = ui.model_status()["B"]
    if status["available"]:
        threshold = status["threshold"] if st.session_state.threshold_override is None \
            else st.session_state.threshold_override

    left, middle, right = st.columns(3)
    with left:
        st.plotly_chart(ui.transactions_over_time(rows), width="stretch")
    with middle:
        st.plotly_chart(ui.risk_histogram([r["risk_score"] for r in rows], threshold), width="stretch")
    with right:
        st.plotly_chart(ui.prediction_breakdown({
            config.LABEL_SAFE: stats["safe"], config.LABEL_HIGH_RISK: stats["high_risk"],
            config.LIMIT_EXCEEDED: stats["limit_exceeded"]}), width="stretch")

    st.subheader("Recent alerts")
    ui.alert_feed(database.filter_transactions(prediction=config.LABEL_HIGH_RISK, limit=5),
                  "No HIGH RISK transactions yet.", max_reasons=1)


# Refresh every 2 seconds, but only while the simulator is running.
ui.live_section(dashboard, run_every=2, active=st.session_state.simulator.state == "running")
