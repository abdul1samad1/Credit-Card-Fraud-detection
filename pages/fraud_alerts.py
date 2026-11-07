"""Fraud alerts: everything the model rated HIGH RISK."""
import streamlit as st

from src import config, database, ui

ui.page_header("Fraud Alerts", "Transactions the model rated HIGH RISK, with the reasons behind each alert.")

summary = database.alert_summary()
if summary["total"] == 0:
    ui.kpi_row([{"label": "Total alerts", "value": 0}])
    st.write("")
    ui.empty_state("No fraud alerts yet. Alerts appear when a transaction is rated HIGH RISK.")
    st.stop()

ui.kpi_row([
    {"label": "Total alerts", "value": f"{summary['total']:,}", "tone": "danger"},
    {"label": "From manual tests", "value": summary["manual"]},
    {"label": "From simulation", "value": summary["simulation"]},
    {"label": "Average risk score", "value": summary["avg_risk_score"], "note": "of all alerts (0-100)"},
    {"label": "Also LIMIT EXCEEDED", "value": summary["limit_exceeded"], "tone": "warning"},
])
st.write("")

st.subheader("Latest alerts")
ui.alert_feed(database.filter_transactions(prediction=config.LABEL_HIGH_RISK, limit=8), max_reasons=3)

left, right = st.columns(2)
with left:
    st.plotly_chart(ui.category_bar(summary["by_device"], "Alerts by device status", config.THEME["danger"]),
                    width="stretch")
with right:
    st.plotly_chart(ui.category_bar(summary["by_otp"], "Alerts by OTP status", config.THEME["warning"]),
                    width="stretch")

st.subheader("Alert table")
source = st.selectbox("Source", ["All", config.SOURCE_MANUAL, config.SOURCE_SIMULATION], key="fa_source")
filters = {"prediction": config.LABEL_HIGH_RISK}
if source != "All":
    filters["source"] = source
count = database.count_transactions(**filters)
st.caption(f"{count:,} alerts match - showing the newest 100.")
ui.transactions_table(database.filter_transactions(limit=100, **filters), "No alerts for this source.")
