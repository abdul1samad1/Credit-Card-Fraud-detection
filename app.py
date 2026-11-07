"""Main entry point:  streamlit run app.py

Sets up the page, theme CSS, session state and navigation. Every page script in pages/
is run by `page.run()` below.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))   # so `import src...` works from every page

import streamlit as st

from src import config, ui

st.set_page_config(page_title=config.APP_TITLE, page_icon=":material/shield:", layout="wide")
ui.inject_css()
ui.init_session_state()          # database, simulator and settings (created once per session)

# st.navigation replaces the automatic pages/ menu. Sections group the seven pages.
navigation = st.navigation({
    "Monitoring": [
        st.Page("pages/overview.py", title="Overview", icon=":material/dashboard:", default=True),
        st.Page("pages/live_simulation.py", title="Live Simulation", icon=":material/play_circle:"),
        st.Page("pages/fraud_alerts.py", title="Fraud Alerts", icon=":material/warning:"),
    ],
    "Testing": [
        st.Page("pages/manual_testing.py", title="Manual Testing", icon=":material/fact_check:"),
    ],
    "Analysis": [
        st.Page("pages/transaction_history.py", title="Transaction History", icon=":material/history:"),
        st.Page("pages/model_performance.py", title="Model Performance", icon=":material/monitoring:"),
    ],
    "System": [
        st.Page("pages/settings.py", title="Settings", icon=":material/settings:"),
    ],
})

ui.sidebar_status()              # models, data source, simulator state (+ short disclaimer)
# Each page starts with ui.page_header(): disclaimer banner, title and, if a model file is
# missing, a clear message telling the user to run the training command (never a crash).
navigation.run()
