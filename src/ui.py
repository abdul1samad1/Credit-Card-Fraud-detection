"""Shared Streamlit UI components used by app.py and every page.

Only this module and app.py / pages/ import Streamlit. The backend modules
(predict, database, simulator, ...) stay free of Streamlit.

Contents
  CSS + layout   : inject_css, disclaimer_banner, page_header, kpi_card, kpi_row, empty_state
  badges         : badge_class / badge_html / status_badge
  charts         : risk_gauge, risk_histogram, transactions_over_time, prediction_breakdown,
                   pr_curve_figure  (plain Plotly figures, one dark template)
  tables         : transactions_to_dataframe, transactions_table
  models         : model_status, models_ready, model_status_banner, sidebar_status
  session state  : init_session_state
  live sections  : live_section (st.fragment wrapper for Phase 6)
"""
import html
import json
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src import config, database, predict
from src.simulator import TransactionSimulator

THEME = config.THEME
TRAIN_COMMAND = "python -m src.train_model --track all"

# --------------------------------------------------------------------------- #
# CSS, banner, header
# --------------------------------------------------------------------------- #
_CSS = f"""
<style>
.fd-card {{
    background: {THEME['secondary_background']};
    border: 1px solid rgba(148, 163, 184, 0.18);
    border-radius: 12px;
    padding: 0.9rem 1.1rem;
}}
.fd-kpi-label {{ color: {THEME['neutral']}; font-size: 0.8rem; letter-spacing: 0.04em; text-transform: uppercase; }}
.fd-kpi-value {{ font-size: 1.9rem; font-weight: 700; line-height: 1.25; }}
.fd-kpi-note  {{ color: {THEME['neutral']}; font-size: 0.78rem; }}
.fd-tone-safe {{ color: {THEME['safe']}; }}
.fd-tone-danger {{ color: {THEME['danger']}; }}
.fd-tone-warning {{ color: {THEME['warning']}; }}
.fd-tone-neutral {{ color: {THEME['text']}; }}
.fd-badge {{
    display: inline-block; padding: 0.15rem 0.65rem; border-radius: 999px;
    font-size: 0.78rem; font-weight: 600; letter-spacing: 0.03em; border: 1px solid transparent;
}}
.fd-badge-safe    {{ color: {THEME['safe']};    background: rgba(34, 197, 94, 0.14);  border-color: rgba(34, 197, 94, 0.45); }}
.fd-badge-danger  {{ color: {THEME['danger']};  background: rgba(239, 68, 68, 0.14);  border-color: rgba(239, 68, 68, 0.45); }}
.fd-badge-warning {{ color: {THEME['warning']}; background: rgba(245, 158, 11, 0.14); border-color: rgba(245, 158, 11, 0.45); }}
.fd-badge-neutral {{ color: {THEME['neutral']}; background: rgba(148, 163, 184, 0.12); border-color: rgba(148, 163, 184, 0.35); }}
.fd-banner {{
    background: rgba(245, 158, 11, 0.10); border: 1px solid rgba(245, 158, 11, 0.45);
    border-radius: 10px; padding: 0.55rem 0.9rem; font-size: 0.85rem; margin-bottom: 0.75rem;
}}
.fd-table {{ width: 100%; border-collapse: collapse; font-size: 0.82rem; }}
.fd-table th {{ text-align: left; color: {THEME['neutral']}; font-weight: 600; padding: 0.3rem 0.5rem;
    border-bottom: 1px solid rgba(148, 163, 184, 0.25); }}
.fd-table td {{ padding: 0.3rem 0.5rem; border-bottom: 1px solid rgba(148, 163, 184, 0.10); }}
.fd-alert {{ border-left: 4px solid {THEME['danger']}; background: {THEME['secondary_background']};
    border-radius: 8px; padding: 0.5rem 0.8rem; margin-bottom: 0.5rem; font-size: 0.85rem; }}
.fd-alert ul {{ margin: 0.3rem 0 0 1.1rem; padding: 0; }}
.fd-empty {{
    border: 1px dashed rgba(148, 163, 184, 0.45); border-radius: 12px;
    padding: 1.4rem; text-align: center; color: {THEME['neutral']};
}}
</style>
"""


def inject_css():
    """Add the small stylesheet (cards, badges, banner). Plain CSS classes only."""
    st.markdown(_CSS, unsafe_allow_html=True)


def disclaimer_banner():
    """Visible academic-prototype notice, shown on every page by app.py."""
    st.markdown(f'<div class="fd-banner"><b>{html.escape(config.DISCLAIMER)}</b></div>', unsafe_allow_html=True)


def page_header(title, subtitle=None):
    """Top of every page: disclaimer banner, title, description and (if needed) the
    'models missing' message. Every page calls this, so each page is complete on its own."""
    disclaimer_banner()
    st.title(title)
    if subtitle:
        st.caption(subtitle)
    model_status_banner()


def kpi_card(label, value, note=None, tone="neutral", badge=None):
    """One metric card. tone: safe | danger | warning | neutral (colours the number).
    badge: show a status pill (e.g. the simulator state) instead of the plain number."""
    tone = tone if tone in ("safe", "danger", "warning", "neutral") else "neutral"
    note_html = f'<div class="fd-kpi-note">{html.escape(str(note))}</div>' if note else ""
    if badge:
        value_html = f'<div class="fd-kpi-value">{badge_html(badge)}</div>'
    else:
        value_html = f'<div class="fd-kpi-value fd-tone-{tone}">{html.escape(str(value))}</div>'
    st.markdown(f'<div class="fd-card"><div class="fd-kpi-label">{html.escape(str(label))}</div>'
                f'{value_html}{note_html}</div>', unsafe_allow_html=True)


def kpi_row(items):
    """Row of KPI cards. items: list of dicts with keys label, value and optional note, tone."""
    columns = st.columns(len(items))
    for col, item in zip(columns, items):
        with col:
            kpi_card(item["label"], item.get("value", ""), item.get("note"), item.get("tone", "neutral"),
                     item.get("badge"))


def empty_state(message):
    """Friendly placeholder for an empty database / missing data."""
    st.markdown(f'<div class="fd-empty">{html.escape(message)}</div>', unsafe_allow_html=True)


# --------------------------------------------------------------------------- #
# Status badges
# --------------------------------------------------------------------------- #
_BADGE_TONES = {
    "SAFE": "safe", "HIGH RISK": "danger", "LIMIT EXCEEDED": "warning", "WITHIN LIMIT": "neutral",
    "IDLE": "neutral", "RUNNING": "safe", "PAUSED": "warning", "STOPPED": "danger",
}


def badge_class(status):
    """CSS class for a status text (case-insensitive). Unknown text -> neutral."""
    return "fd-badge-" + _BADGE_TONES.get(str(status).strip().upper(), "neutral")


def badge_html(status, text=None):
    """HTML of a coloured pill, e.g. badge_html('HIGH RISK'). `text` overrides the shown wording
    (the colour still follows `status`)."""
    shown = str(status if text is None else text).upper()
    return f'<span class="fd-badge {badge_class(status)}">{html.escape(shown)}</span>'


def status_badge(status):
    """Show a status pill (SAFE green, HIGH RISK red, LIMIT EXCEEDED amber, WITHIN LIMIT neutral,
    and the simulator states idle / running / paused / stopped)."""
    st.markdown(badge_html(status), unsafe_allow_html=True)


# --------------------------------------------------------------------------- #
# Plotly charts (all share one dark template)
# --------------------------------------------------------------------------- #
def _style(fig, height=320):
    fig.update_layout(template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                      font={"color": THEME["text"]}, height=height, margin={"l": 10, "r": 10, "t": 40, "b": 10},
                      legend={"orientation": "h", "y": 1.12})
    return fig


def _no_data_figure(message="No data yet", height=320):
    fig = go.Figure()
    fig.add_annotation(text=message, showarrow=False, font={"size": 15, "color": THEME["neutral"]})
    fig.update_xaxes(visible=False)
    fig.update_yaxes(visible=False)
    return _style(fig, height)


def risk_gauge(score, threshold=None, title="Risk score"):
    """Gauge from 0 to 100. Green below the decision threshold (in score points), red above it."""
    score = max(0.0, min(100.0, float(score)))
    cut = 50.0 if threshold is None else max(0.0, min(100.0, float(threshold) * 100))
    colour = THEME["danger"] if score >= cut else THEME["safe"]
    fig = go.Figure(go.Indicator(
        mode="gauge+number", value=score, title={"text": title},
        gauge={"axis": {"range": [0, 100]}, "bar": {"color": colour},
               "steps": [{"range": [0, cut], "color": "rgba(34,197,94,0.18)"},
                         {"range": [cut, 100], "color": "rgba(239,68,68,0.18)"}],
               "threshold": {"line": {"color": THEME["text"], "width": 3}, "value": cut}}))
    return _style(fig, 260)


def risk_histogram(scores, threshold=None, title="Risk score distribution"):
    """Histogram of risk scores (0-100) with an optional vertical threshold line."""
    scores = [float(s) for s in scores]
    if not scores:
        return _no_data_figure()
    fig = go.Figure(go.Histogram(x=scores, xbins={"start": 0, "end": 100, "size": 5},
                                 marker_color=THEME["primary"]))
    if threshold is not None:
        fig.add_vline(x=float(threshold) * 100, line_dash="dash", line_color=THEME["danger"],
                      annotation_text="threshold")
    fig.update_layout(title=title, xaxis_title="Risk score", yaxis_title="Transactions", bargap=0.05)
    fig.update_xaxes(range=[0, 100])
    return _style(fig)


def _auto_bucket(span_seconds):
    """Choose a time bucket so the chart has a sensible number of bars."""
    if span_seconds <= 300:
        return "5s"
    return "1min" if span_seconds <= 7200 else "1h"


def transactions_over_time(rows, title="Transactions over time"):
    """Stacked bars: number of SAFE / HIGH RISK predictions per time bucket.

    rows: list of dicts or DataFrame with 'timestamp' and 'prediction'.
    """
    df = rows if isinstance(rows, pd.DataFrame) else pd.DataFrame(rows)
    if df.empty or "timestamp" not in df or "prediction" not in df:
        return _no_data_figure()
    times = pd.to_datetime(df["timestamp"], format="ISO8601", errors="coerce")
    valid = times.notna()
    if not valid.any():
        return _no_data_figure()
    span = (times[valid].max() - times[valid].min()).total_seconds()
    bucket = times[valid].dt.floor(_auto_bucket(span))
    counts = (pd.DataFrame({"bucket": bucket, "prediction": df.loc[valid, "prediction"].to_numpy()})
              .groupby(["bucket", "prediction"]).size().unstack(fill_value=0))
    fig = go.Figure()
    for label, tone in ((config.LABEL_SAFE, "safe"), (config.LABEL_HIGH_RISK, "danger")):
        if label in counts:
            fig.add_bar(x=counts.index, y=counts[label], name=label, marker_color=THEME[tone])
    fig.update_layout(barmode="stack", title=title, xaxis_title="Time", yaxis_title="Transactions")
    return _style(fig)


def prediction_breakdown(counts, title="Prediction breakdown"):
    """Bar chart of counts per label. counts: dict such as {'SAFE': 40, 'HIGH RISK': 5}."""
    if not counts or sum(counts.values()) == 0:
        return _no_data_figure()
    labels = list(counts)
    colours = [THEME[_BADGE_TONES.get(label.upper(), "neutral")] for label in labels]
    fig = go.Figure(go.Bar(x=labels, y=[counts[k] for k in labels], marker_color=colours,
                           text=[counts[k] for k in labels], textposition="outside"))
    fig.update_layout(title=title, yaxis_title="Transactions")
    return _style(fig)


def load_pr_curves(track, split="test", reports_dir=None):
    """Read the saved precision-recall points from reports/metrics_track_<a|b>.json.

    Returns (selected_model_name, {model: {'precision': [...], 'recall': [...]}}) or (None, {}).
    """
    reports_dir = Path(reports_dir) if reports_dir else config.get_reports_dir()
    name = config.TRACK_A_METRICS_FILE if str(track).upper() == "A" else config.TRACK_B_METRICS_FILE
    path = reports_dir / name
    if not path.exists():
        return None, {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        curves = {m: r[f"{split}_pr_curve"] for m, r in data["models"].items() if f"{split}_pr_curve" in r}
        return data.get("selected_model"), curves
    except (OSError, ValueError, KeyError):
        return None, {}


def pr_curve_figure(track, split="test", show_all=False, reports_dir=None):
    """Precision-recall curve(s) of a track from the saved training results.

    By default only the selected model is drawn; show_all=True draws every model.
    """
    selected, curves = load_pr_curves(track, split, reports_dir)
    if not curves:
        return _no_data_figure(f"No saved results for Track {str(track).upper()}. Run: {TRAIN_COMMAND}")
    fig = go.Figure()
    for model, curve in curves.items():
        if show_all or model == selected:
            fig.add_scatter(x=curve["recall"], y=curve["precision"], mode="lines",
                            name=model + (" (selected)" if model == selected else ""),
                            line={"width": 3 if model == selected else 1.5})
    fig.update_layout(title=f"Precision-Recall curve - Track {str(track).upper()} ({split} set)",
                      xaxis_title="Recall", yaxis_title="Precision")
    fig.update_xaxes(range=[0, 1.02])
    fig.update_yaxes(range=[0, 1.02])
    return _style(fig, 380)


# --------------------------------------------------------------------------- #
# Tables
# --------------------------------------------------------------------------- #
TABLE_COLUMNS = ["timestamp", "transaction_id", "amount", "available_limit", "otp_status", "device_status",
                 "time_context", "location_context", "txn_frequency", "limit_status", "prediction",
                 "risk_score", "source", "session_id", "reasons"]


def transactions_to_dataframe(rows):
    """Rows from the database -> tidy DataFrame (explanations become one 'reasons' text column)."""
    df = pd.DataFrame(rows)
    if df.empty:
        return pd.DataFrame(columns=TABLE_COLUMNS)
    df["reasons"] = df["explanations"].apply(
        lambda items: " | ".join(e.get("text", "") for e in items) if isinstance(items, list) else "")
    return df[[c for c in TABLE_COLUMNS if c in df.columns]]


def transactions_table(rows, empty_message="No transactions yet."):
    """Show transactions as a table (full width), or an empty-state card when there are none."""
    df = transactions_to_dataframe(rows)
    if df.empty:
        empty_state(empty_message)
        return
    st.dataframe(df, width="stretch", hide_index=True, column_config={
        "amount": st.column_config.NumberColumn("amount", format="%.2f"),
        "available_limit": st.column_config.NumberColumn("available_limit", format="%.2f"),
        "risk_score": st.column_config.ProgressColumn("risk_score", min_value=0, max_value=100, format="%d"),
    })


# --------------------------------------------------------------------------- #
# Model availability
# --------------------------------------------------------------------------- #
@st.cache_resource(show_spinner=False)
def _load_bundle(track, models_dir):
    """Load a model once per server process (st.cache_resource), through predict.py.

    Exceptions are not cached by Streamlit, so training the models later and reloading the page works.
    """
    loader = predict.load_track_a if track == "A" else predict.load_track_b
    return loader(Path(models_dir))


def model_status():
    """Availability of both models: {'A': {...}, 'B': {...}} with available, message, details."""
    models_dir = str(config.get_models_dir())
    status = {}
    for track in ("A", "B"):
        try:
            meta = _load_bundle(track, models_dir)["metadata"]
            status[track] = {"available": True, "selected_model": meta["selected_model"],
                             "threshold": meta["threshold"], "data_source": meta["data_source"],
                             "metadata": meta, "message": ""}
        except Exception as exc:                      # a missing/corrupt file must never crash the UI
            status[track] = {"available": False, "selected_model": None, "threshold": None,
                             "data_source": None, "metadata": None, "message": str(exc)}
    return status


def models_ready(track="B"):
    """True when the model of that track can be used (does not draw anything)."""
    return model_status()[track]["available"]


def model_status_banner():
    """If a model is missing, show ONE clear error telling the user how to train. Never crashes."""
    status = model_status()
    missing = [f"Track {t}" for t, s in status.items() if not s["available"]]
    if missing:
        st.error(f"Model files for {', '.join(missing)} not found in `{config.get_models_dir()}`. "
                 f"Train them first by running `{TRAIN_COMMAND}` in the project folder, then reload this page.")
    return not missing


def sidebar_status():
    """Small status block in the sidebar: models, data source, simulator state."""
    status = model_status()
    sim = st.session_state.get("simulator")
    with st.sidebar:
        st.caption("NOT REAL BANK TRANSACTIONS")
        st.markdown("**System status**")
        for track, label in (("B", "Track B model (behavioural)"), ("A", "Track A model (Kaggle)")):
            s = status[track]
            pill = badge_html("SAFE", "ready") if s["available"] else badge_html("HIGH RISK", "missing")
            st.markdown(f"{label}: {pill}", unsafe_allow_html=True)
        source = status["A"]["data_source"]
        if source:   # green for the real Kaggle file, amber for the synthetic fallback
            tone = "SAFE" if source == config.DATA_SOURCE_REAL else "LIMIT EXCEEDED"
            st.markdown("Track A data: " + badge_html(tone, source), unsafe_allow_html=True)
        if sim is not None:
            st.markdown("Simulator: " + badge_html(sim.state), unsafe_allow_html=True)


# --------------------------------------------------------------------------- #
# Session state
# --------------------------------------------------------------------------- #
def init_session_state():
    """Create the per-session objects once. Everything the simulation needs lives in st.session_state."""
    state = st.session_state
    if state.get("initialised"):
        return
    database.init_db()                                   # creates the SQLite file/tables if needed
    state.simulator = TransactionSimulator(speed=config.SIM_SPEEDS[0],
                                           suspicious_share=config.DEFAULT_SIM_SUSPICIOUS_SHARE,
                                           predictor=session_predictor,
                                           seed=config.get_sim_seed())      # None unless FRAUD_SIM_SEED is set
    state.sim_speed = config.SIM_SPEEDS[0]               # selected speed (transactions per second)
    state.sim_suspicious_share = config.DEFAULT_SIM_SUSPICIOUS_SHARE
    state.threshold_override = None                      # None = use the saved validation threshold
    state.confirm_reset_sim = False                      # confirmation flags for destructive actions
    state.confirm_delete_data = False
    state.initialised = True


# --------------------------------------------------------------------------- #
# Live sections (used in Phase 6)
# --------------------------------------------------------------------------- #
def live_section(render, run_every="1s", active=True):
    """Run `render()` as a Streamlit fragment that re-runs by itself while `active` is True.

    Pattern for Phase 6 (only this small part of the page refreshes, not the whole script):

        def feed():
            sim = st.session_state.simulator
            sim.tick()                       # does nothing unless the simulator is running
            ...draw KPIs, table, charts...
        ui.live_section(feed, run_every="1s", active=st.session_state.simulator.state == "running")

    When active is False no timer is set, so a paused/stopped simulator causes no reruns.
    """
    st.fragment(render, run_every=run_every if active else None)()


# =========================================================================== #
# PHASE 6 additions
# =========================================================================== #
def pill_html(text, tone):
    """Coloured pill with any text. tone: safe | danger | warning | neutral."""
    tone = tone if tone in ("safe", "danger", "warning", "neutral") else "neutral"
    return f'<span class="fd-badge fd-badge-{tone}">{html.escape(str(text))}</span>'


# --------------------------------------------------------------------------- #
# Feeds (HTML tables / cards, because badges cannot be drawn inside st.dataframe)
# --------------------------------------------------------------------------- #
def _top_reason(row):
    reasons = row.get("explanations") or []
    return reasons[0].get("text", "") if reasons else ""


def feed_html(rows):
    """Compact table of transactions with coloured result badges (used for the live feed)."""
    head = ("<tr><th>Time</th><th>ID</th><th>Amount</th><th>AI result</th><th>Risk</th>"
            "<th>Credit limit</th><th>Top reason</th></tr>")
    body = ""
    for r in rows:
        body += (f"<tr><td>{html.escape(str(r['timestamp'])[11:19])}</td>"
                 f"<td>{html.escape(str(r['transaction_id']))}</td>"
                 f"<td>{float(r['amount']):,.2f}</td>"
                 f"<td>{badge_html(r['prediction'])}</td><td>{int(r['risk_score'])}</td>"
                 f"<td>{badge_html(r['limit_status'])}</td>"
                 f"<td>{html.escape(_top_reason(r))}</td></tr>")
    return f'<table class="fd-table">{head}{body}</table>'


def alert_feed_html(rows, max_reasons=3):
    """Cards for HIGH RISK transactions with their strongest model-based reasons."""
    cards = ""
    for r in rows:
        reasons = "".join(f"<li>{html.escape(e.get('text', ''))}</li>"
                          for e in (r.get("explanations") or [])[:max_reasons])
        cards += (f'<div class="fd-alert"><b>{html.escape(str(r["transaction_id"]))}</b> '
                  f'&nbsp;{badge_html(r["prediction"])} risk {int(r["risk_score"])} &nbsp;'
                  f'amount {float(r["amount"]):,.2f} &nbsp;{badge_html(r["limit_status"])}'
                  f'<br><span class="fd-kpi-note">{html.escape(str(r["timestamp"])[:19])} - source: '
                  f'{html.escape(str(r["source"]))}</span>'
                  f'{"<ul>" + reasons + "</ul>" if reasons else ""}</div>')
    return cards


def transactions_feed(rows, empty_message="No transactions yet."):
    """Show the live feed table, or an empty-state card."""
    if not rows:
        empty_state(empty_message)
    else:
        st.markdown(feed_html(rows), unsafe_allow_html=True)


def alert_feed(rows, empty_message="No fraud alerts yet.", max_reasons=3):
    """Show alert cards, or an empty-state card."""
    if not rows:
        empty_state(empty_message)
    else:
        st.markdown(alert_feed_html(rows, max_reasons), unsafe_allow_html=True)


def security_indicators(cleaned):
    """Indicator pills for a manual transaction: [{'label', 'value', 'tone'}].

    Tone comes from the configured risk weights (config.RISK_WEIGHTS) and frequency limits.
    It is only a visual hint - the AI verdict is the model's prediction.
    """
    def tone_of(weight):
        return "safe" if weight <= 0 else ("warning" if weight < 1.0 else "danger")

    items = []
    names = {"otp_status": "OTP", "device_status": "Device", "time_context": "Time of day",
             "location_context": "Location"}
    for field, label in names.items():
        value = cleaned[field]
        items.append({"label": label, "value": value.replace("_", " "),
                      "tone": tone_of(config.RISK_WEIGHTS[field][value])})
    freq = cleaned[config.FREQ_COL]
    freq_tone = ("safe" if freq <= config.FREQ_FREE_LIMIT
                 else "warning" if freq < config.HIGH_FREQUENCY else "danger")
    items.append({"label": "Frequency (last hour)", "value": str(freq), "tone": freq_tone})
    return items


def show_indicators(items):
    """Render security indicator pills in one row."""
    columns = st.columns(len(items))
    for col, item in zip(columns, items):
        with col:
            st.markdown(f'<div class="fd-kpi-label">{html.escape(item["label"])}</div>'
                        f'{pill_html(item["value"], item["tone"])}', unsafe_allow_html=True)


# --------------------------------------------------------------------------- #
# More charts
# --------------------------------------------------------------------------- #
def risk_over_time(rows_oldest_first, threshold=None, title="Risk score over time"):
    """Scatter of every transaction's risk score (red = HIGH RISK) in time order."""
    if not rows_oldest_first:
        return _no_data_figure()
    df = pd.DataFrame(rows_oldest_first)
    x = list(range(1, len(df) + 1))
    colours = [THEME["danger"] if p == config.LABEL_HIGH_RISK else THEME["safe"] for p in df["prediction"]]
    fig = go.Figure(go.Scatter(x=x, y=df["risk_score"], mode="markers+lines", marker={"color": colours, "size": 6},
                               line={"color": "rgba(148,163,184,0.35)", "width": 1},
                               text=df["transaction_id"], hovertemplate="%{text}<br>risk %{y}<extra></extra>"))
    if threshold is not None:
        fig.add_hline(y=float(threshold) * 100, line_dash="dash", line_color=THEME["warning"],
                      annotation_text="threshold")
    fig.update_layout(title=title, xaxis_title="Transaction # in this session", yaxis_title="Risk score")
    fig.update_yaxes(range=[0, 100])
    return _style(fig)


def category_bar(counts, title, colour=None):
    """Plain bar chart of counts per category (for example alerts by device status)."""
    if not counts or sum(counts.values()) == 0:
        return _no_data_figure()
    labels = list(counts)
    fig = go.Figure(go.Bar(x=labels, y=[counts[k] for k in labels], marker_color=colour or THEME["primary"],
                           text=[counts[k] for k in labels], textposition="outside"))
    fig.update_layout(title=title, yaxis_title="Alerts")
    return _style(fig, 300)


def confusion_matrix_figure(cm, title="Confusion matrix"):
    """Heatmap of {'tn','fp','fn','tp'} (rows = actual, columns = predicted)."""
    z = [[cm["tn"], cm["fp"]], [cm["fn"], cm["tp"]]]
    fig = go.Figure(go.Heatmap(z=z, x=["Predicted normal", "Predicted fraud"], y=["Actual normal", "Actual fraud"],
                               text=z, texttemplate="%{text}", colorscale=[[0, THEME["secondary_background"]],
                                                                           [1, THEME["primary"]]],
                               showscale=False))
    fig.update_layout(title=title)
    fig.update_yaxes(autorange="reversed")
    return _style(fig, 320)


def elbow_figure(per_k):
    """K-Means inertia for each k (the 'elbow' chart)."""
    fig = go.Figure(go.Scatter(x=[r["k"] for r in per_k], y=[r["inertia"] for r in per_k], mode="lines+markers",
                               line={"color": THEME["primary"]}))
    fig.update_layout(title="K-Means inertia (elbow)", xaxis_title="k (clusters)", yaxis_title="Inertia")
    return _style(fig, 300)


def silhouette_figure(per_k, chosen_k=None):
    """Silhouette score for each k; the chosen k is highlighted."""
    colours = [THEME["safe"] if r["k"] == chosen_k else THEME["neutral"] for r in per_k]
    fig = go.Figure(go.Bar(x=[r["k"] for r in per_k], y=[r["silhouette"] for r in per_k], marker_color=colours,
                           text=[f"{r['silhouette']:.3f}" for r in per_k], textposition="outside"))
    fig.update_layout(title="Silhouette score by k (higher is better)", xaxis_title="k (clusters)",
                      yaxis_title="Silhouette")
    return _style(fig, 300)


def cluster_fraud_figure(clusters, overall_rate=None):
    """Fraud rate (%) inside each K-Means cluster, with the overall rate as a reference line."""
    fig = go.Figure(go.Bar(x=[f"Cluster {c['cluster']}" for c in clusters],
                           y=[c["fraud_rate"] * 100 for c in clusters], marker_color=THEME["warning"],
                           text=[f"{c['fraud_rate'] * 100:.2f}%" for c in clusters], textposition="outside"))
    if overall_rate is not None:
        fig.add_hline(y=overall_rate * 100, line_dash="dash", line_color=THEME["text"], annotation_text="overall")
    fig.update_layout(title="Fraud rate per cluster (labels used only to describe the clusters)",
                      yaxis_title="Fraud rate (%)")
    return _style(fig, 320)


# --------------------------------------------------------------------------- #
# Evaluation read-out, simulation helper, session predictor, small file helpers
# --------------------------------------------------------------------------- #
def evaluation_readout(ev):
    """Precision / recall / agreement from database.summary_stats()['synthetic_evaluation'].

    These compare the model with the hidden SYNTHETIC labels, not with real fraud.
    precision / recall are None when they cannot be computed (no positives yet).
    """
    tp, fp, fn, tn = ev["true_positive"], ev["false_positive"], ev["false_negative"], ev["true_negative"]
    return {"labelled_rows": ev["labelled_rows"],
            "precision": tp / (tp + fp) if tp + fp else None,
            "recall": tp / (tp + fn) if tp + fn else None,
            "agreement_pct": ev["agreement_pct"],
            "tp": tp, "fp": fp, "fn": fn, "tn": tn}


def advance_simulation(sim, now=None):
    """What the live fragment does on every refresh: create due transactions, but ONLY while
    the simulator is running. Paused, stopped and idle simulators generate nothing."""
    return sim.tick(now) if sim.state == "running" else []


def session_predictor(features):
    """Predictor used by the simulator: the real Track B model with the threshold override that
    the user chose in Settings (None = the model's saved threshold)."""
    return predict.predict_track_b_batch(features, threshold_override=st.session_state.get("threshold_override"))


def load_json(path):
    """Read a JSON file; returns None if it is missing or unreadable."""
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def clear_model_caches():
    """Forget loaded models everywhere (after retraining) so the new files are used."""
    from src import validation
    st.cache_resource.clear()
    predict.clear_cache()
    validation._read_ranges.cache_clear()
