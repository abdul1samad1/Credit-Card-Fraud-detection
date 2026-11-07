"""Manual transaction testing: enter a transaction, get the model's assessment.

Flow: form -> validate_transaction (errors block, warnings do not) -> real Track B model ->
separate credit-limit rule -> show result -> save to the database with source "manual".
"""
import streamlit as st

from src import config, database, predict, ui, validation

ui.page_header("Manual Transaction Testing",
               "Enter a transaction (it does not need to be in the training data) and let the trained model assess it.")

if not ui.models_ready("B"):
    ui.empty_state("The Track B model is not available, so transactions cannot be tested yet.")
    st.stop()

state = st.session_state
FIELDS = {"amount": "mt_amount", "available_limit": "mt_limit", "otp_status": "mt_otp", "device_status": "mt_device",
          "time_context": "mt_time", "location_context": "mt_location", "txn_frequency": "mt_freq"}
LABELS = {"verified": "Verified", "not_verified": "Not verified", "not_required": "Not required",
          "known": "Known device", "new": "New device", "unusual": "Unusual device",
          "day": "Day (06:00-17:59)", "evening": "Evening (18:00-23:59)", "night": "Night (00:00-05:59)",
          "usual": "Usual location", "new_city": "New city", "foreign": "Foreign location"}


def apply_preset(name):
    """Button callback: copy a preset into the form widgets (runs before the page re-draws)."""
    for field, key in FIELDS.items():
        state[key] = config.MANUAL_PRESETS[name][field]
    state["mt_timestamp"] = ""


# First visit: start with the "Normal purchase" preset.
if "mt_amount" not in state:
    apply_preset("Normal purchase")
state.setdefault("mt_timestamp", "")

# ---- presets (outside the form, because buttons inside a form cannot run callbacks) ----
st.markdown("**Quick presets** - click one to fill the form, then press *Assess transaction*.")
names = list(config.MANUAL_PRESETS)
for row_names in (names[:4], names[4:]):
    for col, name in zip(st.columns(4), row_names):
        description = config.MANUAL_PRESET_DESCRIPTIONS[name]
        col.button(name, key=f"preset_{name}", on_click=apply_preset, args=(name,), help=description,
                   width="stretch")
        col.caption(description)                           # which factors the preset combines

# ---- the form ----
with st.form("manual_form"):
    c1, c2, c3 = st.columns(3)
    c1.number_input("Amount", key="mt_amount", step=10.0, format="%.2f", help="Transaction amount (must be > 0)")
    c1.number_input("Available credit limit", key="mt_limit", step=100.0, format="%.2f")
    c1.number_input("Transactions in the last hour", key="mt_freq", step=1, help="Whole number, 0 or more")
    c2.selectbox("OTP status", config.CATEGORY_VALUES["otp_status"], key="mt_otp", format_func=LABELS.get)
    c2.selectbox("Device familiarity", config.CATEGORY_VALUES["device_status"], key="mt_device",
                 format_func=LABELS.get)
    c3.selectbox("Time context", config.CATEGORY_VALUES["time_context"], key="mt_time", format_func=LABELS.get)
    c3.selectbox("Location context", config.CATEGORY_VALUES["location_context"], key="mt_location",
                 format_func=LABELS.get)
    c3.text_input("Demo timestamp (optional)", key="mt_timestamp", placeholder="2025-01-31 14:30:00",
                  help="Only recorded with the transaction; leave empty to use the current time.")
    submitted = st.form_submit_button("Assess transaction", type="primary")

if not submitted:
    st.caption("The result appears here after you press *Assess transaction*.")
    st.stop()

# ---- 1. validate ----
raw = {field: state[key] for field, key in FIELDS.items()}
raw["timestamp"] = state["mt_timestamp"]
check = validation.validate_transaction(raw)

for warning in check.warnings:
    st.warning(warning)                                   # warnings never block the prediction
if not check.is_valid:
    for error in check.errors:
        st.error(error)
    st.info("Fix the problems above and press *Assess transaction* again. Nothing was saved.")
    st.stop()

# ---- 2. predict (real model) and credit-limit rule (separate) ----
cleaned = check.cleaned_values
result = predict.predict_track_b(cleaned, threshold_override=state.threshold_override)
limit_status = validation.check_credit_limit(cleaned["amount"], cleaned["available_limit"])

# ---- 3. save ----
transaction_id = database.insert_transaction({
    "timestamp": cleaned.get("timestamp"),
    "amount": cleaned["amount"], "available_limit": cleaned["available_limit"],
    "otp_status": cleaned["otp_status"], "device_status": cleaned["device_status"],
    "time_context": cleaned["time_context"], "location_context": cleaned["location_context"],
    "txn_frequency": cleaned["txn_frequency"], "limit_status": limit_status,
    "prediction": result["prediction"], "risk_score": result["risk_score"], "probability": result["probability"],
    "threshold": result["threshold"], "explanations": result["explanations"], "source": config.SOURCE_MANUAL,
})

# ---- 4. show ----
st.divider()
left, middle, right = st.columns([1, 1, 1])
with left:
    st.markdown("**AI prediction**")
    st.markdown(f'<div style="font-size:1.6rem">{ui.badge_html(result["prediction"])}</div>', unsafe_allow_html=True)
    st.write("")
    ui.kpi_row([{"label": "Probability", "value": f"{result['probability']:.4f}"},
                {"label": "Threshold used", "value": f"{result['threshold']:.4f}",
                 "note": "override from Settings" if state.threshold_override is not None else "model default"}])
with middle:
    st.plotly_chart(ui.risk_gauge(result["risk_score"], result["threshold"]), width="stretch")
with right:
    st.markdown("**Credit-limit check** (a separate rule, not part of the AI)")
    st.markdown(f'<div style="font-size:1.6rem">{ui.badge_html(limit_status)}</div>', unsafe_allow_html=True)
    st.caption(f"Amount {cleaned['amount']:,.2f} vs available credit {cleaned['available_limit']:,.2f}.")
    st.caption(f"Saved as {transaction_id}")

st.markdown("**Security indicators**")
ui.show_indicators(ui.security_indicators(cleaned))

st.markdown("**Why this score?** (model-based: each feature is replaced by its usual value and re-scored)")
if result["explanations"]:
    for item in result["explanations"]:
        st.markdown(f"- {item['text']}")
else:
    st.write("No single feature raised the risk noticeably.")
if result["otp_note"]:
    st.info(result["otp_note"])
