"""Transaction history: search, filters, pagination, CSV export and details of one transaction."""
import math

import streamlit as st

from src import config, database, ui

ui.page_header("Transaction History", "Search, filter and export every stored transaction.")

ALL = "All"

# ---- search and filters ----
search = st.text_input("Search (transaction ID, amount, status, reason ...)", key="th_search")
f1, f2, f3, f4, f5 = st.columns(5)
prediction = f1.selectbox("Prediction", [ALL, config.LABEL_SAFE, config.LABEL_HIGH_RISK], key="th_prediction")
source = f2.selectbox("Source", [ALL, config.SOURCE_MANUAL, config.SOURCE_SIMULATION], key="th_source")
limit_status = f3.selectbox("Credit limit", [ALL, config.LIMIT_WITHIN, config.LIMIT_EXCEEDED], key="th_limit")
otp = f4.selectbox("OTP status", [ALL] + config.CATEGORY_VALUES["otp_status"], key="th_otp")
device = f5.selectbox("Device", [ALL] + config.CATEGORY_VALUES["device_status"], key="th_device")
g1, g2, g3 = st.columns(3)
session_id = g1.text_input("Session ID (exact)", key="th_session", placeholder="SIM-20250101-120000-ab12")
date_from = g2.date_input("From date", value=None, key="th_from")
date_to = g3.date_input("To date", value=None, key="th_to")


def pick(value):
    return None if value == ALL else value


# Only filters that are set are passed on; the database turns them into a parameterised WHERE clause.
filters = {"prediction": pick(prediction), "source": pick(source), "limit_status": pick(limit_status),
           "otp_status": pick(otp), "device_status": pick(device), "session_id": session_id.strip() or None,
           "date_from": date_from, "date_to": date_to, "text": search.strip() or None}
filters = {k: v for k, v in filters.items() if v is not None}

total = database.count_transactions(**filters)
if database.count_transactions() == 0:
    ui.empty_state("No transactions stored yet. Use Manual Testing or the Live Simulation first.")
    st.stop()

# ---- pagination ----
p1, p2, p3 = st.columns([1, 1, 3])
page_size = p1.selectbox("Rows per page", [10, 25, 50, 100], index=1, key="th_size")
pages = max(1, math.ceil(total / page_size))
page = p2.number_input("Page", min_value=1, max_value=pages, value=1, step=1, key="th_page")
p3.markdown(f"**{total:,}** matching transactions - page {min(page, pages)} of {pages}")

rows = database.filter_transactions(limit=page_size, offset=(int(page) - 1) * page_size, **filters)
ui.transactions_table(rows, "No transactions match these filters.")

# ---- CSV export of ALL currently filtered rows (the synthetic labels are never included) ----
if total:
    st.download_button("Download filtered rows as CSV", data=database.export_csv_text(**filters),
                       file_name="transactions_filtered.csv", mime="text/csv", key="th_download", on_click="ignore")

# ---- details ----
st.subheader("Transaction details")
if rows:
    chosen = st.selectbox("Select a transaction on this page", [r["transaction_id"] for r in rows], key="th_detail")
    detail = next(r for r in rows if r["transaction_id"] == chosen)
    left, right = st.columns(2)
    with left:
        st.markdown(f"{ui.badge_html(detail['prediction'])} &nbsp; {ui.badge_html(detail['limit_status'])}",
                    unsafe_allow_html=True)
        fields = {k: v for k, v in detail.items() if k != "explanations"}
        st.dataframe([{"field": k, "value": str(v)} for k, v in fields.items()], width="stretch", hide_index=True)
    with right:
        st.markdown("**Model-based reasons**")
        if detail["explanations"]:
            for item in detail["explanations"]:
                st.markdown(f"- {item['text']}")
        else:
            st.write("No reasons stored (SAFE transactions are not explained in batch mode).")
else:
    st.caption("No transaction to show on this page.")
