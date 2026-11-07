"""Settings: decision threshold, suspicious share, retraining, data deletion, dataset status, limitations."""
import datetime

import streamlit as st

from src import config, database, train_model, ui

ui.page_header("Settings", "Controls that change how the app behaves, and the status of data and models.")
state = st.session_state
sim = state.simulator
status = ui.model_status()


# ======================= 1. decision threshold =======================
def set_threshold():
    state.threshold_override = round(float(state.w_threshold), 2)


def reset_threshold():
    state.threshold_override = None
    state.w_threshold = round(float(status["B"]["threshold"]), 2)   # slider jumps back to the default


st.subheader("Decision threshold (Track B)")
if status["B"]["available"]:
    default = status["B"]["threshold"]
    if "w_threshold" not in state:
        state.w_threshold = round(default, 2) if state.threshold_override is None else state.threshold_override
    st.slider("Flag a transaction as HIGH RISK when its probability is at least", 0.01, 0.99, step=0.01,
              key="w_threshold", on_change=set_threshold)
    st.button("Reset to model default", key="reset_threshold", on_click=reset_threshold)
    if state.threshold_override is None:
        st.caption(f"Using the model default threshold {default:.4f} (chosen on the validation set).")
    else:
        st.caption(f"Override active: {state.threshold_override:.2f} (model default is {default:.4f}). "
                   "It applies to Manual Testing and the Live Simulation. A lower threshold raises more alerts.")
else:
    ui.empty_state("The Track B model is not available.")

# ======================= 2. suspicious share =======================
st.subheader("Simulation: suspicious share")


def set_share():
    state.sim_suspicious_share = float(state.w_share)
    sim.set_suspicious_share(state.sim_suspicious_share)             # the simulator uses it for the next transactions


st.slider("Share of simulated transactions that look suspicious", 0.0, 1.0, value=float(state.sim_suspicious_share),
          step=0.05, key="w_share", on_change=set_share, format="%.2f")
st.caption("Higher values create more suspicious-looking transactions (new device, foreign location, night ...), "
           "so more alerts appear. The model still decides every prediction.")

# ======================= 3. retraining =======================
st.subheader("Retraining")
if st.button("Retrain Track B model now", key="retrain_b", type="primary"):
    with st.spinner("Retraining Track B (takes a few seconds)..."):
        result = train_model.run_track_b(fast=False)
        train_model.write_training_report()
        ui.clear_model_caches()                                      # the new model files are used from now on
    best = result["results"][result["selected"]]
    st.success(f"Retrained. Selected model: {result['selected']} (took {result['elapsed']:.1f} s).")
    ui.kpi_row([
        {"label": "Validation PR-AUC", "value": f"{best['validation']['pr_auc']:.4f}"},
        {"label": "Test PR-AUC", "value": f"{best['test']['pr_auc']:.4f}"},
        {"label": "Test precision", "value": f"{best['test']['precision']:.4f}"},
        {"label": "Test recall", "value": f"{best['test']['recall']:.4f}"},
        {"label": "Threshold", "value": f"{best['threshold']:.4f}"},
    ])
st.markdown("**Track A** is not retrained from the app: full training on the 285,000-row Kaggle file takes about "
            "15 minutes and would freeze the web page. Run this in a terminal instead, then reload the app:")
st.code("python -m src.train_model --track A", language="bash")

# ======================= 4. data deletion =======================
st.subheader("Delete stored data")


def ask_delete():
    state.confirm_delete_data = True


def cancel_delete():
    state.confirm_delete_data = False


def confirm_delete():
    state.deleted_count = database.count_transactions()
    database.reset_database(confirm=True)
    sim.reset(confirm=True)                       # keep the simulator counters consistent with the empty database
    state.confirm_delete_data = False


st.button("Delete all transactions", key="delete_all", on_click=ask_delete)
if state.confirm_delete_data:
    st.warning("This permanently deletes ALL stored transactions (manual and simulated) and their synthetic labels, "
               "and resets the simulator. Models are not touched.")
    yes, no, _ = st.columns([1, 1, 3])
    yes.button("Yes, delete everything", key="delete_yes", on_click=confirm_delete, type="primary", width="stretch")
    no.button("Cancel", key="delete_no", on_click=cancel_delete, width="stretch")
if state.get("deleted_count") is not None:
    st.success(f"Deleted {state.deleted_count:,} transactions.")
    state.deleted_count = None

# ======================= 5. dataset and model status =======================
st.subheader("Dataset and model status")
kaggle = config.KAGGLE_CSV_PATH
st.markdown(f"**Kaggle file** `{kaggle}`: " + (f"present ({kaggle.stat().st_size / 1e6:.1f} MB)" if kaggle.exists()
                                               else "NOT present - Track A uses the synthetic fallback"))
rows = []
for track, label, meta_file in (("A", "Track A (Kaggle V1-V28)", config.TRACK_A_METADATA_FILE),
                                ("B", "Track B (behavioural)", config.TRACK_B_METADATA_FILE)):
    meta = ui.load_json(config.get_models_dir() / meta_file)
    if meta is None:
        rows.append({"Track": label, "Data source": "-", "Model": "not trained", "Trained": "-", "Rows (train/val/test)": "-"})
        continue
    s = meta["splits"]
    rows.append({"Track": label, "Data source": meta["data_source"], "Model": meta["selected_model"],
                 "Trained": meta["training_date"][:19],
                 "Rows (train/val/test)": f"{s['train']['rows']:,} / {s['validation']['rows']:,} / {s['test']['rows']:,}"})
st.dataframe(rows, width="stretch", hide_index=True)

files = []
for name in (config.TRACK_A_MODEL_FILE, config.TRACK_B_MODEL_FILE, config.ISOLATION_FOREST_FILE, config.KMEANS_FILE,
             config.TRACK_A_METADATA_FILE, config.TRACK_B_METADATA_FILE):
    path = config.get_models_dir() / name
    files.append({"Model file": name, "Present": "yes" if path.exists() else "NO",
                  "Size (KB)": round(path.stat().st_size / 1024, 1) if path.exists() else 0,
                  "Modified": datetime.datetime.fromtimestamp(path.stat().st_mtime).strftime("%Y-%m-%d %H:%M")
                  if path.exists() else "-"})
st.dataframe(files, width="stretch", hide_index=True)
st.caption(f"Database: {database.get_db_path()} ({database.count_transactions():,} transactions)")

# ======================= 6. limitations =======================
st.subheader("Project limitations")
st.markdown(f"""
- **This is an academic prototype, NOT a real banking system.** No real bank, payment or customer account is connected.
- **Track B uses synthetic data.** Its fraud labels come from a noisy formula we wrote, so its scores do not show
  real-world performance.
- **Track A uses anonymised PCA features (V1-V28).** Individual inputs have no human meaning, so only limited
  explanations are possible, and Track A cannot take human-friendly inputs such as OTP or device.
- **Explanations are approximate.** They replace one feature at a time, so risk that comes only from a
  combination of features is shared between them.
- **Single split and seed.** Metrics come from one train/validation/test split; there are no confidence intervals,
  and the test set contains only about 100 fraud cases.
- **Tested environment:** Python 3.14 and pandas 3.x only. Other versions (3.10-3.12, pandas 2.x) are untested.
- **Credit-limit checking is a separate rule** and never changes the AI prediction.
""")
