"""Model performance: shows ONLY the real results saved by src/train_model.py (reports/ and models/)."""
import pandas as pd
import streamlit as st

from src import config, predict, ui

ui.page_header("Model Performance", "Results of the saved training run. Nothing here is typed in by hand.")

reports = config.get_reports_dir()
models = config.get_models_dir()
NEED_TRAINING = f"No saved results found. Run `{ui.TRAIN_COMMAND}` and reload this page."


def load_track(track):
    """Return (metadata, metrics, comparison table) for 'A' or 'B', or None if files are missing."""
    meta_file = config.TRACK_A_METADATA_FILE if track == "A" else config.TRACK_B_METADATA_FILE
    metrics_file = config.TRACK_A_METRICS_FILE if track == "A" else config.TRACK_B_METRICS_FILE
    table_file = config.TRACK_A_COMPARISON_FILE if track == "A" else config.TRACK_B_COMPARISON_FILE
    meta, metrics = ui.load_json(models / meta_file), ui.load_json(reports / metrics_file)
    table_path = reports / table_file
    if meta is None or metrics is None or not table_path.exists():
        return None
    return meta, metrics, pd.read_csv(table_path)


def why_selected(meta, table):
    """One sentence explaining the choice (read from the comparison table)."""
    sup = table[table["type"] == "supervised"].sort_values("val_pr_auc", ascending=False)
    best = sup.iloc[0]
    text = (f"{meta['selected_model']} was selected because it has the highest validation PR-AUC "
            f"({best['val_pr_auc']:.4f}) among {len(sup)} supervised models")
    if len(sup) > 1:
        text += f"; the runner-up is {sup.iloc[1]['model']} ({sup.iloc[1]['val_pr_auc']:.4f})"
    return text + ". The test set was not used for this choice."


def render_track(track):
    loaded = load_track(track)
    if loaded is None:
        ui.empty_state(NEED_TRAINING)
        return
    meta, metrics, table = loaded

    if meta["data_source"] == config.DATA_SOURCE_FALLBACK:
        st.error("## DEMO DATA WARNING\nTrack A was trained on the SYNTHETIC FALLBACK dataset, **not** the Kaggle "
                 "data. These results only demonstrate the pipeline.")
    if meta.get("fast_mode"):
        st.warning("These results come from a FAST-MODE run (reduced data). Run the full training for final results.")
    if track == "B":
        st.info("Track B labels are SYNTHETIC (generated with a noisy risk formula). The scores show that the pipeline "
                "works, not how it would perform on real fraud.")

    selected = metrics["models"][meta["selected_model"]]
    test = selected["test"]
    st.markdown(f"**Selected model: {meta['selected_model']}** &nbsp; trained {meta['training_date'][:19]} &nbsp; "
                f"data: `{meta['data_source']}`", unsafe_allow_html=True)
    st.write(why_selected(meta, table))
    ui.kpi_row([
        {"label": "Threshold", "value": f"{meta['threshold']:.4f}", "note": "max F1 on validation"},
        {"label": "Test PR-AUC", "value": f"{test['pr_auc']:.4f}"},
        {"label": "Test precision", "value": f"{test['precision']:.4f}"},
        {"label": "Test recall", "value": f"{test['recall']:.4f}"},
        {"label": "Test F1", "value": f"{test['f1']:.4f}"},
    ])
    st.write("")
    st.subheader("All models compared")
    st.dataframe(table, width="stretch", hide_index=True)
    st.caption("Models are chosen on validation PR-AUC. Test columns are for final reporting only. "
               "Accuracy is not shown because it is misleading when fraud is rare.")

    left, right = st.columns(2)
    with left:
        st.plotly_chart(ui.confusion_matrix_figure(test["confusion_matrix"], "Confusion matrix (test set)"),
                        width="stretch")
    with right:
        show_all = st.checkbox("Show every model's curve", key=f"pr_all_{track}")
        st.plotly_chart(ui.pr_curve_figure(track, show_all=show_all, reports_dir=reports), width="stretch")
    splits = " | ".join(f"{k}: {v['rows']:,} rows, {v['fraud_rate']:.3%} fraud" for k, v in meta["splits"].items())
    st.caption(f"Splits - {splits}")


def render_holdout():
    """Button: score the saved held-out Kaggle sample with the Track A model."""
    st.subheader("Held-out Kaggle sample")
    st.caption("200 rows saved from the TEST split. The model never trained on them.")
    if st.button("Score held-out Kaggle sample", key="score_holdout"):
        path = config.DATA_DIR / config.HOLDOUT_SAMPLE_FILE
        if not path.exists():
            st.error(f"{path.name} not found. Run `{ui.TRAIN_COMMAND}` first.")
            return
        sample = pd.read_csv(path)
        try:
            scored = predict.predict_track_a(sample)
        except predict.ModelNotFoundError as exc:
            st.error(str(exc))
            return
        out = pd.DataFrame({"Time": sample["Time"], "Amount": sample["Amount"],
                            "risk_score": scored["risk_score"], "prediction": scored["prediction"],
                            "true Class (1 = fraud)": sample["Class"]})
        flagged = scored["prediction"] == config.LABEL_HIGH_RISK
        fraud = sample["Class"] == 1
        caught, missed, false_alarms = int((flagged & fraud).sum()), int((~flagged & fraud).sum()), \
            int((flagged & ~fraud).sum())
        ui.kpi_row([
            {"label": "Rows scored", "value": len(sample)},
            {"label": "Real frauds in sample", "value": int(fraud.sum())},
            {"label": "Frauds caught", "value": caught, "tone": "safe"},
            {"label": "Frauds missed", "value": missed, "tone": "danger"},
            {"label": "False alarms", "value": false_alarms, "tone": "warning"},
        ])
        st.caption(scored.attrs["note"])
        st.dataframe(out, width="stretch", hide_index=True)


def render_unsupervised():
    uns = ui.load_json(reports / config.UNSUPERVISED_FILE)
    if uns is None:
        ui.empty_state(NEED_TRAINING)
        return
    st.info("Unsupervised methods are analysis tools. Isolation Forest and K-Means never see the fraud labels while "
            "fitting, and K-Means is not the deployed classifier.")
    km, iso = uns["kmeans"], uns["isolation_forest"]

    st.subheader("K-Means clustering")
    left, right = st.columns(2)
    with left:
        st.plotly_chart(ui.elbow_figure(km["per_k"]), width="stretch")
    with right:
        st.plotly_chart(ui.silhouette_figure(km["per_k"], km["chosen_k"]), width="stretch")
    st.markdown(f"**Chosen k = {km['chosen_k']}.** {km['reason']}")
    st.dataframe(pd.DataFrame(km["per_k"]), width="stretch", hide_index=True)
    st.plotly_chart(ui.cluster_fraud_figure(km["cluster_fraud_rates"], km["overall_train_fraud_rate"]), width="stretch")
    st.dataframe(pd.DataFrame(km["cluster_fraud_rates"]), width="stretch", hide_index=True)

    st.subheader("Isolation Forest compared with the supervised model")
    rows = [{"model": "Isolation Forest (unsupervised)", "split": s, **{k: round(iso[s][k], 4) for k in
             ("pr_auc", "precision", "recall", "f1")}} for s in ("validation", "test")]
    track_a = load_track("A")
    if track_a:
        meta, metrics, _ = track_a
        best = metrics["models"][meta["selected_model"]]
        rows += [{"model": f"{meta['selected_model']} (supervised)", "split": s, **{k: round(best[s][k], 4) for k in
                 ("pr_auc", "precision", "recall", "f1")}} for s in ("validation", "test")]
    st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)
    st.caption("Isolation Forest only looks for unusual rows, so it is much weaker than a model trained on labels.")


tab_a, tab_b, tab_u = st.tabs(["Track A - Kaggle data", "Track B - behavioural data", "Unsupervised"])
with tab_a:
    render_track("A")
    render_holdout()
with tab_b:
    render_track("B")
with tab_u:
    render_unsupervised()
