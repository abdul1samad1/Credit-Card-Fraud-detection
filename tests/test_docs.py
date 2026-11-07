"""Checks that the documents exist and that the numbers they quote match the saved reports."""
import json
import re

import pandas as pd
import pytest

from src import config

DOCS = config.PROJECT_ROOT / "docs"
README = (config.PROJECT_ROOT / "README.md").read_text(encoding="utf-8")


def read(name):
    return (DOCS / name).read_text(encoding="utf-8")


def comparison(track):
    name = config.TRACK_A_COMPARISON_FILE if track == "A" else config.TRACK_B_COMPARISON_FILE
    return pd.read_csv(config.REPORTS_DIR / name)


def test_all_required_documents_exist():
    for name in ("ARCHITECTURE.md", "OPEN_DECISIONS.md", "REPORT.md", "VIVA_PREP.md", "TEAM_DIVISION.md",
                 "DEMO_SCRIPT.md"):
        assert (DOCS / name).stat().st_size > 1000, name
    assert (config.PROJECT_ROOT / "README.md").stat().st_size > 5000


def test_readme_has_required_sections():
    for heading in ("Architecture", "two-track design", "Folder structure", "Installation", "Dataset setup", "Training",
                    "Run the app", "Testing", "Lab concepts mapping", "Limitations", "Ethics and security"):
        assert heading.lower() in README.lower(), heading
    for text in ("NOT REAL BANK TRANSACTIONS", "venv\\Scripts\\Activate.ps1", "source venv/bin/activate",
                 "streamlit run app.py", "python -m src.train_model --track all", "creditcard.csv", "SYNTHETIC_FALLBACK"):
        assert text in README, text
    assert "@@" not in README                                   # all placeholders were filled


@pytest.mark.parametrize("track", ["A", "B"])
def test_readme_results_match_saved_reports(track):
    for _, row in comparison(track).iterrows():
        for column in ("val_pr_auc", "test_pr_auc", "test_precision", "test_recall", "test_f1"):
            assert f"{row[column]:.4f}" in README, (row["model"], column)


@pytest.mark.parametrize("track", ["A", "B"])
def test_report_results_match_saved_reports(track):
    report = read("REPORT.md")
    for _, row in comparison(track).iterrows():
        for column in ("threshold", "val_pr_auc", "val_f1", "test_pr_auc", "test_precision", "test_recall", "test_f1"):
            assert f"{row[column]:.4f}" in report, (row["model"], column)


def test_report_has_required_sections_and_placeholders():
    report = read("REPORT.md")
    for heading in ("Problem statement", "Objectives", "Architecture", "Datasets", "Preprocessing", "Algorithms",
                    "Hyperparameters", "Evaluation metrics", "Limitations", "Ethics"):
        assert heading in report, heading
    assert "```mermaid" in report and "Text version" in report
    assert "[WRITE NAMES HERE]" in report and "[INSERT SCREENSHOT]" in report
    km = json.loads((config.REPORTS_DIR / config.UNSUPERVISED_FILE).read_text(encoding="utf-8"))["kmeans"]
    assert f"{km['per_k'][km['chosen_k'] - 2]['silhouette']:.4f}" in report


def test_viva_prep_answers_every_brief_question_and_has_extras():
    viva = read("VIVA_PREP.md")
    required = ["complete architecture", "PR-AUC instead of accuracy", "SMOTE only on the training data", "two ML tracks",
                "OTP verification not guarantee safety", "thresholds selected using validation", "K-Means work",
                "Isolation Forest do", "synthetic data have limitations", "hidden-label leakage"]
    for question in required:
        assert question.lower() in viva.lower(), question
    questions = re.findall(r"^### \d+\. ", viva, flags=re.M)
    assert len(questions) >= 22                                 # 10 from the brief + at least 12 more
    for topic in ("F1", "Logistic Regression", "tuned Random Forest", "class_weight", "log1p", "handle_unknown",
                  "precision and recall", "explanations", "limit exceeded", "time accumulator", "98 fraud"):
        assert topic.lower() in viva.lower(), topic


def test_viva_numbers_match_saved_reports():
    viva = read("VIVA_PREP.md")
    a, b = comparison("A"), comparison("B")
    best = a[a["selected"]].iloc[0]
    for value in (best["test_pr_auc"], best["test_precision"], best["test_recall"], best["threshold"]):
        assert f"{value:.4f}" in viva
    for model in ("Random Forest (class weight)", "Logistic Regression (class weight)", "Random Forest (tuned)"):
        assert f"{a.loc[a['model'] == model, 'val_pr_auc'].iloc[0]:.4f}" in viva
    for value in b["val_pr_auc"]:
        assert f"{value:.4f}" in viva
    meta = json.loads((config.MODELS_DIR / config.TRACK_A_METADATA_FILE).read_text(encoding="utf-8"))
    assert str(meta["splits"]["validation"]["fraud"]) in viva and f"{meta['tuning']['cv_best_pr_auc']:.4f}" in viva


def test_team_division_and_demo_script():
    team = read("TEAM_DIVISION.md")
    for role in ("ML and model evaluation", "Dataset and simulator", "Streamlit frontend and dashboard",
                 "Testing, documentation and presentation", "Team of two"):
        assert role in team, role
    demo = read("DEMO_SCRIPT.md")
    for page in ("Overview", "Manual Testing", "Live Simulation", "Fraud Alerts", "Model Performance"):
        assert page in demo
    assert "If something goes wrong" in demo
