# PROGRESS (rule 20 — read this first in a new chat)

**Project:** AI-Based Credit Card Fraud Detection & Simulated Real-Time Monitoring System (university project).
**Spec:** `../MASTER_PROMPT.md` (7 phases, strict rules; work ONE phase at a time, stop for approval after each).

## Current phase
**PROJECT COMPLETE** - Phase 7 (testing, documentation, final delivery) is done. All seven phases have been
implemented; Phase 7 awaits the user's final approval. Nothing further is planned.

## What exists (all phases)
- Code: `src/` (config, data_loader, synthetic_data, preprocessing, train_model, validation, predict, database, simulator, ui),
  `app.py` + `pages/` (7 full pages), `.streamlit/config.toml`.
- Trained assets: `models/` (Track A best model, Isolation Forest, K-Means, Track B model + metadata), `reports/`, `data/track_a_holdout_sample.csv`.
- Docs: README.md, docs/ARCHITECTURE.md, REPORT.md, VIVA_PREP.md, TEAM_DIVISION.md, DEMO_SCRIPT.md, OPEN_DECISIONS.md.
- Tests: 307, including `tests/test_required_scenarios.py` (the 19 scenarios) and `tests/test_docs.py` (docs match saved reports).

## Phase 7 facts
- Rule-19 fixes: tests no longer depend on unseeded randomness (`FRAUD_SIM_SEED`, `config.get_sim_seed()`, set by conftest); each manual preset shows a description (`config.MANUAL_PRESET_DESCRIPTIONS`); `write_training_report` skips a track with missing result files (found during the memory measurement).
- Full suite with `-W error`: 307 passed, 3 runs in a row (145 s, 145 s, 155 s). Also 307 passed in a brand-new venv built only from requirements.txt (Python 3.14.7). Python 3.11/3.12 do NOT exist on this machine (only 3.14 via `py -0p`): untested.
- Full Track A training: 757 s (earlier run 879 s); peak memory about 425 MB (OS peak working set), 400-410 MB by sampling. Track B ~6 s.
- Real headless server: /_stcore/health = ok, / = 200 (inside the test suite, also in the fresh venv).
- RESET keeps stored rows (approved by user in Phase 6).

## Not verified (be honest in the viva)
- Python 3.10-3.12 and pandas 2.x; live browser refresh and visual look by eye; real-world fraud performance.

## Run / test cheat-sheet
`venv\Scripts\Activate.ps1` -> `streamlit run app.py` | `python -m pytest -W error -q` | `python -m src.train_model --track all`

## Key decisions
- Two separate ML tracks (A: Kaggle V1–V28; B: synthetic behavioural). Never merged.
- Credit-limit check is rule-based, separate from models.
- Hidden synthetic label stored separately; never a model input.
- 60/20/20 stratified split; SMOTE on train only; thresholds and model choice on validation PR-AUC; test set only for final report.
- Never invent metrics.

## Environment (actual)
- Only Python 3.14.7 exists on this machine (target was 3.10–3.12). requirements use minimum versions that still support 3.10.
- Installed: pandas 3.1.1, numpy 2.5.4, scikit-learn 1.9.1, imbalanced-learn 0.14.2, streamlit 1.67.0, plotly 7.1.0, joblib 1.6.0, pytest 9.2.0, sqlite3 3.50.4. `pip check`: no broken requirements.
- Code must stay compatible with pandas 2.x and 3.x (avoid chained assignment, don't rely on default string dtype).
- Activate: `venv\Scripts\Activate.ps1`.

## Change after completion
- Removed the large amber disclaimer banner from the top of all pages. The short muted line "Academic prototype, NOT REAL BANK TRANSACTIONS" stays in the sidebar (`config.DISCLAIMER_SHORT`), and the Live Simulation page keeps its own label above the feed. Tests, README and docs updated; 307 tests pass with `-W error`.
