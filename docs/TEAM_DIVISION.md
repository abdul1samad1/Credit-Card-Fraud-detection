# Team Division

Every person should be able to run the whole project, but each one **owns** a part and can explain
its files line by line in the viva. The four parts follow the data: *data -> model -> app -> proof*.

## Team of four

| Student | Area | Files they own and must be able to explain | Questions they should handle |
|---|---|---|---|
| **1. ML and model evaluation** | Training, comparing and judging models | `src/train_model.py`, `src/preprocessing.py`, `reports/*.json`, `reports/*.csv`, `reports/training_report.md`, `pages/model_performance.py` | Why PR-AUC? Why SMOTE only on training data? Why this threshold? Why did the tuned forest lose? How does K-Means / Isolation Forest work? |
| **2. Dataset and simulator** | Data, synthetic data, the live generator, the database | `src/config.py`, `src/data_loader.py`, `src/synthetic_data.py`, `src/simulator.py`, `src/database.py` | What is in the Kaggle data? How are Track B labels made? What is the hidden label and where is it stored? What does the time accumulator do? |
| **3. Streamlit frontend and dashboard** | Everything the user sees | `app.py`, `src/ui.py`, `.streamlit/config.toml`, all seven files in `pages/` | How does `st.navigation` work? What is `st.fragment`? Why is the simulator kept in `session_state`? How does a preset fill the form? |
| **4. Testing, documentation and presentation** | Proving it works and explaining it | everything in `tests/`, `README.md`, `docs/*`, `PROGRESS.md`, `pytest.ini`, `src/validation.py`, `src/predict.py` | What do the 19 required scenarios prove? How are explanations computed? What can and can't be verified? Run the demo. |

Shared by everyone: `docs/ARCHITECTURE.md` and `docs/VIVA_PREP.md` (read both before the viva).

## Team of two

| Student | Area | Files they own and must be able to explain |
|---|---|---|
| **A. Data + models + backend** | Everything up to a saved model and a prediction | `src/config.py`, `src/data_loader.py`, `src/synthetic_data.py`, `src/preprocessing.py`, `src/train_model.py`, `src/validation.py`, `src/predict.py`, `src/database.py`, `src/simulator.py`, the `reports/` and `models/` folders, and the tests for these modules (`test_data_loader`, `test_synthetic_data`, `test_preprocessing`, `test_train_model`, `test_validation`, `test_predict`, `test_database`, `test_simulator`) |
| **B. App + testing + documents** | Everything the user sees, and the proof | `app.py`, `src/ui.py`, `pages/*`, `.streamlit/config.toml`, `tests/test_ui.py`, `test_app*.py`, `test_page_*.py`, `test_required_scenarios.py`, `README.md`, `docs/*` |

**Hand-over points** (so both people understand the middle of the system): A explains to B what
`predict_track_b()` returns and what the `transactions` table stores; B shows A which page uses each of
those. Both read `docs/ARCHITECTURE.md` and practise the demo in `docs/DEMO_SCRIPT.md`.

## Suggested way to prepare together

1. Everyone runs `python -m pytest tests/test_required_scenarios.py -v` and reads the 19 test names.
2. Everyone practises one question from every other person's list.
3. One person drives the demo while another answers the teacher's questions about it.
