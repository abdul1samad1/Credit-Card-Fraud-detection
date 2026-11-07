# AI-Based Credit Card Fraud Detection & Real-Time Transaction Monitoring System

> **ACADEMIC PROTOTYPE - NOT REAL BANK TRANSACTIONS.**
> This project does not connect to any bank, process real payments or touch real customer accounts.
> Every simulated transaction is made up by our own generator.

A university Machine Learning project (BS Artificial Intelligence). It is a small "bank security desk" that
decides whether a credit-card transaction looks **SAFE** or **HIGH RISK**, in two ways:

1. **Manual testing** - type in a transaction (amount, OTP, device, time, location, frequency) and get a risk
   score, a credit-limit check and a plain-English explanation.
2. **Live simulation** - the app invents fake transactions at 1, 2 or 5 per second, sends each one through the
   trained model, and updates a dashboard with alerts and charts. START / PAUSE / RESUME / STOP / RESET all work.

The predictions come from **real trained scikit-learn models**. Nothing is random or hard-coded.

---

## Contents
1. [Architecture](#architecture) 2. [Two-track design](#the-two-track-design-and-why) 3. [Folder structure](#folder-structure)
4. [Installation](#installation) 5. [Dataset setup](#dataset-setup) 6. [Training](#training) 7. [Run the app](#run-the-app)
8. [Testing](#testing) 9. [Results](#results-from-the-saved-reports) 10. [Lab concepts](#lab-concepts-mapping)
11. [Limitations](#limitations) 12. [Ethics and security](#ethics-and-security) 13. [Settings you can change](#environment-variables)

---

## Architecture

```
+----------------------------------------------------------------+
|  7. STREAMLIT UI    app.py   pages/ (7 pages)   src/ui.py      |
+----------------------------------------------------------------+
        | uses                                     ^ reads
        v                                          |
+----------------+    +------------------+    +-------------------+
| 6. SIMULATOR   |--->| 4. PREDICTION    |    | 5. DATABASE       |
| simulator.py   |    | predict.py       |--->| database.py       |
| state machine  |    | validation.py    |    | SQLite            |
+----------------+    +------------------+    +-------------------+
        |                      ^ loads saved models
        v                      |
+----------------+    +------------------+    +-------------------+
| 1. DATA        |--->| 2. PREPROCESSING |--->| 3. TRAINING       |
| data_loader.py |    | preprocessing.py |    | train_model.py    |
| synthetic_data |    +------------------+    | -> models/ reports/|
+----------------+                            +-------------------+
```

| Layer | What it does |
|---|---|
| Data | Loads the Kaggle file (Track A) or a labelled fallback; generates synthetic behavioural data (Track B). |
| Preprocessing | Scaling, `log1p`, one-hot encoding. Always fitted on training rows only. |
| Training | Splits 60/20/20, trains and compares models, picks the best on validation PR-AUC, saves everything. |
| Prediction / validation | Checks the input, scores it with the saved model, builds the risk score and the explanation. The credit-limit check is a separate rule. |
| Database | SQLite table of all transactions; the hidden synthetic label lives in its own table. |
| Simulator | Creates transactions over time with a state machine (idle, running, paused, stopped). |
| Streamlit UI | Seven pages, session state, live refresh with `st.fragment`. |

More detail: `docs/ARCHITECTURE.md`.

## The two-track design and why

| | **Track A** | **Track B** |
|---|---|---|
| Data | European credit-card data from Kaggle (Time, Amount, V1-V28, Class) | Synthetic behavioural data (amount, OTP, device, time, location, frequency) |
| Purpose | Compare real algorithms honestly: logistic regression, random forest, SMOTE, tuning, Isolation Forest, K-Means | Power the manual form and the live simulator |
| Why | V1-V28 are anonymous PCA numbers. Nobody can type "OTP verified" into them. | Human-friendly columns, but the labels come from our own formula, so it is only a demonstration |

They are **never merged**: the columns mean different things, so each track has its own model, pipeline, metrics
and explanations. The **credit-limit check** is a plain rule (`amount > available credit`) and is not a model feature.
The hidden synthetic label is never an input of any model.

## Folder structure

```
fraud-detection-system/
├── app.py                    start here: streamlit run app.py
├── requirements.txt
├── pytest.ini
├── README.md   PROGRESS.md
├── .streamlit/config.toml    dark theme
├── pages/                    the 7 pages
│   ├── overview.py   manual_testing.py   live_simulation.py   transaction_history.py
│   └── fraud_alerts.py   model_performance.py   settings.py
├── src/
│   ├── config.py             every setting, path, weight and colour in one place
│   ├── data_loader.py        Track A loading and the labelled fallback
│   ├── synthetic_data.py     Track B generator (noisy logistic labels)
│   ├── preprocessing.py      the two preprocessing pipelines
│   ├── train_model.py        training, comparison, saving   (python -m src.train_model)
│   ├── validation.py         input checks and the credit-limit rule
│   ├── predict.py            predictions, risk score, explanations
│   ├── database.py           SQLite storage, search, export
│   ├── simulator.py          live transaction generator (state machine)
│   └── ui.py                 shared Streamlit components
├── models/                   trained models + metadata (included, so no retraining needed)
├── reports/                  metrics JSON, comparison CSVs, training_report.md
├── data/                     track_a_holdout_sample.csv (+ creditcard.csv, which you download)
├── docs/                     ARCHITECTURE, REPORT, VIVA_PREP, TEAM_DIVISION, DEMO_SCRIPT, OPEN_DECISIONS
└── tests/                    automated tests (pytest)
```

## Installation

Needs **Python 3.10 or newer** (this project was built and tested on Python 3.14; see Limitations).

**Windows (PowerShell)**
```powershell
cd fraud-detection-system
python -m venv venv
venv\Scripts\Activate.ps1
pip install -r requirements.txt
```
If PowerShell blocks the activate script, run `Set-ExecutionPolicy -Scope Process Bypass` first.

**Linux / macOS**
```bash
cd fraud-detection-system
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

SQLite comes with Python, so it is not in `requirements.txt`.

## Dataset setup

Track A uses the public **Credit Card Fraud Detection** dataset (European cardholders, 2013):

1. Go to <https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud> and sign in (free account).
2. Click **Download** and unzip the file. You get `creditcard.csv` (about 150 MB, 284,807 rows).
3. Put it in the project's `data/` folder: `fraud-detection-system/data/creditcard.csv`.

**If the file is missing**, nothing crashes: the loader makes a clearly labelled **SYNTHETIC_FALLBACK** dataset
(40,000 rows, about 0.5% fraud, same columns). Every result then carries a "demo data" warning and is never
presented as Kaggle data. The trained models in this folder were trained on the **real** file (`KAGGLE_REAL`).

## Training

The zip/repo already contains trained models, so **you can skip this** and go straight to "Run the app".

```powershell
python -m src.train_model --track B      # Track B only         (about 6 seconds)
python -m src.train_model --track A      # Track A only         (about 13-15 minutes)
python -m src.train_model --track all    # both, plus the report (about 13-15 minutes)
python -m src.train_model --track all --fast   # quick test run on small data (about 15 seconds, NOT final results)
```

Real measured runtimes on the development laptop (CPU only, 2 worker threads): full Track A **757 s in the latest run (879 s in an earlier run) s**,
Track B about 6 s. Peak memory while training Track A, measured with `psutil` on a full run: **about 425 MB** (Windows peak working set; sampling every 0.5 s gave 400-410 MB) - far below the 4 GB limit of a student laptop.
Outputs: `models/*.joblib` and `*_metadata.json`, `reports/*.json`, `reports/*.csv`, `reports/training_report.md`
and `data/track_a_holdout_sample.csv`.

The Settings page can retrain **Track B** with one button. Track A must be run from the terminal because it takes
many minutes and would freeze the web page.

## Run the app

```powershell
venv\Scripts\Activate.ps1
streamlit run app.py
```
The browser opens on the Overview page. Use `streamlit run app.py --server.headless true --server.port 8502` for
a server without a browser. A 5-7 minute demo order is in `docs/DEMO_SCRIPT.md`.

## Testing

```powershell
python -m pytest -q                     # everything (about 2 minutes)
python -m pytest -W error -q            # same, but any warning is treated as an error
python -m pytest tests/test_required_scenarios.py -v   # the 19 scenarios from the project brief, one test each
```
The suite has **307 tests**. It covers data loading, the synthetic generator, preprocessing, training,
validation, predictions, the database, the simulator, every page (Streamlit AppTest), and a real headless server start.
Tests never touch your real database: each one uses a temporary file.

## Results (from the saved reports)

All numbers below are copied from `reports/` (full detail in `reports/training_report.md`).
Models are chosen on **validation PR-AUC**, thresholds maximise **validation F1**, and the test set is only used for
the final report. Accuracy is deliberately not reported.

**Track A - real Kaggle data** (170,884 train / 56,961 validation / 56,962 test rows; 0.17% fraud)

| Model | Val PR-AUC | Test PR-AUC | Test precision | Test recall | Test F1 |
|---|---|---|---|---|---|
| Logistic Regression (class weight) | 0.6804 | 0.7657 | 0.8804 | 0.8182 | 0.8482 |
| Logistic Regression + SMOTE | 0.6842 | 0.7591 | 0.8750 | 0.7778 | 0.8235 |
| Random Forest (class weight) | 0.7719 | 0.8571 | 0.8617 | 0.8182 | 0.8394 |
| **Random Forest + SMOTE (selected)** | **0.7958** | **0.8689** | **0.9318** | **0.8283** | **0.8770** |
| Random Forest (tuned) | 0.7608 | 0.8404 | 0.8710 | 0.8182 | 0.8438 |
| Isolation Forest (unsupervised) | 0.1890 | 0.2091 | 0.2547 | 0.2727 | 0.2634 |

**Track B - synthetic behavioural data** (12,000 / 4,000 / 4,000 rows; 6.6% fraud)

| Model | Val PR-AUC | Test PR-AUC | Test precision | Test recall | Test F1 |
|---|---|---|---|---|---|
| Logistic Regression | 0.7010 | 0.7272 | 0.6719 | 0.6515 | 0.6615 |
| Random Forest | 0.7002 | 0.6982 | 0.6000 | 0.6705 | 0.6333 |
| **Gradient Boosting (selected)** | **0.7204** | **0.7068** | **0.6138** | **0.6742** | **0.6426** |

K-Means (unsupervised analysis): best k = 4 by silhouette (0.1196, a weak clustering). One cluster holds 3,800
rows with a 2.03% fraud rate versus 0.17% overall.

## Lab concepts mapping

| Concept | Where in the project |
|---|---|
| Supervised learning | Logistic Regression, Random Forest, Gradient Boosting in `train_model.py` |
| Class imbalance | Only 0.17% fraud in Track A -> class weights, SMOTE, PR-AUC instead of accuracy |
| SMOTE | `imblearn` pipeline in `make_track_a_pipeline()`; runs only on training data |
| Hyperparameter tuning | `RandomizedSearchCV` (8 iterations, 3-fold stratified CV, scored by PR-AUC) in `tune_random_forest()` |
| PR-AUC (average precision) | Used to choose the model on the validation set |
| Threshold selection | `select_threshold()`: maximum F1 on validation; overridable in Settings |
| Isolation Forest | `train_isolation_forest()`; anomaly score used as a risk score |
| K-Means and silhouette | `train_kmeans()`; k = 2..8, inertia, silhouette, fraud rate per cluster |
| Preprocessing pipelines | `preprocessing.py`: `StandardScaler`, `log1p`, `OneHotEncoder` inside `ColumnTransformer` |
| Train / validation / test split | `split_60_20_20()` (stratified, fixed seed 42) |
| Probabilistic synthetic labels | `synthetic_data.py`: logistic risk formula + noise, then Bernoulli draw |
| Explainability | `predict.explain_batch()`: replace one feature by a normal value and re-score |

## Limitations

- **Not a real banking system.** No real bank, payment or account is involved.
- **Track B is synthetic.** Its labels come from a formula we wrote, so its scores do not show real-world performance.
- **Track A uses anonymised PCA features**, so only limited explanations are possible and it cannot take human inputs.
- **Explanations are approximate** (one feature changed at a time).
- **One split, one seed, about 100 frauds in validation and test.** No confidence intervals; a single case moves recall by about 1 point.
- **Tuned Random Forest was worse** than the untuned one on validation; the tuning search used a subsample of the training data.
- **Tested environment:** Python 3.14.7 with pandas 3.1.1 and scikit-learn 1.9.1 only. Python 3.10-3.12 and pandas 2.x
  were **not** available and are untested (the code avoids version-specific features).
- **Not checked by eye:** the live browser refresh and the visual look were verified through automated tests and a real
  server start, not by a person in a browser. `docs/DEMO_SCRIPT.md` tells you what to look for.

## Ethics and security

- All data shown is synthetic or from a public research dataset (anonymised by its authors). No real personal or card data is used or stored.
- The sidebar of every page shows "Academic prototype, NOT REAL BANK TRANSACTIONS", and the Live Simulation page repeats it above the feed. The tool is for teaching, not for deciding anything about real people.
- A real fraud system could wrongly block honest customers or miss criminals; precision, recall and the chosen threshold
  show this trade-off openly. Decisions that affect people need a human in the loop.
- The synthetic label is stored apart from the model inputs so that results cannot be accidentally inflated.
- All database queries use parameters (no SQL built from user text), the CSV export never contains the synthetic label,
  and user text is HTML-escaped before it is shown.
- The app has no login: run it only on your own computer or a trusted network.

## Environment variables

| Variable | Meaning | Default |
|---|---|---|
| `FRAUD_DB_PATH` | SQLite file | `data/transactions.db` |
| `FRAUD_MODELS_DIR` | Folder with the saved models | `models/` |
| `FRAUD_REPORTS_DIR` | Folder with saved reports | `reports/` |
| `FRAUD_SIM_SEED` | Fixed seed for the simulator (repeatable runs, used by the tests) | none (random) |

Other documents: `docs/REPORT.md` (report skeleton with real results), `docs/VIVA_PREP.md`, `docs/TEAM_DIVISION.md`,
`docs/DEMO_SCRIPT.md`, `docs/OPEN_DECISIONS.md` (every design choice and who approved it), `PROGRESS.md`.
