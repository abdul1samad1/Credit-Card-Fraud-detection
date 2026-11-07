# Architecture (Phase 1)

> NOT REAL BANK TRANSACTIONS. Academic prototype.

## a. The project in my own words

We are building a small "bank security desk" that decides whether a credit-card transaction looks **SAFE** or **HIGH RISK**.
It does this in two ways:

1. **Manual testing:** a teacher types in a transaction (amount, OTP status, device, time, location, frequency) and the trained model gives a risk score and an explanation.
2. **Live simulation:** the app invents fake transactions at 1, 2 or 5 per second, sends each one through the trained model, and shows a live dashboard with alerts and charts.

The models are real, trained scikit-learn models. Nothing is random or hard-coded about the prediction. The data is either a public research dataset (Track A) or synthetic data we generate ourselves (Track B). No real bank is involved.

## b. Complete architecture

```
 +--------------------------------------------------------------+
 | 7. STREAMLIT UI   app.py + pages/ + src/ui.py                |
 +--------------------------------------------------------------+
        |  calls                                   ^ reads
        v                                          |
 +------------------+   +----------------+   +--------------------+
 | 6. SIMULATOR     |-->| 4. PREDICTION  |   | 5. DATABASE        |
 | simulator.py     |   | predict.py     |   | database.py        |
 | (state machine)  |   | validation.py  |-->| SQLite             |
 +------------------+   +----------------+   +--------------------+
        |                       ^
        | uses                  | loads saved models
        v                       |
 +------------------+   +----------------+
 | 1. DATA          |-->| 2. PREPROCESS  |-->  3. TRAINING  train_model.py
 | data_loader.py   |   | preprocessing  |        |
 | synthetic_data.py|   +----------------+        v
 +------------------+                       models/*.joblib, reports/*.json
```

| Layer | What it does |
|---|---|
| 1. Data | Loads the Kaggle file (Track A) or a labelled fallback; generates Track B synthetic data. |
| 2. Preprocessing | Scaling, log transform, one-hot encoding. Fitted on training data only. |
| 3. Training | Splits 60/20/20, trains and compares models, picks the best on validation PR-AUC, saves everything. |
| 4. Prediction / validation | Checks user input, runs the saved Track B model, makes a risk score and explanation. Separately applies the credit-limit rule. |
| 5. Database | SQLite table of every transaction and result; the hidden synthetic label sits in its own column/table. |
| 6. Simulator | Generates transactions over time with a state machine (idle, running, paused, stopped). |
| 7. Streamlit UI | Seven pages, session state, live fragment refresh. |

## c. Track A and Track B – why two tracks

- **Track A (Kaggle European credit-card dataset):** columns `Time`, `Amount`, `V1`–`V28`, `Class`. V1–V28 are PCA numbers, so a human cannot type them meaningfully. We use it to learn and compare real ML methods: supervised (Logistic Regression, Random Forest, SMOTE, tuning) and unsupervised (Isolation Forest, K-Means), judged with PR-AUC, precision, recall, F1.
- **Track B (synthetic behavioural data):** `amount`, OTP status, device familiarity, time context, location context, frequency. These are human-friendly, so they power the manual form and the simulator.

They are **never merged** because the features are completely different: you cannot give "OTP = verified" to a model that expects V1–V28, and you cannot invent PCA values from a device type. Each track has its own model, pipeline, metrics and explanations.

**Credit-limit validation** (amount > available credit → LIMIT EXCEEDED) is a plain rule in `validation.py`. It is *not* a model feature, and a limit-exceeded transaction is not automatically fraud.

## d. Data flow

**Training (`python -m src.train_model`)**
```
Track A: data/creditcard.csv (or labelled fallback)
   -> stratified split 60/20/20 -> fit scaler on train -> (SMOTE on train only)
   -> train 7 models -> choose best on VALIDATION PR-AUC, threshold on validation
   -> final metrics on TEST -> save models/, reports/*.json, held-out sample
Track B: synthetic_data.py -> features (X) and hidden label (y, kept separate)
   -> same 60/20/20 split -> train LR / RF / GB -> pick best on validation PR-AUC
   -> save model + threshold + metrics
```

**Manual transaction testing**
```
Form input -> validation.py (errors block, warnings don't) -> cleaned values
   -> credit-limit rule (separate) ----------------------------+
   -> predict.py: Track B model -> probability -> risk score   |
      -> SAFE / HIGH RISK by saved threshold -> explanation    |
   -> result page  <-------------------------------------------+
   -> row saved to SQLite (source = "manual")
```

**Live simulation**
```
START -> simulator.tick() (time accumulator decides how many to create)
   -> synthetic_data generates a transaction AND a hidden label
   -> hidden label is split off and stored separately
   -> only the feature columns go to predict.py (Track B model)
   -> credit-limit rule -> row saved to SQLite (features + prediction)
   -> hidden label saved in a separate ground-truth column
   -> dashboard (st.fragment) re-reads the DB and redraws
```
The hidden label is removed *before* the model is called, and a test checks that the model's input columns never contain it. It is only used afterwards for the "synthetic evaluation read-out" (how often the model agreed with the hidden label).

## e. Planned modules and pages

**src/**
| File | Role |
|---|---|
| `__init__.py` | Makes `src` a package. |
| `config.py` | Paths, column names, categories, seeds, thresholds – one place for constants. |
| `data_loader.py` | Loads/validates the Kaggle CSV; creates the labelled fallback if missing. |
| `preprocessing.py` | Track A and Track B preprocessing pipelines. |
| `synthetic_data.py` | Track B dataset generator and live-transaction generator. |
| `train_model.py` | Trains, compares, evaluates and saves models and reports. |
| `predict.py` | Loads saved models; predicts, scores, explains, batch mode. |
| `validation.py` | Input validation and the credit-limit rule. |
| `simulator.py` | Simulation state machine and time accumulator. |
| `database.py` | SQLite create/insert/query/search/export/delete. |
| `ui.py` | Shared Streamlit components: CSS, KPI cards, badges, charts. |

**Root files:** `app.py` (navigation, theme, sidebar status with the short disclaimer), `.streamlit/config.toml` (theme).

**pages/**
| Page | Role |
|---|---|
| `overview.py` | KPIs, charts, recent alerts. |
| `manual_testing.py` | Input form, presets, result and explanation. |
| `live_simulation.py` | START/PAUSE/RESUME/STOP/RESET, live feed, alerts, charts. |
| `transaction_history.py` | Table, search, filters, details, CSV export. |
| `fraud_alerts.py` | Alert KPIs, feed, explanations, device/OTP charts. |
| `model_performance.py` | Saved metrics for Track A, Track B and unsupervised. |
| `settings.py` | Threshold override, suspicious share, retrain, delete data, limitations. |

Other folders: `models/` (saved models), `data/` (CSV, held-out sample), `reports/` (metrics JSON, plots), `tests/` (pytest).

## f. How the app will be run

```powershell
cd fraud-detection-system
venv\Scripts\Activate.ps1                 # activate the virtual environment
python -m src.train_model                 # train and save models (Phase 3)
streamlit run app.py                      # start the web app
pytest                                    # run automated tests
```
(Optional: put Kaggle `creditcard.csv` in `data/` before training. Without it Track A uses a clearly labelled synthetic fallback.)

## g. Main technical challenges and risks

| Risk | Why it matters | Plan |
|---|---|---|
| Class imbalance | Fraud is ~0.17% in Kaggle data; accuracy would look great while catching nothing. | Use PR-AUC, precision, recall, F1; class weights and SMOTE. |
| SMOTE leakage | Applying SMOTE before splitting puts copies of test rows in training → fake high scores. | Split first; SMOTE only inside the training fold/pipeline. |
| Threshold selection | Choosing a threshold on test data "cheats". | Choose on the validation set; test is touched once at the end. |
| Kaggle file large and missing | ~150 MB, not shipped with the project. | Clear fallback labelled as synthetic, with a demo-data warning in the UI. |
| 4 GB RAM limit | Big forests and SMOTE can exhaust memory. | Moderate model sizes, `n_jobs=1`, sampled silhouette, float32 where useful. |
| Streamlit live refresh | A normal script reruns top-to-bottom; the whole page would flicker. | Only the live section is an `st.fragment(run_every=...)`. |
| Simulator state | Streamlit reruns lose normal variables. | Keep the simulator in `st.session_state`; the state machine is a plain class that is easy to test. |
| Hidden-label leakage | If the synthetic label reaches the model, results are meaningless. | Label stored separately; feature list defined in `config.py`; a test asserts it. |
| OTP "verified" ≠ safe | Fraudsters can pass OTP. | OTP gets no negative weight; other factors still raise risk. |
| Python/library versions | Machine has Python 3.14; the target is 3.10–3.12. | Install verified; code kept compatible with pandas 2.x and 3.x. |
