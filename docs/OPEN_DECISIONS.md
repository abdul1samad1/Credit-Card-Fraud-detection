# Open Decisions (missing "original project specification")

`MASTER_PROMPT.md` repeatedly refers to an original specification that is not available.
Nothing below is invented silently.

## STATUS (updated at the start of Phase 2)

**All proposed defaults are APPROVED**, except the items in the table below, which the user's Phase 2 rules changed.
The values in the sections that follow are the approved ones; overridden rows are marked **(OVERRIDDEN)**.

| Item | Original proposal | Final (Phase 2 rule) |
|---|---|---|
| B8 / B11 OTP `verified` weight | 0 (no effect) | **-0.8**: OTP verified *lowers* risk but never forces label 0. A test proves OTP-verified rows are still sometimes fraud. |
| B9 interactions | one interaction (unfamiliar device AND unusual location, +0.8) | **three**: device!=known AND location!=usual (+0.8); OTP not_verified AND amount >= 300 (+1.0); frequency >= 5 AND night (+0.8). |
| B10 label method | `p = sigmoid(sum + noise)` | Same, written as `logit = base_bias + weights + interactions + Normal(0, 0.5)`; `label ~ Bernoulli(sigmoid(logit))`. No if/else fraud rules. |
| B12 `suspicious_boost` | extra log-odds on suspicious draws | **Share (0-1) of rows drawn from the suspicious-looking profile.** Dataset default 0.10. (The Phase 6 simulator slider default of 0.15 is a separate, later choice.) |
| B13 fraud rate | about 5 % | **Configurable** (`target_fraud_rate` calibrates the base bias); default data targets 5-8 %. Default `BASE_BIAS = -5.1` gives 6.6 % (measured, seed 42). |
| Hidden label name | not named | **`is_fraud_synthetic`**; never in `TRACK_B_FEATURES`. Helper columns `risk_logit`, `fraud_probability` exist only if requested and are also excluded. |
| Track A fallback | as in MASTER_PROMPT | `weights=[0.995, 0.005]`, `random_state=42`, Time sorted 0-172,800 s, Amount log-normal (mean 3.0, sigma 1.4). `data_source = "SYNTHETIC_FALLBACK"`. |
| Frequency transform (Track B) | not specified | `log1p` + `StandardScaler` (same as amount). |
| Missing values (Track A CSV) | not specified | Rows with missing/infinite values are dropped and counted in metadata; `Class` outside {0, 1} raises an error. |

## A. Track B – synthetic behavioural dataset (Phase 2)

| # | Missing item | Proposed default | Reason |
|---|---|---|---|
| B1 | Dataset size | 20,000 rows, seed 42 | Fast to train on 4 GB RAM, enough rows for ~5% fraud. |
| B2 | Amount distribution | Log-normal (mean 4.0, sigma 1.0 → median ≈ 55), clipped to 1–50,000 | Real amounts are right-skewed with a few large values. |
| B3 | OTP status | Categorical: `verified` 80%, `not_verified` 15%, `not_required` 5% | Most transactions pass OTP; a minority don't. |
| B4 | Device familiarity | `known` 85%, `new` 12%, `unusual` 3% | Mostly known devices. |
| B5 | Time context | `day` 55%, `evening` 30%, `night` 15% (night = 00:00–05:59) | Night is rarer. |
| B6 | Location context | `usual` 88%, `new_city` 9%, `foreign` 3% | Mostly usual location. |
| B7 | Frequency | Transactions in last hour: Poisson(λ=1.2), capped at 15 | Count data; bursts are suspicious. |
| B8 | Risk weights (log-odds) **(OVERRIDDEN: OTP verified = −0.8; intercept −5.1, see status table)** | Intercept −5.0; amount z-score +0.6; OTP not_verified +1.5; OTP not_required +0.5; device new +1.0, unusual +1.8; night +0.8; evening +0.2; location new_city +0.9, foreign +1.6; frequency +0.35 per txn above 3 | Additive weights so combinations raise risk; every value is easy to explain in a viva. |
| B9 | Interaction terms **(OVERRIDDEN: three terms)** | +0.8 when device is not `known` AND location is not `usual` | Satisfies "combinations increase risk". |
| B10 | Noisy logistic label | `p = sigmoid(sum of weights + Normal(0, 0.5))`; `label = Bernoulli(p)` | Probabilistic, not hard rules. |
| B11 | OTP must not force SAFE **(OVERRIDDEN)** | OTP `verified` gets weight −0.8 (lowers risk, never forces label 0); other risk factors still add up | Meets the "OTP does not guarantee safety" rule. |
| B12 | `suspicious_boost` **(OVERRIDDEN: share of suspicious rows)** | Float ≥ 0 added to log-odds of generated *live* transactions' suspicious draws; default 1.0. Settings "suspicious share" slider = probability (default 0.15) that the simulator draws a transaction from the suspicious profile (new device/foreign/night/not verified) | Lets the demo show alerts without hard-coding outcomes. |
| B13 | Target fraud rate | About 5% (tuned by the intercept; will be measured and reported, not assumed) | Imbalanced but trainable. |
| B14 | Available credit limit | Not a model feature. Simulator draws it from log-normal around 5,000 (min 500) | Rule-based check stays separate. |

## B. Track A – model parameters (Phase 3)

| # | Missing item | Proposed default | Reason |
|---|---|---|---|
| A1 | Logistic Regression | `max_iter=1000`, `class_weight="balanced"`, `solver="lbfgs"`, `random_state=42` | Standard, converges on scaled data. |
| A2 | Random Forest | `n_estimators=100`, `max_depth=12`, `min_samples_leaf=2`, `class_weight="balanced_subsample"`, `n_jobs=1`, `random_state=42` | Moderate size for 4 GB RAM. |
| A3 | Tuning method | `RandomizedSearchCV`, 8 iterations, 3-fold stratified CV, scoring `average_precision`, run on the training set only | Cheap, honest, no validation/test leakage. |
| A4 | Tuning grid | `n_estimators` [100,150,200]; `max_depth` [8,12,16,None]; `min_samples_leaf` [1,2,5]; `max_features` ["sqrt",0.3] | Small grid for low RAM. |
| A5 | SMOTE config | `SMOTE(sampling_strategy=0.2, k_neighbors=5, random_state=42)`, inside an imblearn `Pipeline`, training data only | Moderate oversampling; avoids 1:1 blow-up. |
| A6 | Isolation Forest | `n_estimators=100`, `contamination` = training fraud rate, `random_state=42`; fit on training features, evaluated on validation/test | Simple and explainable. |
| A7 | K-Means | k = 2..6 compared by inertia and silhouette (silhouette on a 10,000-row sample); report fraud rate per cluster; final k = best silhouette | Silhouette on full data is too heavy for 4 GB. |
| A8 | Optional Gradient Boosting | Skip for Track A (kept for Track B) | Not required; saves time. |
| A9 | Threshold selection | On validation: threshold maximising F1 over the PR curve | Simple and defensible. |
| A10 | Held-out Track A sample | 500 rows from the test split (stratified, keeps all rows if fewer frauds) saved to `data/` | Small demo/regression sample. |
| A11 | Track A in the UI | Model Performance page only (not used by manual form / simulator) | Keeps the tracks separate. |

## C. Track B – model parameters (Phase 3)

| # | Item | Proposed default |
|---|---|---|
| C1 | Logistic Regression | `max_iter=1000`, `class_weight="balanced"` |
| C2 | Random Forest | `n_estimators=150`, `max_depth=10`, `min_samples_leaf=3`, `class_weight="balanced_subsample"` |
| C3 | Gradient Boosting | `GradientBoostingClassifier(n_estimators=150, learning_rate=0.1, max_depth=3)` |
| C4 | SMOTE for Track B | Not used (about 5% fraud, class weights are enough) |
| C5 | Model selection | Validation PR-AUC; threshold by max F1 on validation |

## D. Simulator (Phase 4)

| # | Item | Proposed default | Reason |
|---|---|---|---|
| D1 | Time accumulator | On each `tick(now)`: `elapsed = now − last_tick`; `accumulator += elapsed × rate`; generate `floor(accumulator)` transactions; `accumulator −= count`. Cap elapsed at 2 s and cap one tick at 25 transactions. Pause/stop/reset clear `last_tick`, so paused time is never counted | Gives the exact rate even if the UI refresh jitters. |
| D2 | UI refresh | `st.fragment(run_every=1)` calls `tick()` only when state is `running` | Matches the Streamlit design. |
| D3 | State machine | idle→(start)running; running↔(pause/resume)paused; running/paused→(stop)stopped; any→(reset)idle; invalid transitions raise a clear error or are ignored with a message | Matches the spec list. |
| D4 | Session ID | `SIM-YYYYMMDD-HHMMSS-<4 hex>` created on start | Unique per run. |
| D5 | Transaction ID | `TXN-<session short id>-<6-digit counter>` | Unique and readable. |
| D6 | Speeds | 1, 2, 5 tx/s (given) | Given in the spec. |

## E. UI (Phases 5–6)

| # | Item | Proposed default |
|---|---|---|
| E1 | Theme colours | background `#0B1220`, secondary background `#111B2E`, text `#E6EDF7`, primary (accent) `#2DD4BF`, SAFE green `#22C55E`, HIGH RISK red `#EF4444`, warning amber `#F59E0B` |
| E2 | Navigation | `st.navigation` with 7 pages in the order of the spec, grouped Monitoring / Analysis / Admin |
| E3 | Live-refresh | `st.fragment(run_every="1s")` on the live feed and charts only |
| E4 | Manual testing presets | (1) Normal purchase, (2) Credit limit exceeded, (3) OTP verified but suspicious (new device + foreign + night), (4) OTP not verified, (5) Unusual device, (6) Unusual time, (7) High frequency burst |
| E5 | Decision threshold override | Settings slider 0.05–0.95; blank = saved validation threshold |
| E6 | Risk score | `round(probability × 100)`, 0–100 |
| E7 | "Unusually large amount" warning | Amount above the training 99th percentile |

## F. Environment (decided during Phase 1, for your information)

| # | Item | Decision |
|---|---|---|
| F1 | Python version | Only Python 3.14.7 is installed here (spec: 3.10–3.12). Everything installed and imported fine on 3.14. Minimum versions in `requirements.txt` still allow 3.10–3.12. If your university PC uses 3.10–3.12, re-create the venv there. |
| F2 | Kaggle dataset | `creditcard.csv` (about 150 MB) is not in the folder. Until you download it into `data/`, Track A will use the clearly labelled synthetic fallback in Phase 2. |
