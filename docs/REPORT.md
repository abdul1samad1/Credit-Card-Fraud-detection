# AI-Based Credit Card Fraud Detection & Real-Time Transaction Monitoring System

**University project report (skeleton with real results)**

| | |
|---|---|
| Student name(s) | [WRITE NAMES HERE] |
| Roll number(s) | [WRITE ROLL NUMBERS HERE] |
| Course / Supervisor | [COURSE NAME] / [SUPERVISOR NAME] |
| Date | [DATE] |

> **Academic prototype - NOT REAL BANK TRANSACTIONS.** All numbers in sections 7 and 8 were copied automatically
> from the files saved by `python -m src.train_model` (`reports/` and `models/`). Nothing was typed in by hand.

## 1. Problem statement

Banks must decide within moments whether a card payment is genuine. Fraud is rare (in the public dataset used here
only 0.17% of transactions are fraud), so simple accuracy is misleading, and a system that
raises too many false alarms annoys customers while one that misses fraud loses money. This project builds a small
prototype that scores transactions with machine learning, explains the score, and shows how such a monitor behaves
live on simulated data.

## 2. Objectives

1. Train and compare several supervised and unsupervised models on a real, highly imbalanced fraud dataset.
2. Evaluate them honestly (validation for choices, test set only for the final report, PR-AUC instead of accuracy).
3. Build a second, human-friendly (behavioural) model that a user can try with OTP, device, time, location and frequency inputs.
4. Provide manual transaction testing and a simulated real-time monitor with start, pause, resume, stop and reset.
5. Keep the design safe: no label leakage, a separate credit-limit rule, clear "not real" labelling, and tests for everything.

## 3. Architecture

```mermaid
flowchart TD
    A[Kaggle creditcard.csv<br/>Track A] --> P[Preprocessing pipelines]
    B[Synthetic generator<br/>Track B] --> P
    P --> T[Training and evaluation<br/>train_model.py]
    T --> M[(models/ + reports/)]
    M --> PR[Prediction engine<br/>predict.py]
    V[Validation + credit-limit rule<br/>validation.py] --> PR
    S[Simulator<br/>state machine] --> PR
    PR --> D[(SQLite database)]
    D --> U[Streamlit UI<br/>7 pages]
    S -. hidden synthetic label .-> D
```

Text version: `data -> preprocessing -> training -> saved models -> prediction (with validation and the credit-limit rule)
-> database -> Streamlit pages`; the simulator feeds the prediction engine, and its hidden synthetic label goes only to a
separate database table, never to the model.

## 4. Datasets

**Track A - European credit-card data (Kaggle, `mlg-ulb/creditcardfraud`).** Columns Time, Amount, V1-V28 (anonymised
PCA components) and Class (1 = fraud). Data source recorded in the model metadata: `KAGGLE_REAL`.
Split (stratified 60/20/20, seed 42): train: 170,884 rows, 295 fraud (0.173%); validation: 56,961 rows, 98 fraud (0.172%); test: 56,962 rows, 99 fraud (0.174%).

**Track B - synthetic behavioural data.** Six inputs: amount, OTP status, device status, time context, location context
and number of transactions in the last hour. Labels are produced by a noisy logistic risk formula
(`logit = bias + feature weights + three interaction terms + Gaussian noise`, then a Bernoulli draw), so they are
probabilistic and not simple if/else rules. OTP "verified" lowers risk but never forces a safe label.
Split: train: 12,000 rows, 793 fraud (6.608%); validation: 4,000 rows, 264 fraud (6.600%); test: 4,000 rows, 264 fraud (6.600%). This data is **fully synthetic**.

## 5. Preprocessing

* Track A: `StandardScaler` on Time and Amount; V1-V28 pass through unchanged.
* Track B: `log1p` + `StandardScaler` on amount and frequency; `OneHotEncoder(handle_unknown="ignore")` on the four categories.
* Everything is inside one scikit-learn / imbalanced-learn `Pipeline`, fitted on training data only. SMOTE
  (Track A only) is a pipeline step, so it touches training rows only, including inside cross-validation folds.

## 6. Algorithms

Track A: Logistic Regression (class weights), Logistic Regression + SMOTE, Random Forest (class weights),
Random Forest + SMOTE, Random Forest tuned with `RandomizedSearchCV`; unsupervised Isolation Forest and K-Means.
Track B: Logistic Regression, Random Forest, Gradient Boosting.
Explanations: each feature is replaced by a normal value and the transaction is re-scored; the biggest drops in
probability are reported as reasons.

## 7. Hyperparameters

| Item | Value |
|---|---|
| Logistic Regression | `max_iter=1000`, `class_weight="balanced"` (not for the SMOTE variant) |
| Random Forest (Track A) | `n_estimators=100`, `max_depth=12`, `min_samples_leaf=2`, `class_weight="balanced_subsample"` (not for the SMOTE variant) |
| SMOTE | `sampling_strategy=0.2`, `k_neighbors=5` |
| Tuning | `RandomizedSearchCV`, 8 iterations, 3-fold stratified CV, scoring average precision, on 30,295 training rows (all 295 fraud rows + a sample of normal rows) |
| Tuned parameters found | {'n_estimators': 150, 'min_samples_leaf': 1, 'max_features': 0.3, 'max_depth': 12} (CV PR-AUC 0.8834) |
| Isolation Forest | `n_estimators=100`, contamination = training fraud rate |
| K-Means | k = 2 to 8, `n_init=3`, fitted on 50,000 training rows |
| Track B Random Forest | `n_estimators=150`, `max_depth=10`, `min_samples_leaf=3`, balanced_subsample |
| Track B Gradient Boosting | `n_estimators=150`, `learning_rate=0.1`, `max_depth=3` |
| Random seed | 42 everywhere |

## 8. Evaluation metrics and results

**Metrics.** *Precision* = correct alerts / all alerts. *Recall* = frauds caught / all frauds. *F1* = balance of the two.
*PR-AUC* (average precision) = quality of the whole precision-recall curve; it is the main measure because accuracy is
misleading when fraud is rare. A confusion matrix shows TN, FP, FN, TP. Models are chosen on **validation PR-AUC**;
each threshold maximises **validation F1**; the **test set** is used once for these final numbers.

### 8.1 Track A (data source: KAGGLE_REAL)

| Model | Threshold | Val PR-AUC | Val F1 | Test PR-AUC | Test precision | Test recall | Test F1 |
|---|---|---|---|---|---|---|---|
| Logistic Regression (class weight) | 1.0000 | 0.6804 | 0.7872 | 0.7657 | 0.8804 | 0.8182 | 0.8482 |
| Logistic Regression + SMOTE | 0.9997 | 0.6842 | 0.8043 | 0.7591 | 0.8750 | 0.7778 | 0.8235 |
| Random Forest (class weight) | 0.4098 | 0.7719 | 0.8000 | 0.8571 | 0.8617 | 0.8182 | 0.8394 |
| **Random Forest + SMOTE (selected)** | 0.7047 | 0.7958 | 0.8197 | 0.8689 | 0.9318 | 0.8283 | 0.8770 |
| Random Forest (tuned) | 0.4524 | 0.7608 | 0.7957 | 0.8404 | 0.8710 | 0.8182 | 0.8438 |
| Isolation Forest (unsupervised) | 0.7237 | 0.1890 | 0.3366 | 0.2091 | 0.2547 | 0.2727 | 0.2634 |

Selected: **Random Forest + SMOTE** (threshold 0.7047). Test confusion matrix: TN = 56,857, FP = 6, FN = 17, TP = 82.

### 8.2 Track B (synthetic data)

| Model | Threshold | Val PR-AUC | Val F1 | Test PR-AUC | Test precision | Test recall | Test F1 |
|---|---|---|---|---|---|---|---|
| Logistic Regression | 0.8974 | 0.7010 | 0.6732 | 0.7272 | 0.6719 | 0.6515 | 0.6615 |
| Random Forest | 0.6489 | 0.7002 | 0.6643 | 0.6982 | 0.6000 | 0.6705 | 0.6333 |
| **Gradient Boosting (selected)** | 0.2746 | 0.7204 | 0.6774 | 0.7068 | 0.6138 | 0.6742 | 0.6426 |

Selected: **Gradient Boosting** (threshold 0.2746). Test confusion matrix: TN = 3,624, FP = 112, FN = 86, TP = 178.

### 8.3 Unsupervised results (Track A)

Isolation Forest (threshold 0.7237 chosen on validation): validation PR-AUC 0.1890,
test PR-AUC 0.2091, test precision 0.2547, test recall 0.2727.

K-Means (chosen k = 4; k=4 has the highest silhouette score (0.1196) among k=2..8. Inertia always falls as k grows, so it cannot be used alone to pick k.):

| k | Inertia | Silhouette |
|---|---|---|
| 2 | 1,466,515 | 0.1085 |
| 3 | 1,386,849 | 0.1091 |
| 4 | 1,325,749 | 0.1196 |
| 5 | 1,275,586 | 0.0845 |
| 6 | 1,236,221 | 0.1018 |
| 7 | 1,181,289 | 0.0985 |
| 8 | 1,139,782 | 0.0796 |

| Cluster | Rows | Frauds | Fraud rate |
|---|---|---|---|
| 0 | 3,800 | 77 | 2.0263% |
| 1 | 81,568 | 141 | 0.1729% |
| 2 | 75,261 | 77 | 0.1023% |
| 3 | 10,255 | 0 | 0.0000% |

Overall training fraud rate: 0.1726%.

### 8.4 Discussion

* The selected Track A model reaches test PR-AUC 0.8689 with precision 0.9318
  and recall 0.8283. Random Forests clearly beat Logistic Regression on PR-AUC.
* SMOTE helped the Random Forest on validation (0.7958 vs
  0.7719), but the difference is small compared with the noise from only
  98 validation frauds.
* The tuned Random Forest scored lower on validation than the untuned one; the search used a subsample of the data.
* Isolation Forest is much weaker than the supervised models: "unusual" is not the same as "fraud".
* Track B scores (selected model test PR-AUC 0.7068) only show that the pipeline works on noisy synthetic labels.

## 9. Limitations

Track B is synthetic; Track A features are anonymised; explanations change one feature at a time; one split and seed, about
99 fraud cases in the test set and no confidence intervals; only Python 3.14 / pandas 3.x were tested; the live browser
refresh was not verified by eye; no real bank data was used, so real-world performance is unknown.

## 10. Ethics

The prototype uses only public, anonymised or synthetic data and is clearly labelled "NOT REAL BANK TRANSACTIONS". A real
system could block honest customers or miss criminals, so thresholds must be chosen with the cost of both mistakes in mind and a
human should review important decisions. The hidden synthetic label is stored apart from model inputs to avoid misleading results.
The app has no login and should be run only on a trusted computer.

## 11. Screenshots (to be added by the team)

| Figure | Description | Screenshot |
|---|---|---|
| 1 | Overview dashboard | [INSERT SCREENSHOT] |
| 2 | Manual testing result (HIGH RISK with reasons) | [INSERT SCREENSHOT] |
| 3 | Live simulation running | [INSERT SCREENSHOT] |
| 4 | Model performance page | [INSERT SCREENSHOT] |

## 12. References

* Dal Pozzolo, A., Caelen, O., Johnson, R. A., Bontempi, G. (2015). *Calibrating Probability with Undersampling for Unbalanced
  Classification.* IEEE CIDM. (Dataset: <https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud>)
* Chawla, N. V., Bowyer, K. W., Hall, L. O., Kegelmeyer, W. P. (2002). *SMOTE: Synthetic Minority Over-sampling Technique.* JAIR 16.
* Liu, F. T., Ting, K. M., Zhou, Z.-H. (2008). *Isolation Forest.* IEEE ICDM.
* scikit-learn, imbalanced-learn, Streamlit and Plotly documentation.
