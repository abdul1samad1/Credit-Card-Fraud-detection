# Training and Evaluation Report

All numbers below are read from the files saved by `python -m src.train_model`. Models are chosen on **validation PR-AUC**; thresholds maximise **validation F1**; test results are for final reporting only. Accuracy is deliberately not reported.

## Track A - European credit-card data (V1-V28)

- Data source: `KAGGLE_REAL` - Real Kaggle 'Credit Card Fraud Detection' file (mlg-ulb).
- Trained: 2026-11-07T14:09:12  (total 757.3 s)
- Split rows (fraud rate): train 170884 (0.173%); validation 56961 (0.172%); test 56962 (0.174%)

**Selected model: Random Forest + SMOTE** - highest validation PR-AUC. Threshold 0.7047 (maximum validation F1).

| Model | Selected | Threshold | Val PR-AUC | Val Prec | Val Recall | Val F1 | Test PR-AUC | Test Prec | Test Recall | Test F1 | Train s |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Logistic Regression (class weight) |  | 1.0000 | 0.6804 | 0.8222 | 0.7551 | 0.7872 | 0.7657 | 0.8804 | 0.8182 | 0.8482 | 1.8 |
| Logistic Regression + SMOTE |  | 0.9997 | 0.6842 | 0.8605 | 0.7551 | 0.8043 | 0.7591 | 0.8750 | 0.7778 | 0.8235 | 1.7 |
| Random Forest (class weight) |  | 0.4098 | 0.7719 | 0.8261 | 0.7755 | 0.8000 | 0.8571 | 0.8617 | 0.8182 | 0.8394 | 77.8 |
| Random Forest + SMOTE | **yes** | 0.7047 | 0.7958 | 0.8824 | 0.7653 | 0.8197 | 0.8689 | 0.9318 | 0.8283 | 0.8770 | 118.5 |
| Random Forest (tuned) |  | 0.4524 | 0.7608 | 0.8409 | 0.7551 | 0.7957 | 0.8404 | 0.8710 | 0.8182 | 0.8438 | 535.3 |
| Isolation Forest (unsupervised) |  | 0.7237 | 0.1890 | 0.3269 | 0.3469 | 0.3366 | 0.2091 | 0.2547 | 0.2727 | 0.2634 | 4.3 |

- Selected model, validation confusion matrix: TN=56853, FP=10, FN=23, TP=75
- Selected model, test confusion matrix: TN=56857, FP=6, FN=17, TP=82

**Random Forest tuning:** RandomizedSearchCV, 8 iterations, 3-fold stratified CV, scoring average_precision. To save memory the search used a training subsample of 30295 rows (all 295 training fraud rows + a sample of normal rows); the best parameters {'n_estimators': 150, 'min_samples_leaf': 1, 'max_features': 0.3, 'max_depth': 12} (CV PR-AUC 0.8834) were then refitted on the full training set.

**SMOTE:** sampling_strategy=0.2, k_neighbors=5, applied only to training data inside the pipeline.

## Track B - synthetic behavioural data

- Data source: `SYNTHETIC_BEHAVIOURAL` - Fully synthetic behavioural data. NOT real bank transactions.
- Trained: 2026-11-07T13:03:24  (total 5.5 s)
- Split rows (fraud rate): train 12000 (6.608%); validation 4000 (6.600%); test 4000 (6.600%)

**Selected model: Gradient Boosting** - highest validation PR-AUC. Threshold 0.2746 (maximum validation F1).

| Model | Selected | Threshold | Val PR-AUC | Val Prec | Val Recall | Val F1 | Test PR-AUC | Test Prec | Test Recall | Test F1 | Train s |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Logistic Regression |  | 0.8974 | 0.7010 | 0.6964 | 0.6515 | 0.6732 | 0.7272 | 0.6719 | 0.6515 | 0.6615 | 0.1 |
| Random Forest |  | 0.6489 | 0.7002 | 0.6345 | 0.6970 | 0.6643 | 0.6982 | 0.6000 | 0.6705 | 0.6333 | 1.2 |
| Gradient Boosting | **yes** | 0.2746 | 0.7204 | 0.6429 | 0.7159 | 0.6774 | 0.7068 | 0.6138 | 0.6742 | 0.6426 | 3.5 |

- Selected model, validation confusion matrix: TN=3631, FP=105, FN=75, TP=189
- Selected model, test confusion matrix: TN=3624, FP=112, FN=86, TP=178

## Unsupervised learning (Track A)

### Isolation Forest

| Split | PR-AUC | Precision | Recall | F1 |
|---|---|---|---|---|
| validation | 0.1890 | 0.3269 | 0.3469 | 0.3366 |
| test | 0.2091 | 0.2547 | 0.2727 | 0.2634 |

Threshold 0.7237 chosen on validation (max F1). Fitted without labels.

### K-Means

| k | Inertia | Silhouette |
|---|---|---|
| 2 | 1466515.0 | 0.1085 |
| 3 | 1386849.2 | 0.1091 |
| 4 | 1325749.2 | 0.1196 |
| 5 | 1275585.9 | 0.0845 |
| 6 | 1236220.9 | 0.1018 |
| 7 | 1181289.0 | 0.0985 |
| 8 | 1139781.5 | 0.0796 |

Chosen k = 4. k=4 has the highest silhouette score (0.1196) among k=2..8. Inertia always falls as k grows, so it cannot be used alone to pick k.
Silhouette computed on 5000 rows; fitted on 50000 training rows.

| Cluster | Rows | Frauds | Fraud rate |
|---|---|---|---|
| 0 | 3800 | 77 | 2.0263% |
| 1 | 81568 | 141 | 0.1729% |
| 2 | 75261 | 77 | 0.1023% |
| 3 | 10255 | 0 | 0.0000% |

Overall training fraud rate: 0.1726%. K-Means is unsupervised analysis only; it is not the deployed classifier.

## Limitations

- The Random Forest search used a training subsample (see above), not the full training set.
- Track B data is synthetic with noisy labels; its scores show the pipeline works, not real-world performance.
- Thresholds and scores come from one fixed split and seed; no confidence intervals were computed.
- With very few fraud rows in the validation/test sets, metrics such as recall move a lot with a single transaction.
