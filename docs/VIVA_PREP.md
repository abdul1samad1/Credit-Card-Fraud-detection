# Viva Preparation

Short answers (3 to 6 lines each). All numbers are the **real results of this project**, taken from the
files in `reports/` and `models/` (Track A = real Kaggle data, Track B = our synthetic data).
If the teacher asks for a number you cannot remember, open `reports/training_report.md`.

> **Reminder for every answer:** this is an academic prototype. It is NOT a real banking system and
> every simulated transaction is NOT a real bank transaction.

---

## Part 1 - Questions from the project brief

### 1. Explain the complete architecture.
Seven layers. **Data** (Kaggle file or synthetic generator) -> **preprocessing** (scaling, one-hot) ->
**training** (`train_model.py` trains, compares and saves models) -> **prediction and validation**
(`validation.py` checks inputs, `predict.py` scores with the saved model) -> **database** (SQLite) ->
**simulator** (creates fake transactions over time) -> **Streamlit UI** (seven pages).
There are two separate ML tracks (A and B). The credit-limit check is a plain rule, not part of the model.
The full picture is in `docs/ARCHITECTURE.md`.

### 2. Why PR-AUC instead of accuracy?
In the Kaggle data only 0.17% of transactions are fraud (492 of 284,807). A model that says "never fraud"
would be right 99.83% of the time on our test set (56,863 of 56,962) and catch nothing. PR-AUC looks only at
how well the model finds the rare fraud cases (precision and recall at every threshold), so it is not fooled
by the huge number of normal transactions. We chose models on **validation PR-AUC**.

### 3. Why SMOTE only on the training data?
SMOTE invents new fraud rows by mixing real ones. If we did it before splitting, copies and near-copies of
the same fraud would land in both training and test data, and the test score would look better than reality
(data leakage). So SMOTE sits **inside the pipeline**: it runs only while fitting on training rows, never
when predicting, and also only on the training part of every cross-validation fold. A test checks this.

### 4. Why two ML tracks?
The Kaggle data has anonymous PCA columns V1 to V28. A person cannot type "OTP verified" or "new device"
into those. So Track A (real data) is used to compare real algorithms and measure them honestly, and Track B
(synthetic data with human-friendly columns) powers the manual form and the live simulator. They are never
merged because their columns mean completely different things. Each has its own model, metrics and explanations.

### 5. Why does OTP verification not guarantee safety?
Because a fraudster can still pass OTP, for example with a SIM swap, phishing, or by tricking the customer into
reading out the code. In our data, OTP "verified" only **lowers** the risk score (weight -0.8) - it never forces
the label to safe. In the synthetic training data 303 OTP-verified transactions are still labelled fraud.
The "OTP verified but suspicious" preset scores 68 out of 100 (HIGH RISK) and the app shows an explanatory note.

### 6. Why are decision thresholds selected using validation data?
The threshold is a setting we tune, so it must be tuned on data that is not the final exam. We pick the
threshold with the best F1 on the **validation** set (Track A: 0.7047, Track B: 0.2746). The **test** set is
used once at the end, only to report. If we tuned on test data, the test numbers would be optimistic.

### 7. How does K-Means work in this project?
It groups similar transactions without looking at the fraud label. We tried k = 2 to 8 on 50,000 scaled
training rows and kept k = 4, which has the best silhouette score (0.1196). Then we only **described** the
clusters: cluster 0 (3,800 rows) has a 2.03% fraud rate versus 0.17% overall, cluster 3 (10,255 rows) has no
fraud. The silhouette values are low (0.08 to 0.12), so the clusters are only weakly separated. K-Means is
analysis, not the deployed classifier.

### 8. What does Isolation Forest do?
It looks for unusual rows by randomly cutting the data: strange points are separated from the rest with few cuts.
It never sees labels while fitting. Here it reached test PR-AUC 0.2091, far below the supervised Random Forest
(0.8689), because "unusual" is not the same as "fraud" - which is a good thing to point out.

### 9. Why does synthetic data have limitations?
We wrote the formula that creates the Track B fraud labels, so a model can only learn our formula, not real
criminal behaviour. Its scores (selected model: test PR-AUC 0.7068, F1 0.6426) show the pipeline works; they say
nothing about real-world accuracy. Labels also contain random noise on purpose, so no model can reach 100%.

### 10. How does the simulator avoid hidden-label leakage?
Each simulated transaction is created together with a hidden label (`is_fraud_synthetic`). The simulator keeps
the label aside, passes **only the six feature columns** to the model, and stores the label in a **separate
table** (`synthetic_labels`). `assert_no_leakage()` stops the program if a hidden column ever reaches the model,
and a test records the exact columns given to the predictor. The label is used afterwards only for the
"synthetic evaluation" panel.

---

## Part 2 - More questions we should be ready for

### 11. Why choose the threshold with maximum F1?
F1 balances precision and recall in one number, which is a sensible default when we have no exact cost for
a false alarm versus a missed fraud. A bank could choose differently (for example a lower threshold to catch
more fraud). That is why Settings has a **threshold override** slider, and why we state the rule openly.

### 12. Why did Random Forest beat Logistic Regression here?
Logistic Regression draws one straight boundary through the V features; a forest of trees can follow curved,
irregular patterns. Validation PR-AUC: Random Forest 0.7719 vs Logistic Regression 0.6804; test: 0.8571 vs 0.7657.
Careful: at their chosen thresholds the test F1 scores are close (0.8394 vs 0.8482), so the gain is mostly in
how well the whole ranking is ordered, which PR-AUC measures.

### 13. Why was the tuned Random Forest worse?
It scored 0.7608 on validation against 0.7719 for the untuned forest. The search ran on a small subsample
(all 295 training frauds + 30,000 normal rows, so about 1% fraud) and reached a CV PR-AUC of 0.8834 - a number
that is **not comparable** with the validation score because the subsample has far more fraud. The 0.011
difference is also within the noise of only 98 validation frauds. We kept it in the table and did not hide it.

### 14. What does `class_weight` do?
It makes mistakes on the rare class cost more. With "balanced" on our 170,884 training rows (295 fraud), a fraud
row counts about 290 times and a normal row about 0.5 times, so the model cannot ignore the frauds.
It is the simple alternative to SMOTE, which instead adds synthetic fraud rows.

### 15. What does `log1p` do and why use it?
`log1p(x)` is `log(1 + x)`. Amounts are very skewed (Kaggle amounts go up to 25,691; most are small).
The logarithm squeezes the long tail so a few huge amounts do not dominate, and the "+1" keeps zero valid.
We then standardise the result (StandardScaler). We use it for Track B amount and frequency.

### 16. Why `OneHotEncoder(handle_unknown="ignore")`?
The model needs numbers, so each category becomes its own 0/1 column. If a value never seen in training ever
arrives, "ignore" turns all its columns into zeros instead of crashing the app. We also fix the category
lists in `config.py`, and the validator rejects unknown values before they reach the model.

### 17. What do precision and recall mean for a bank?
**Precision** = of the transactions we flagged, how many were really fraud (low precision = annoyed customers
with blocked cards). **Recall** = of all real frauds, how many we caught (low recall = lost money).
Track A's selected model on the test set: precision 0.9318, recall 0.8283 - it flagged 88 transactions, 82 were
real, and it missed 17 of the 99 frauds. Moving the threshold trades one for the other.

### 18. How are the explanations computed, and what is their limit?
For one transaction we replace each feature by a normal value (known device, usual place, day, verified OTP,
1 transaction, amount 54.60) one at a time and score again with the real model. The features whose
replacement lowers the probability most are the reasons, with the drop in points. Limit: features are changed
one by one, so risk that exists only from a **combination** is shared between them, and the baseline values
are our choice. It is an honest approximation, not an exact proof.

### 19. Why is "limit exceeded" not fraud?
A customer can simply try to spend more than their available credit. That is a rule (amount > limit) and the
card is declined by the rule. It says nothing about stolen cards, so it is **not** a model feature and never
changes the AI result: the "Limit exceeded" preset shows LIMIT EXCEEDED but still SAFE (risk 2).

### 20. What does the time accumulator do?
On every refresh the simulator adds `elapsed seconds x speed` to a counter and creates one transaction for
each whole unit, keeping the fraction. At 5 per second and a 1-second refresh it creates exactly 5; at 2 per
second and 0.25-second refreshes it creates one transaction on every second refresh. When paused or stopped nothing is added,
and on resume the clock restarts, so there is no burst. One tick is capped at 20 transactions.

### 21. What happens with only 98 fraud rows in validation?
Each fraud counts for about 1 point of recall (1/98), so a single case moves the number visibly, and the
threshold chosen on 98 cases is itself a bit noisy. The test set has 99 frauds. We used one fixed split and
seed and computed no confidence intervals, so small differences between models (like 0.7719 vs 0.7608)
should not be over-interpreted. We say this in the limitations.

### 22. What is a stratified 60/20/20 split?
We split into 60% training, 20% validation, 20% test, and "stratified" keeps the same fraud share in each part
(about 0.17% in Track A: 295, 98 and 99 frauds). Training teaches, validation chooses (model and threshold),
test gives the final honest score.

### 23. Why use a Pipeline?
It bundles preprocessing, SMOTE (where used) and the model into one object. Fitting it on training data
learns the scaler and the model only from training rows, and the same steps are applied automatically to new
data. It prevents mistakes such as fitting the scaler on all the data.

### 24. Why does Track B select Gradient Boosting although Logistic Regression scored higher on test?
Selection uses **validation** PR-AUC only: Gradient Boosting 0.7204, Logistic Regression 0.7010, Random Forest
0.7002. On the test set the order differs (0.7272, 0.7068, 0.6982) - differences of a few points on noisy
synthetic labels. We did not switch models after seeing test results, because that would be using the test set
to choose, which the rules forbid.

### 25. Why is the accuracy not shown anywhere?
Because it would look excellent (99.8% for Track A) while hiding whether frauds are found. We show precision,
recall, F1, PR-AUC and the confusion matrix instead.

### 26. How does the app keep the simulation running across page refreshes?
The `TransactionSimulator` object lives in `st.session_state`, so it survives reruns. The live area is an
`st.fragment(run_every=...)` that re-runs only that part of the page and calls `tick()`. Only a running
simulator has a timer; paused or stopped ones create nothing.

### 27. What if the Kaggle file is missing?
`load_track_a()` creates a clearly labelled **SYNTHETIC_FALLBACK** dataset (40,000 rows, about 0.5% fraud) and
the Model Performance page shows a big demo-data warning. In this project the real file was present, and
the saved Track A results are labelled `KAGGLE_REAL`.

### 28. What could NOT be verified?
Python 3.10 to 3.12 and pandas 2.x (only Python 3.14 was available), the live browser refresh and the visual
look in a real browser (checked by tests and a real server start, not by eye), and real-world fraud
performance (no real bank data). These are listed honestly in the README.
