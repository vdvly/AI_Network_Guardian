# AI Network Guardian

### Leakage-safe intrusion detection on network flows

*Presentation brief: problem, workflow, algorithms, results, and talking points.*

---

## 60-second summary

AI Network Guardian classifies network flow records as **benign** or **malicious**.
It takes a raw traffic capture, validates and cleans it, builds a reproducible
train/test split, engineers and encodes flow-level features, selects the useful
ones with a class-weighted random forest, compares ten classifiers (including
bagging, boosting, voting, and stacking ensembles), and evaluates the winner
once on held-out data. It then stress-tests the model against two shortcuts
hidden in the capture: destination ports and time of day.

The final model is a **class-weighted extra-trees ensemble** on **17 selected
features**, with a precision-first decision threshold of **0.65**. On 2,001
held-out flows it reaches **99.25% precision and 99.00% recall** (average
precision 0.9997): 3 false alarms and 4 missed attacks.

Clock features are deliberately **left out** of the final model, because every
attack in this capture happens at night. Without ports and without the clock,
the model still reaches about 0.99 precision and recall, which shows it uses
traffic behaviour (bytes, packets, duration, rates), not the shortcuts.

The same functions power seven notebooks, a headless pipeline runner, and a live
FastAPI dashboard, so training and serving compute features identically.

---

## 1. The problem

A network flow is a summary of one conversation between two endpoints: who
talked to whom, over which protocol and port, for how long, and how many bytes
and packets moved. Security teams need to separate normal traffic from attacks
at flow scale, where inspecting every packet is too expensive.

Three things make this harder than a standard classification exercise:

1. **Leakage is easy.** If preprocessing, feature selection, or model choice
   sees the test set, scores become optimistic and useless in deployment.
2. **Shortcuts look like skill.** A capture where all benign traffic uses
   well-known ports, and all attacks happen at night, lets a model score well
   without learning anything about attack behaviour.
3. **Accuracy hides failure.** With 80% benign traffic, a model that always
   predicts "benign" already scores 80%. Precision (how many alerts are real),
   recall (how many attacks are caught), and the precision-recall curve matter
   more. In a security team, every false alarm costs analyst time, so
   **precision comes first**.

This project treats those three risks as first-class requirements, not
afterthoughts.

---

## 2. The data

| Property | Value |
| --- | --- |
| Raw file | `data/raw/network_traffic.csv` |
| Flows | 10,005 |
| Raw columns | 12 |
| Benign flows (`label = 0`) | 8,000 |
| Malicious flows (`label = 1`) | 2,005 |
| Capture window | 2025-04-06 20:10 → 2025-04-07 18:23 |
| Train / test rows | 8,004 / 2,001 |
| Train/test feature twins | 0 |

### Raw schema

| Column | Meaning |
| --- | --- |
| `time` | Flow timestamp |
| `source_ip_int`, `destination_ip_int` | IPv4 addresses encoded as 32-bit integers |
| `source_port`, `destination_port` | Transport-layer ports |
| `protocol` | Numeric protocol code (0 = TCP, 1 = UDP, 2 = ICMP) |
| `duration` | Flow duration in seconds |
| `packet_count` | Packets exchanged |
| `bytes_sent`, `bytes_received` | Byte volume per direction |
| `bytes_per_packet` | Supplied average packet size |
| `label` | Target: 0 = benign, 1 = malicious |

The capture has two properties that make the task easier than real traffic:

- **Every benign flow uses a well-known destination port (< 1024);** about 74%
  of attacks use a higher port.
- **Every attack happens between 20:00 and 01:59;** the rest of the capture is
  benign only.

These are exactly the shortcuts that stage 7 audits.

---

## 3. Solution architecture

```mermaid
flowchart LR
    A[Raw CSV] --> B[1. Cleaning]
    B --> C[2. Transformation]
    C --> D[3. Integration]
    D --> E[4. Enrichment]
    E --> S[5. Feature selection]
    S --> F[6. Training]
    F --> G[7. Robustness]
    F --> H[Exported model]
    H --> I[FastAPI demo]

    B -.-> N1[Notebook 01]
    C -.-> N2[Notebook 02]
    D -.-> N3[Notebook 03]
    E -.-> N4[Notebook 04]
    S -.-> N5[Notebook 05]
    F -.-> N6[Notebook 06]
    G -.-> N7[Notebook 07]
```

### Design principles

- **One implementation, several entry points.** All logic lives in `guardian/`.
  Notebooks and `scripts/run_pipeline.py` call the same functions, so
  interactive and headless runs cannot drift apart.
- **Fit on TRAIN only.** Imputers, log transforms, scalers, one-hot vocabulary,
  feature selection, model selection, and the decision threshold are all
  learned from training data. TEST is touched once, after the model is fixed.
- **Deterministic by default.** Every split, model, and permutation test uses
  `random_state=42`, so reruns reproduce the same artifacts.
- **Audit everything.** Cleaning logs, split metadata, leakage diagnostics,
  feature dictionaries, selection reports, cross-validation tables, confusion
  matrices, and robustness results are written to `reports/` and
  `data/processed/`.

---

## 4. Workflow, stage by stage

### Stage 1 — Cleaning

**Goal:** accept a raw capture, enforce the expected schema, and make data
quality measurable.

**What happens:**

1. Check that every required column exists; otherwise fail with the missing
   column names.
2. Add a `row_id` so every later output can be traced to its source record.
3. Validate that the target contains both `0` and `1`.
4. Replace infinite measurements with missing values.
5. Drop rows with a missing label (supervised learning needs a target).
6. Remove exact duplicate records, excluding the generated `row_id`.
7. Coerce measurements, ports, and IP integers to numeric; count values that
   could not be parsed.
8. Enforce ranges: measurements must be non-negative; ports must be
   `0–65535`; IPv4 integers must be `0–2³²−1`. Invalid cells become `NaN`
   rather than deleting the row.
9. Summarize outliers per feature, overall and by class, using the
   **1.5 × IQR rule**.

**Outputs:** `flows_clean.csv`, `cleaning_log.json`, `outlier_summary.csv`.

**Why it matters:** invalid values are handled explicitly and counted, not
silently dropped. The audit log makes every cleaning decision reviewable.

### Stage 2 — Transformation

**Goal:** convert the cleaned table into canonical, human-readable types.

**What happens:**

- Parse `time` as a datetime.
- Map numeric protocol codes to names (`0 → TCP`, `1 → UDP`, `2 → ICMP`);
  unknown codes become missing.
- Convert ports to nullable integers (`Int64`), preserving missing values
  without turning them into floats.
- Convert integer-encoded IPv4 addresses to dotted-decimal strings.
- Check how often the supplied `bytes_per_packet` agrees with
  `bytes_sent / packet_count`.

**Output:** `flows_transformed.csv`.

**Why it matters:** downstream stages can rely on consistent types and labels
instead of repeating conversions.

### Stage 3 — Integration

**Goal:** create a reproducible split and make the feature plan explicit.

**What happens:**

- Split rows with **`StratifiedShuffleSplit`**, 80/20, `random_state=42`, so
  both partitions keep the same class proportions.
- Record which columns are model features, which are context, and which are
  excluded.
- Keep identifiers (`source_ip_int`, `destination_ip_int`), ports, timestamps,
  and `row_id` as context but exclude them from model inputs by default.
- Check for **feature twins**: identical feature/context rows appearing in both
  train and test. The current split has **0**.

**Outputs:** `train.csv`, `test.csv`, `feature_plan.json`,
`excluded_columns.csv`.

**Why it matters:** the split happens before any learned preprocessing, and the
feature plan documents every column decision.

### Stage 4 — Enrichment and encoding

**Goal:** turn raw flow measurements into behaviour-aware features and fit
the encoding without touching TEST.

**What happens:**

- Derive **17 candidate flow-level features** (volume, rate, ratio, port,
  network, and time context).
- Encode the hour of day **cyclically** (`hour_sin`, `hour_cos`), so 23:00 and
  00:00 are neighbours.
- Leave the four time features out of the model by default
  (`INCLUDE_TIME_FEATURES = False`): in this capture the clock says *when*
  these attacks happened, not *how* attacks behave.
- Screen each candidate feature for suspicious single-feature predictive power.
- Choose `log1p` transforms using **TRAIN statistics only**.
- Fit imputers, scalers, and the one-hot vocabulary on **TRAIN only**.
- Transform TEST with the fitted object, then verify the matrices contain no
  missing values.
- Write a feature dictionary with every feature's formula, missing-value rule,
  encoding, and whether the model uses it.

**Outputs:** `X_train.csv`, `X_test.csv`, `y_train.csv`, `y_test.csv`,
`preprocessor.joblib`, `feature_names.json`, `feature_dictionary.csv`.

**Why it matters:** this is the main leakage boundary. TEST never influences
imputation values, scaling parameters, category vocabulary, or transform
selection.

### Stage 5 — Feature selection

**Goal:** keep the features that actually help, chosen on TRAIN only with a
method that sees non-linear patterns.

**What happens:**

1. **Variance filter:** drop columns that are constant in TRAIN
   (`is_zero_duration`, `dst_is_private`).
2. **Duplicate filter:** drop near-duplicate columns (|correlation| ≥ 0.98),
   keeping the more informative one. None in this data.
3. **Three rankings, compared:** absolute correlation with the label, mutual
   information, and **random-forest importance** (impurity and permutation).
4. **RFECV** with a class-weighted random forest: remove the least important
   feature, re-score with 5-fold cross-validated **average precision**, repeat.
5. **One-standard-error rule:** keep the smallest feature set whose score is
   within one standard error of the best.

**Result:** 17 of 24 encoded columns are kept. Dropped: the two constants,
`src_is_private`, `same_subnet_24`, `src_port_range_registered`,
`protocol_UDP`, and `protocol_ICMP`.

**Outputs:** `selected_features.json`, `feature_selection.csv`, the RFECV curve,
and a correlation-vs-random-forest comparison chart.

**Why it matters:** selection is decided by a model that can see non-linear
patterns and feature combinations, not by a one-feature-at-a-time correlation.

### Stage 6 — Model training

**Goal:** choose a classifier and a decision threshold on TRAIN, evaluate once
on TEST, and export a single artifact that scores raw flows.

**What happens:**

1. Load the aligned feature matrices and labels; fail if row IDs do not match.
   Keep only the selected features.
2. Compare **ten candidates** (four algorithms, each with and without balanced
   class weights, plus soft voting and stacking) with **5-fold stratified
   cross-validation on TRAIN**.
3. Rank by mean **average precision**, then precision, then F1.
4. Choose the **decision threshold** from out-of-fold TRAIN predictions: the
   value that maximizes F0.5 (precision weighted twice as much as recall).
5. Refit the winner on the full training set, predict TEST probabilities, apply
   the threshold, and compute the confusion matrix, precision-recall curve, and
   ROC curve.
6. Compute **permutation importance** on TEST for interpretation.
7. Build `Pipeline(preprocessor, selected columns, classifier)` and verify it
   reproduces the matrix predictions from raw test flows.
8. Export the pipeline and metrics.

**Outputs:** `guardian_model.joblib`, `model_metrics.json`,
`model_comparison.csv`, plus model-comparison, evaluation (confusion matrix,
precision-recall, ROC), threshold, and importance plots.

**Why it matters:** model, threshold, and features are all chosen on TRAIN;
TEST is used once, and the exported artifact is verified end to end.

### Stage 7 — Robustness evaluation

**Goal:** test whether the near-perfect score comes from real traffic
behaviour or from the capture's shortcuts.

**What happens:**

- Score the trained model on all TEST flows and on the hard subset
  (**well-known destination ports only**).
- Compare against two one-line baselines:
  - **Port rule:** malicious if `destination_port >= 1024`.
  - **Time rule:** malicious if the hour is 20:00–01:59.
- Retrain the same model type **without port features**, and **with the time
  features added back**, to see what the shortcuts are worth.
- Retrain on a **chronological split** (first 80% of time for training, last
  20% for testing).
- Report precision, recall, and the false-alarm rate for every scenario.

**Outputs:** `robustness.csv`, `robustness.json`, precision/recall comparison
plot.

**Why it matters:** a high score is only meaningful if the model still works
when the obvious shortcuts are removed.

---

## 5. Algorithms in detail

### 5.1 IQR outlier reporting

For each numeric measurement, compute the first and third quartiles
(`Q1`, `Q3`) and the interquartile range `IQR = Q3 − Q1`. A value is flagged
when it falls outside:

```
[Q1 − 1.5 × IQR, Q3 + 1.5 × IQR]
```

Outliers are **reported, not removed**. The report compares their share in
benign and malicious traffic, so unusual-but-real attack behaviour stays
visible.

### 5.2 Stratified train/test split

`StratifiedShuffleSplit` samples 20% of rows for testing while preserving the
class ratio in both partitions. With `random_state=42`, the split is
reproducible. Stratification prevents a random draw from accidentally
under-representing attacks in either side.

A chronological split is also implemented: sort by time, train on the first
80%, test on the last 20%. That is closer to deployment, where the future is
always unseen.

### 5.3 Feature engineering

| Group | Feature | Formula / rule |
| --- | --- | --- |
| Volume | `total_bytes` | `bytes_sent + bytes_received` |
| Volume | `total_bytes_per_packet` | `total_bytes / packet_count` |
| Ratio | `out_in_byte_ratio` | `bytes_sent / bytes_received` |
| Rate | `packets_per_sec` | `packet_count / duration` |
| Rate | `bytes_sent_per_sec` | `bytes_sent / duration` |
| Rate | `bytes_received_per_sec` | `bytes_received / duration` |
| Rate | `total_bytes_per_sec` | `total_bytes / duration` |
| Flag | `is_zero_duration` | `1` when `duration == 0` |
| Port | `src_port_range`, `dst_port_range` | well-known `0–1023`, registered `1024–49151`, dynamic `≥49152`, else missing |
| Network | `src_is_private`, `dst_is_private` | `ipaddress.ip_address(...).is_private` |
| Network | `same_subnet_24` | Source and destination share an IPv4 `/24` |
| Time (excluded by default) | `hour_sin`, `hour_cos` | `sin` / `cos` of `2π × hour / 24`, hour including minutes |
| Time (excluded by default) | `day_of_week`, `is_weekend` | Weekday number; `day_of_week ≥ 5` |

Division uses a safe helper: a zero denominator yields `0`; a missing
numerator or denominator yields `NaN`. This keeps zero-duration flows
identifiable instead of producing infinities.

The model matrix combines **16 numeric features** (5 original + 11 derived)
and **3 categorical features** (`protocol`, `src_port_range`,
`dst_port_range`). Encoding expands these to **24 columns**, of which feature
selection keeps **17**.

### 5.4 Leakage screening

Two diagnostics run on TRAIN before model fitting:

- **Numeric features:** compute the single-feature ROC-AUC against the target,
  then use `max(AUC, 1 − AUC)` so inverse relationships are caught too.
- **Categorical features:** compute the share of rows covered by each
  category's majority class.

Features with single-feature power above **0.95** are printed for review. The
check does not automatically delete features; it makes suspicious signal
visible before modelling.

### 5.5 Preprocessing and encoding

A scikit-learn `ColumnTransformer` applies three branches:

| Branch | Steps | Used for |
| --- | --- | --- |
| Log numeric | median impute → `log1p` → standardize | strongly right-skewed, non-negative features |
| Plain numeric | median impute → standardize | remaining numeric features |
| Categorical | fill `"missing"` → one-hot encode | protocol and port ranges |

`log1p` candidates are selected on TRAIN only, with three conditions:
minimum ≥ 0, more than 2 unique values, and skewness > 2. This compresses
heavy tails (bytes, rates) without changing the meaning of the feature.

`OneHotEncoder(drop="if_binary", handle_unknown="ignore")` writes a single
column for two-category features and zeros for categories that never appeared
in training. The cyclical hour encoding avoids the false jump between 23 and 0
that a plain hour number would create. The fitted preprocessor is saved with
`joblib`, so training, evaluation, and the demo share exactly the same
transformations. `feature_dictionary.csv` documents every choice.

### 5.6 Feature selection: random forest rather than correlation

Correlation with the label measures a **straight-line trend, one feature at a
time**. It misses U-shaped patterns and features that only help in
combination. A random forest learns any shape of relationship and how features
combine.

`total_bytes` shows the difference on this data:

| Feature | Correlation with label (rank of 22) | Random-forest importance (rank of 22) |
| --- | ---: | ---: |
| `dst_port_range_well_known` | 0.83 (1) | 0.220 (1) |
| `total_bytes` | 0.02 (20) | 0.136 (2) |
| `packet_count` | 0.25 (11) | 0.127 (3) |
| `bytes_sent` | 0.14 (14) | 0.121 (4) |
| `out_in_byte_ratio` | 0.52 (3) | 0.027 (10) |

Attacks include both **tiny flows** (scans, brute force) and **huge flows**
(exfiltration), with normal traffic in between. The low and high values cancel
out in a correlation, so a correlation filter would throw `total_bytes` away;
the forest ranks it second.

The selection decision is therefore made by **RFECV with a class-weighted
random forest**, scored by average precision. Correlation is only used to find
duplicate features.

### 5.7 Candidate models and selection

| Candidate | Family | Key settings |
| --- | --- | --- |
| Logistic regression | Linear baseline | `max_iter=2000` |
| Random forest | Bagging ensemble | 300 trees |
| Extra trees | Bagging ensemble (random split points) | 300 trees |
| Histogram gradient boosting | Boosting ensemble | `random_state=42` |
| Soft voting | Meta-ensemble | averages the probabilities of balanced LR, RF, and GB |
| Stacking | Meta-ensemble | logistic regression learns how to combine balanced LR, RF, and GB |

Each of the four base algorithms runs **with and without
`class_weight="balanced"`**, which makes errors on the minority (attack) class
cost more during training.

Each candidate is scored with **5-fold `StratifiedKFold`** on TRAIN, measuring
average precision, precision, recall, F1, and ROC-AUC. The winner has the
highest **mean average precision** (the area under the precision-recall
curve); precision and F1 break ties. TEST is used once, after this choice is
locked.

### 5.8 Precision-first decision threshold

The model outputs a risk between 0 and 1; the threshold turns it into an alert.
Instead of the default 0.5, the threshold is chosen on **out-of-fold TRAIN
predictions** (`cross_val_predict`) to maximize **F0.5**, which weights
precision twice as much as recall. The chosen value is **0.65**.

### 5.9 Permutation importance

For each feature, shuffle its values in the TEST matrix, re-score the model,
and measure the drop in **average precision**. Repeat five times and average. A
large drop means the model relies on that feature; a near-zero drop means it
can be replaced by correlated information.

Permutation importance is **correlational**. If two features carry the same
signal, shuffling either one alone may barely hurt the score. That is why the
project also runs feature ablations in stage 7.

### 5.10 Ablation and rule baselines

Stage 7 compares the model against deliberately simple alternatives:

- **Rule baselines** show how far a single port or clock rule gets.
- **Feature ablations** retrain the full pipeline without port features, and
  with the time features added back.
- **Hard-subset evaluation** restricts scoring to well-known destination
  ports, where the port rule is blind.
- **Chronological evaluation** tests on later traffic instead of a random
  sample.

Together these answer the question a reviewer should ask about any 99% score:
*is the model solving the task, or exploiting the dataset?*

---

## 6. Leakage prevention checklist

| Risk | Control | Evidence |
| --- | --- | --- |
| Test data influences preprocessing | Fit imputers, scalers, log choices, and one-hot vocabulary on TRAIN only | `run_enrichment` fits once on `train_matrix` |
| Test data influences feature selection | Filters, rankings, and RFECV run on TRAIN only | `feature_selection.csv`, `selected_features.json` |
| Test data influences model choice | 5-fold CV on TRAIN; TEST scored once | `model_comparison.csv`, `model_metrics.json` |
| Test data influences the threshold | Threshold chosen on out-of-fold TRAIN predictions | `threshold_selection` in `model_metrics.json` |
| Duplicate rows across splits | Feature-twin overlap check | `train_test_feature_twins: 0` |
| Identifiers act as memorized keys | IPs, ports, timestamps, `row_id` excluded from model features | `feature_plan.json` |
| One feature encodes the target | Single-feature power screening on TRAIN | Leakage table in notebook 04 |
| A shortcut drives the score | Clock features excluded; rule baselines, ablations, hard subset, chronological split | `robustness.csv` |
| Results are not reproducible | Fixed seeds and deterministic split | `random_state=42`, `test_size=0.20` |
| Serving differs from training | Shared `add_flow_features` and `model_frame`; exported pipeline verified | End-to-end check in `run_training` |

---

## 7. Results

### 7.1 Model selection (5-fold CV on TRAIN, 17 selected features)

| Model | Type | Class weights | Avg precision | Precision | Recall | F1 |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| **Extra trees** | bagging | balanced | **0.9997** | 0.9895 | 0.9994 | 0.9944 |
| Extra trees | bagging | – | 0.9996 | 0.9895 | 0.9988 | 0.9941 |
| Random forest | bagging | – | 0.9996 | 0.9901 | 0.9956 | 0.9929 |
| Stacking | meta-ensemble | balanced | 0.9995 | 0.9895 | 0.9963 | 0.9929 |
| Gradient boosting | boosting | – | 0.9995 | 0.9895 | 0.9956 | 0.9925 |
| Random forest | bagging | balanced | 0.9994 | 0.9907 | 0.9994 | 0.9950 |
| Soft voting | meta-ensemble | balanced | 0.9994 | 0.9895 | 0.9975 | 0.9935 |
| Gradient boosting | boosting | balanced | 0.9990 | 0.9882 | 0.9950 | 0.9916 |
| Logistic regression | linear | balanced | 0.9876 | 0.8798 | 0.9694 | 0.9224 |
| Logistic regression | linear | – | 0.9855 | 0.9746 | 0.8778 | 0.9235 |

Key readings:

- **Every tree ensemble beats the linear baseline** by more than 0.01 average
  precision, so the useful decision boundary is non-linear.
- **Voting and stacking tie with the best single ensemble** but take 4–25 times
  longer to train (stacking about 40 s of cross-validation). The simpler single
  model is kept.
- **Class weights trade precision for recall.** For logistic regression,
  precision drops from 0.975 to 0.880 while recall rises from 0.878 to 0.969.
  For tree ensembles the effect is small.
- The top six models are within 0.0003 average precision: effectively tied.

### 7.2 Held-out TEST set

2,001 flows, 401 malicious, threshold 0.65:

| Precision | Recall | Average precision | F1 | Accuracy | ROC-AUC |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 99.25% | 99.00% | 0.9997 | 99.13% | 99.65% | 0.9999 |

**Confusion matrix**

|  | Predicted benign | Predicted malicious |
| --- | ---: | ---: |
| **Actual benign** | 1,597 | 3 |
| **Actual malicious** | 4 | 397 |

Seven errors in 2,001 flows: three false alarms and four missed attacks. With
the default 0.5 threshold, precision would be 98.76% and recall 99.50%; the
precision-first threshold removes false alarms at a small cost in recall.

### 7.3 Robustness (precision / recall, malicious = positive class)

| Scenario | All test flows | Well-known-port flows only |
| --- | ---: | ---: |
| Trained model (no time features) | 0.993 / 0.990 | 0.974 / 0.965 |
| Port rule only (`dst port ≥ 1024`) | 1.000 / 0.713 | – / 0.000 |
| Time rule only (20:00–01:59) | 0.486 / 1.000 | 0.213 / 1.000 |
| Model retrained without port features | 0.990 / 0.995 | 0.966 / 0.983 |
| Model retrained with time features added | 0.995 / 1.000 | 0.983 / 1.000 |

Key readings:

- The port rule never raises a false alarm, but it misses 29% of attacks
  overall and **every** attack on a well-known port.
- The time rule catches every attack but flags **26.5% of benign traffic**,
  which would overwhelm analysts.
- **Without ports and without the clock**, the model still reaches about 0.99
  precision and recall.
- Adding the clock would score slightly higher, but only by learning when this
  capture's attacks happened; that is why it is excluded.
- On the chronological split, the later test window contains **no attacks**,
  so recall is undefined. The measurable result is the false-alarm rate:
  **0.25%** (5 of 2,001 flows).

### 7.4 What drives predictions

Top permutation importances (drop in TEST average precision):

| Feature | Importance |
| --- | ---: |
| `dst_port_range_well_known` | 0.0770 |
| `dst_port_range_dynamic` | 0.0019 |
| `out_in_byte_ratio` | 0.0016 |
| `bytes_received` | 0.0013 |
| `protocol_TCP` | 0.0011 |
| `duration` | 0.0010 |
| `packet_count` | 0.0009 |

The port-range indicator is the single most relied-upon column, which is
expected given the capture. The behavioural features each score low because
they are strongly correlated (bytes, packets, and rates describe the same
flow), so when one is shuffled the others stand in for it. The ablation result
is the important nuance: retraining without the port features does not hurt,
because those behavioural features carry enough signal together.

### 7.5 Interpretation

The model separates attacks using **how much and how fast data moves**, plus
port context. The shortcut audit shows that the high score is not a port or
clock artefact. The remaining caveat is that the capture is small and unusually
separable; real traffic will be noisier.

### 7.6 Changes after the first presentation

| Feedback | What changed |
| --- | --- |
| Precision graph instead of F1 | Models ranked by average precision; precision-recall curve, precision/recall vs threshold, and precision/recall bars for models and robustness |
| Precision-recall | Precision-first threshold (F0.5) chosen on TRAIN; precision 98.76% → 99.25% on TEST |
| More robust feature selection, class weights | Stage 5: variance and duplicate filters, mutual information, RFECV with a class-weighted random forest, one-standard-error rule; every model compared with and without class weights |
| Random forest rather than correlation | Correlation vs random-forest importance compared and charted; the forest drives selection |
| Ensemble methods | Random forest, extra trees, gradient boosting, soft voting, and stacking compared |
| Feature encoding | Cyclical hour, single column for binary categories, full feature dictionary; clock features excluded |

---

## 8. Limitations and honest caveats

- **Single capture, 10,005 flows.** The data is small and unusually clean;
  near-perfect scores should not be read as expected production performance.
- **Class balance is not realistic.** About 20% of flows are malicious; real
  networks see far fewer attacks, so precision would drop at the same recall.
  This is one reason the project optimizes for precision.
- **Shortcuts are reduced, not eliminated.** Clock features are excluded and
  ablations show the model survives without ports, but the capture still
  shapes what the model learns.
- **Chronological test has no attacks.** It measures false alarms only; it
  cannot prove future attack detection.
- **Threshold reflects one trade-off.** F0.5 encodes "false alarms cost about
  twice as much as missed attacks"; a real team would set it from its own alert
  budget.
- **Flow-level only.** There is no packet payload, deep packet inspection, or
  sequence modelling across flows.
- **No drift monitoring or retraining loop.** The demo replays held-out data;
  it is not a production monitoring system.
- **Permutation importance is diagnostic.** Correlated features can mask each
  other's importance; ablations are the stronger evidence.

---

## 9. Technology stack

| Layer | Tools |
| --- | --- |
| Language | Python 3.10+ |
| Data | pandas, NumPy |
| Machine learning | scikit-learn |
| Visualization | matplotlib, seaborn |
| Persistence | joblib, CSV, JSON |
| Interactive entry points | Jupyter notebooks |
| Demo | FastAPI, uvicorn, HTML dashboard |
| Testing | unittest, FastAPI `TestClient` |
| Quality | Ruff, Pyright (strict) |

### Repository map

```text
guardian/
  config.py           Shared paths, schema, seeds, selection metric, threshold rule
  artifacts.py        Stage artifact contract checks
  cleaning.py         Schema validation, cleaning, IQR outlier report
  transformation.py   Canonical dtypes and readable values
  integration.py      Stratified/time split and feature plan
  enrichment.py       Derived features, encoding, leakage check, preprocessor
  selection.py        Variance/duplicate filters, forest vs correlation, RFECV
  training.py         Ten candidates, threshold choice, TEST evaluation, export
  robustness.py       Rule baselines, ablations, chronological split
scripts/
  run_pipeline.py     Headless seven-stage runner and manifest
notebooks/
  01_data_cleaning.ipynb ... 07_robustness_evaluation.ipynb
demo/
  server.py           FastAPI JSON API and dashboard host
  index.html          Live monitoring UI
data/
  raw/                Input capture
  processed/          Cleaned, split, encoded, and selected datasets
models/               Exported preprocessor and full pipeline
reports/              Metrics, logs, selection and robustness tables
plots/                Generated figures
tests/                Unit and API contract tests
```

---

## 10. Running the project

```bash
# 1. Environment and editable install
python -m venv .venv
source .venv/bin/activate
python -m pip install -e .

# 2. Full pipeline (writes datasets, model, reports, plots)
python -m scripts.run_pipeline

# 3. Live demo
python -m demo.server
# open http://127.0.0.1:8000/

# 4. Tests and quality gates
python -m unittest discover -s tests
ruff check .
ruff format --check .
pyright
```

The notebooks are interactive entry points for the same stages. They are
committed without stored outputs; run them locally after the editable install.

---

## 11. Suggested presentation flow (12 slides, 10–15 minutes)

| Slide | Content | Key message |
| ---: | --- | --- |
| 1 | Title and problem | Detect malicious flows; false alarms, leakage, and shortcuts are the real risks |
| 2 | Dataset | 10,005 flows, 12 columns, 80/20 class balance, two hidden shortcuts |
| 3 | Pipeline overview | Seven stages, one implementation, notebooks and runner share it |
| 4 | Cleaning, transformation, split | Validate and count; stratified 80/20; zero twins; identifiers excluded |
| 5 | Feature engineering and encoding | 17 derived features; log1p, scaling, one-hot, cyclical hour; fit on TRAIN only |
| 6 | Feature selection | Random forest vs correlation (`total_bytes` example); RFECV keeps 17 of 24 |
| 7 | Ensembles and class weights | Ten candidates; tree ensembles beat linear; class weights trade precision for recall |
| 8 | Precision first | Ranked by average precision; threshold 0.65 from TRAIN; PR curve |
| 9 | Results | 99.25% precision, 99.00% recall; 3 false alarms, 4 missed |
| 10 | Robustness | Port and time rules fail; no-port and no-clock model still ~0.99 |
| 11 | Live demo | Dashboard replay, presets, robustness panel |
| 12 | Limitations and takeaways | Small clean capture; leakage discipline and shortcut audits transfer |

### Demo script

1. Show the dashboard replaying held-out TEST flows with risk scores.
2. Submit the **port scan probe** preset and point out the high risk.
3. Submit the **normal web browsing** preset and point out the low risk.
4. Open "How the model works": the precision-recall curve with the chosen
   threshold, and the ten-model comparison table.
5. Show the robustness panel, switch to the hard cases, and explain why the
   port rule collapses on well-known ports.
6. Close with the leakage checklist: split first, fit on TRAIN, test once,
   audit shortcuts.

---

## 12. Likely questions and short answers

**Why not deep learning?**
The data is tabular, modest in size, and already separable. Tree ensembles are
strong, fast, and interpretable here; a neural network would add complexity
without evidence of benefit.

**Why average precision and precision instead of F1?**
Attacks are the minority class and every false alarm costs analyst time.
Average precision summarizes the whole precision-recall curve, independent of
any threshold; the threshold is then set separately to favour precision. F1
treats a false alarm and a missed attack as equally costly.

**Why use a random forest for feature selection rather than correlation?**
Correlation only sees straight-line, one-feature trends. `total_bytes` has a
correlation of 0.02 with the label but is the forest's second most important
feature, because attacks are either very small or very large flows.

**What do class weights do, and did they help?**
They make errors on the attack class cost more during training. They raise
recall and lower precision: clearly for logistic regression (precision
0.975 → 0.880, recall 0.878 → 0.969), slightly for trees. The selected model
uses them.

**Why not keep the stacking or voting ensemble?**
They tie with the best single ensemble (within 0.0003 average precision) but
take 4–25 times longer to train. With no measurable gain, the simpler model
wins.

**Why are the scores slightly lower than in the first presentation?**
The first model used the clock, and every attack in this capture happens at
night. Removing it costs a few flows on TEST but makes the model rely on
traffic behaviour. Adding the clock back reaches 0.995 precision and 1.000
recall, which shows where the old lead came from.

**Isn't 99% too good to be true?**
For this capture, it is suspicious by design. That is why stage 7 exists. The
honest claim is "99% precision and recall on this held-out capture, after
auditing the two known shortcuts", not "99% in production".

**How exactly is leakage prevented?**
The split happens before any learned preprocessing. Imputers, scalers, log
choices, one-hot vocabulary, feature selection, model selection, and the
threshold all use TRAIN only. TEST is scored once. Identifiers are excluded,
twins are checked, and single-feature power is screened.

**Why does removing the top-importance feature not hurt?**
Permutation importance measures reliance given the other features. Correlated
behavioural features compensate when the port indicator is removed. Ablation is
the stronger test, and it confirms the model still works.

**How would this be deployed?**
A flow exporter feeds records into the same `add_flow_features` and
`model_frame` functions, the exported pipeline scores them, and alerts go to
analysts. Production would add threshold tuning to the team's alert budget,
drift monitoring, and periodic retraining.

**What happens with an unseen protocol or port?**
Ports are binned into ranges, so any port maps to a known bin. Unseen protocol
categories are ignored by the one-hot encoder; the demo maps unknown codes to
`OTHER` and treats them as missing.

**What would you improve next?**
More captures from different networks, temporal validation with attacks in the
test window, an alert-budget-based threshold, drift monitoring, and possibly
flow-sequence models.

---

## 13. Glossary

| Term | Meaning |
| --- | --- |
| **Flow** | Summary of one network conversation (endpoints, ports, protocol, volume, duration) |
| **Leakage** | Information from TEST influencing training or preprocessing, inflating scores |
| **Stratified split** | Split that preserves class proportions in train and test |
| **IQR** | Interquartile range, `Q3 − Q1`; used by the 1.5-IQR outlier rule |
| **`log1p`** | `log(1 + x)`; compresses right-skewed non-negative features |
| **One-hot encoding** | Converts categories into binary indicator columns |
| **Cyclical encoding** | Represents the hour as `sin`/`cos` so 23:00 and 00:00 are close |
| **Cross-validation** | Repeated train/validation splits used to compare models |
| **Precision** | Share of alerts that are real attacks |
| **Recall** | Share of attacks that raise an alert |
| **Average precision** | Area under the precision-recall curve |
| **F1 / F0.5** | Combinations of precision and recall; F0.5 weights precision twice as much |
| **ROC-AUC** | Probability that a random positive scores above a random negative |
| **Class weights** | Make errors on the rarer class cost more during training |
| **Bagging** | Many trees trained on random samples, votes averaged (random forest, extra trees) |
| **Boosting** | Trees trained one after another, each correcting the previous ones |
| **Voting / stacking** | Combine several models by averaging, or with a model that learns the combination |
| **Mutual information** | How much knowing a feature reduces uncertainty about the label, any shape of relationship |
| **RFECV** | Recursive feature elimination with cross-validation |
| **One-standard-error rule** | Prefer the simplest option whose score is within one standard error of the best |
| **Permutation importance** | Score drop after shuffling one feature |
| **Ablation** | Retrain without a feature group to measure whether it is necessary |
| **Chronological split** | Train on earlier rows, test on later rows |
| **Feature twin** | Identical feature row appearing in both train and test |
