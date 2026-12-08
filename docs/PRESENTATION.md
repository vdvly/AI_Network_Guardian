# AI Network Guardian

### Leakage-safe intrusion detection on network flows

*Presentation brief: problem, workflow, algorithms, results, and talking points.*

---

## 60-second summary

AI Network Guardian classifies network flow records as **benign** or **malicious**.
It takes a raw traffic capture, validates and cleans it, builds a reproducible
train/test split, engineers flow-level features, trains three candidate
classifiers, evaluates the winner once on held-out data, and then stress-tests
it against two shortcuts hidden in the capture: destination ports and time of
day.

The final model is a **histogram gradient boosting** classifier with **99.63% F1**
on 2,001 held-out flows. More importantly, removing the port and time features
costs less than 0.3 F1 points, which shows the model is using traffic behaviour
(bytes, packets, duration, rates), not just the shortcuts.

The same functions power six notebooks, a headless pipeline runner, and a live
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
   predicts "benign" already scores 80%. Precision, recall, F1, and the
   confusion matrix matter more.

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

These are exactly the shortcuts that stage 6 audits.

---

## 3. Solution architecture

```mermaid
flowchart LR
    A[Raw CSV] --> B[1. Cleaning]
    B --> C[2. Transformation]
    C --> D[3. Integration]
    D --> E[4. Enrichment]
    E --> F[5. Training]
    F --> G[6. Robustness]
    F --> H[Exported model]
    H --> I[FastAPI demo]

    B -.-> N1[Notebook 01]
    C -.-> N2[Notebook 02]
    D -.-> N3[Notebook 03]
    E -.-> N4[Notebook 04]
    F -.-> N5[Notebook 05]
    G -.-> N6[Notebook 06]
```

### Design principles

- **One implementation, several entry points.** All logic lives in `src/`.
  Notebooks and `scripts/run_pipeline.py` call the same functions, so
  interactive and headless runs cannot drift apart.
- **Fit on TRAIN only.** Imputers, log transforms, scalers, one-hot vocabulary,
  model selection, and the decision threshold are all learned from training
  data. TEST is touched once, after the model is fixed.
- **Deterministic by default.** Every split, model, and permutation test uses
  `random_state=42`, so reruns reproduce the same artifacts.
- **Audit everything.** Cleaning logs, split metadata, leakage diagnostics,
  feature names, cross-validation tables, confusion matrices, and robustness
  results are written to `reports/` and `data/processed/`.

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

### Stage 4 — Enrichment

**Goal:** turn raw flow measurements into behaviour-aware features and fit
preprocessing without touching TEST.

**What happens:**

- Derive **16 flow-level features** (volume, rate, ratio, time, port, and
  network context).
- Screen each candidate feature for suspicious single-feature predictive power.
- Choose `log1p` transforms using **TRAIN statistics only**.
- Fit imputers, scalers, and the one-hot vocabulary on **TRAIN only**.
- Transform TEST with the fitted object, then verify the matrices contain no
  missing values.
- Save the fitted preprocessor, feature names, labels, and matrices.

**Outputs:** `X_train.csv`, `X_test.csv`, `y_train.csv`, `y_test.csv`,
`preprocessor.joblib`, `feature_names.json`, `feature_dictionary.csv`.

**Why it matters:** this is the main leakage boundary. TEST never influences
imputation values, scaling parameters, category vocabulary, or transform
selection.

### Stage 5 — Model training

**Goal:** choose a classifier on TRAIN, evaluate it once on TEST, and export a
single artifact that scores raw flows.

**What happens:**

1. Load the aligned feature matrices and labels; fail if row IDs do not match.
2. Compare three candidates with **5-fold stratified cross-validation on
   TRAIN**.
3. Rank by mean F1, using ROC-AUC as the tie-breaker.
4. Refit the winner on the full training set.
5. Predict TEST probabilities, apply the `0.5` threshold, and compute the
   confusion matrix and metrics.
6. Compute **permutation importance** on TEST for interpretation.
7. Build `Pipeline(preprocessor, classifier)` and verify it reproduces the
   matrix predictions from raw test flows.
8. Export the pipeline and metrics.

**Outputs:** `guardian_model.joblib`, `model_metrics.json`,
`model_comparison.csv`, plus confusion-matrix, ROC, and importance plots.

**Why it matters:** model selection is train-only, TEST is used once, and the
exported artifact is verified end to end rather than assumed to work.

### Stage 6 — Robustness evaluation

**Goal:** test whether the near-perfect score comes from real traffic
behaviour or from the capture's shortcuts.

**What happens:**

- Score the trained model on all TEST flows and on the hard subset
  (**well-known destination ports only**).
- Compare against two one-line baselines:
  - **Port rule:** malicious if `destination_port >= 1024`.
  - **Time rule:** malicious if the hour is 20:00–01:59.
- Retrain the same model type without port features, without time features,
  and without both.
- Retrain on a **chronological split** (first 80% of time for training, last
  20% for testing).

**Outputs:** `robustness.csv`, `robustness.json`, comparison plot.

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
| Time | `hour`, `day_of_week` | Extracted from the timestamp |
| Time | `is_weekend` | `day_of_week ≥ 5` |
| Network | `src_is_private`, `dst_is_private` | `ipaddress.ip_address(...).is_private` |
| Network | `same_subnet_24` | Source and destination share an IPv4 `/24` |

Division uses a safe helper: a zero denominator yields `0`; a missing
numerator or denominator yields `NaN`. This keeps zero-duration flows
identifiable instead of producing infinities.

The model matrix combines **19 numeric features** (5 original + 14 derived)
and **3 categorical features** (`protocol`, `src_port_range`,
`dst_port_range`). One-hot encoding expands these to **28 model columns**.

### 5.4 Leakage screening

Two diagnostics run on TRAIN before model fitting:

- **Numeric features:** compute the single-feature ROC-AUC against the target,
  then use `max(AUC, 1 − AUC)` so inverse relationships are caught too.
- **Categorical features:** compute the share of rows covered by each
  category's majority class.

Features with single-feature power above **0.95** are printed for review. The
check does not automatically delete features; it makes suspicious signal
visible before modelling.

### 5.5 Preprocessing pipeline

A scikit-learn `ColumnTransformer` applies three branches:

| Branch | Steps | Used for |
| --- | --- | --- |
| Log numeric | median impute → `log1p` → standardize | strongly right-skewed, non-negative features |
| Plain numeric | median impute → standardize | remaining numeric features |
| Categorical | fill `"missing"` → one-hot encode | protocol and port ranges |

`log1p` candidates are selected on TRAIN only, with three conditions:
minimum ≥ 0, more than 2 unique values, and skewness > 2. This compresses
heavy tails (bytes, rates) without changing the meaning of the feature.

`OneHotEncoder(handle_unknown="ignore")` makes inference robust to categories
that never appeared in training. The fitted preprocessor is saved with
`joblib`, so training, evaluation, and the demo share exactly the same
transformations.

### 5.6 Candidate models and selection

| Candidate | Key settings | Strength |
| --- | --- | --- |
| Logistic regression | `max_iter=2000`, `class_weight="balanced"` | Fast, linear baseline |
| Random forest | 300 trees, `class_weight="balanced"` | Nonlinear, robust to scaling |
| Histogram gradient boosting | `random_state=42` | Strong tabular learner, fast on medium data |

Each candidate is scored with **5-fold `StratifiedKFold`** on TRAIN, measuring
ROC-AUC, F1, precision, and recall. The winner is the highest **mean F1**;
ROC-AUC breaks ties. TEST is used once, after this choice is locked.

The decision threshold is fixed at **0.5**. In a production system it would be
tuned to the relative cost of false alarms versus missed attacks.

### 5.7 Permutation importance

For each feature, shuffle its values in the TEST matrix, re-score the model,
and measure the drop in F1. Repeat five times and average. A large drop means
the model relies on that feature; a near-zero drop means it can be replaced by
correlated information.

Permutation importance is **correlational**. If two features carry the same
signal, shuffling either one alone may barely hurt the score. That is why the
project also runs feature ablations in stage 6.

### 5.8 Ablation and rule baselines

Stage 6 compares the model against deliberately simple alternatives:

- **Rule baselines** show how far a single port or clock rule gets.
- **Feature ablations** retrain the full pipeline without port features,
  without time features, and without both.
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
| Test data influences model choice | 5-fold CV on TRAIN; TEST scored once | `model_comparison.csv`, `model_metrics.json` |
| Duplicate rows across splits | Feature-twin overlap check | `train_test_feature_twins: 0` |
| Identifiers act as memorized keys | IPs, ports, timestamps, `row_id` excluded from model features | `feature_plan.json` |
| One feature encodes the target | Single-feature power screening on TRAIN | Leakage table in notebook 04 |
| A shortcut drives the score | Rule baselines, ablations, hard subset, chronological split | `robustness.csv` |
| Results are not reproducible | Fixed seeds and deterministic split | `random_state=42`, `test_size=0.20` |
| Serving differs from training | Shared `add_flow_features` and `model_frame`; exported pipeline verified | End-to-end check in `run_training` |

---

## 7. Results

### 7.1 Model selection (5-fold CV on TRAIN)

| Model | ROC-AUC | F1 | Precision | Recall | F1 std |
| --- | ---: | ---: | ---: | ---: | ---: |
| **Gradient boosting** | **0.99999** | **0.99844** | **0.99751** | **0.99938** | 0.00170 |
| Random forest | 0.99999 | 0.99782 | 0.99628 | 0.99938 | 0.00158 |
| Logistic regression | 0.99854 | 0.95323 | 0.91860 | 0.99065 | 0.00623 |

Gradient boosting wins on mean F1; random forest is close behind; logistic
regression trails by about 4.5 F1 points, which suggests the useful decision
boundary is nonlinear.

### 7.2 Held-out TEST set

2,001 flows, 401 malicious:

| Accuracy | Precision | Recall | F1 | ROC-AUC |
| ---: | ---: | ---: | ---: | ---: |
| 99.85% | 99.50% | 99.75% | 99.63% | 0.99999 |

**Confusion matrix**

|  | Predicted benign | Predicted malicious |
| --- | ---: | ---: |
| **Actual benign** | 1,598 | 2 |
| **Actual malicious** | 1 | 400 |

Only three errors in 2,001 flows: two false alarms and one missed attack.

### 7.3 Robustness (F1, malicious = positive class)

| Scenario | All test flows | Well-known-port flows only |
| --- | ---: | ---: |
| Trained model | 0.996 | 0.987 |
| Port rule only (`dst port ≥ 1024`) | 0.833 | 0.000 |
| Time rule only (20:00–01:59) | 0.654 | 0.352 |
| Model retrained without port features | 0.996 | 0.987 |
| Model retrained without time features | 0.993 | 0.974 |
| Model retrained without port **or** time features | 0.994 | 0.979 |

Key readings:

- The port rule looks decent overall (0.833) but collapses to **0.000** on
  well-known ports, because it cannot flag anything there.
- The time rule has perfect recall but a **26.5% false-alarm rate**, which
  would overwhelm analysts.
- Removing port and time features costs **less than 0.3 F1 points**. The model
  still catches **99.1%** of attacks on well-known ports.
- On the chronological split, the later test window contains **no attacks**,
  so recall and F1 are undefined. The measurable result is the false-alarm
  rate: **0.1%** (2 of 2,001 flows).

### 7.4 What drives predictions

Top permutation importances (drop in TEST F1):

| Feature | Importance |
| --- | ---: |
| `dst_port_range_well_known` | 0.351 |
| `bytes_received` | 0.116 |
| `packet_count` | 0.114 |
| `duration` | 0.088 |
| `hour` | 0.034 |
| `protocol_TCP` | 0.014 |
| `bytes_sent` | 0.004 |

The port-range indicator is the single most relied-upon column, which is
expected given the capture. The ablation result is the important nuance:
removing the port features does not hurt F1, because volume, packet count,
duration, and rate features carry enough complementary signal. Permutation
importance measures reliance in the presence of other features, not
irreplaceability.

### 7.5 Interpretation

The model separates attacks using **how much and how fast data moves**, plus
port and time context. The shortcut audit shows that the high score is not
solely a port or clock artefact. The remaining caveat is that the capture is
small and unusually separable; real traffic will be noisier.

---

## 8. Limitations and honest caveats

- **Single capture, 10,005 flows.** The data is small and unusually clean;
  near-perfect scores should not be read as expected production performance.
- **Class balance is not realistic.** About 20% of flows are malicious; real
  networks see far fewer attacks, so precision would drop at the same recall.
- **Shortcuts are reduced, not eliminated.** Ablations show the model survives
  without port and time features, but the capture still shapes what the model
  learns.
- **Chronological test has no attacks.** It measures false alarms only; it
  cannot prove future attack detection.
- **Threshold is fixed at 0.5.** No cost-sensitive tuning or alert budget is
  applied.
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
| Testing | pytest, unittest, FastAPI `TestClient` |
| Quality | Ruff, Pyright (strict) |

### Repository map

```text
src/
  config.py           Shared paths, schema, seeds, threshold
  cleaning.py         Schema validation, cleaning, IQR outlier report
  transformation.py   Canonical dtypes and readable values
  integration.py      Stratified/time split and feature plan
  enrichment.py       Derived features, leakage check, preprocessor
  training.py         CV model selection, TEST evaluation, export
  robustness.py       Rule baselines, ablations, chronological split
scripts/
  run_pipeline.py     Headless six-stage runner and manifest
notebooks/
  01_data_cleaning.ipynb ... 06_robustness_evaluation.ipynb
demo/
  server.py           FastAPI JSON API and dashboard host
  index.html          Live monitoring UI
data/
  raw/                Input capture
  processed/          Cleaned, split, and encoded datasets
models/               Exported preprocessor and full pipeline
reports/              Metrics, logs, robustness tables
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
python scripts/run_pipeline.py

# 3. Live demo
python demo/server.py
# open http://127.0.0.1:8000/

# 4. Tests and quality gates
python -m pytest -q
ruff check .
ruff format --check .
pyright
```

The notebooks are interactive entry points for the same stages. They are
committed without stored outputs; run them locally after the editable install.

---

## 11. Suggested presentation flow (10 slides)

| Slide | Content | Key message |
| ---: | --- | --- |
| 1 | Title and problem | Detect malicious flows at scale; leakage and shortcuts are the real risks |
| 2 | Dataset | 10,005 flows, 12 columns, 80/20 class balance, two hidden shortcuts |
| 3 | Pipeline overview | Six stages, one implementation, notebooks and runner share it |
| 4 | Cleaning and transformation | Validate, count, preserve rows; canonical types |
| 5 | Split and feature plan | Stratified 80/20, zero twins, identifiers excluded |
| 6 | Feature engineering | 16 derived features; fit preprocessing on TRAIN only |
| 7 | Model selection | Three candidates, 5-fold CV, F1 decides, TEST used once |
| 8 | Results | 99.63% F1, 3 errors in 2,001 flows |
| 9 | Robustness | Port and time rules fail; ablations cost < 0.3 F1 |
| 10 | Demo, limitations, takeaways | Live dashboard; small clean capture; leakage discipline transfers |

### Demo script

1. Show the dashboard replaying held-out TEST flows with risk scores.
2. Submit the **port scan probe** preset and point out the high risk.
3. Submit the **normal web browsing** preset and point out the low risk.
4. Show the robustness table and explain why the port rule collapses on
   well-known ports.
5. Close with the leakage checklist: split first, fit on TRAIN, test once,
   audit shortcuts.

---

## 12. Likely questions and short answers

**Why not deep learning?**
The data is tabular, modest in size, and already separable. Tree ensembles are
strong, fast, and interpretable here; a neural network would add complexity
without evidence of benefit.

**Why is F1 the selection metric?**
Both false alarms and missed attacks matter, and the classes are imbalanced.
F1 balances precision and recall in one number; ROC-AUC is the tie-breaker.

**Isn't 99.9% too good to be true?**
For this capture, yes, it is suspicious by design. That is why stage 6 exists.
The honest claim is "99.6% F1 on this held-out capture, after auditing the two
known shortcuts", not "99.6% in production".

**How exactly is leakage prevented?**
The split happens before any learned preprocessing. Imputers, scalers, log
choices, one-hot vocabulary, and model selection all use TRAIN only. TEST is
scored once. Identifiers are excluded, twins are checked, and single-feature
power is screened.

**Why does removing the top-importance feature not hurt?**
Permutation importance measures reliance given the other features. Correlated
behavioural features compensate when the port indicator is removed. Ablation is
the stronger test, and it confirms the model still works.

**How would this be deployed?**
A flow exporter feeds records into the same `add_flow_features` and
`model_frame` functions, the exported pipeline scores them, and alerts go to
analysts. Production would add threshold tuning, drift monitoring, and periodic
retraining.

**What happens with an unseen protocol or port?**
Ports are binned into ranges, so any port maps to a known bin. Unseen protocol
categories are ignored by the one-hot encoder; the demo maps unknown codes to
`OTHER` and treats them as missing.

**What would you improve next?**
More captures from different networks, cost-sensitive threshold tuning,
temporal validation with attacks in the test window, drift monitoring, and
possibly flow-sequence models.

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
| **Cross-validation** | Repeated train/validation splits used to compare models |
| **F1** | Harmonic mean of precision and recall |
| **ROC-AUC** | Probability that a random positive scores above a random negative |
| **Permutation importance** | Score drop after shuffling one feature |
| **Ablation** | Retrain without a feature group to measure whether it is necessary |
| **Chronological split** | Train on earlier rows, test on later rows |
| **Feature twin** | Identical feature row appearing in both train and test |
