<div align="center">

# AI Network Guardian

### Leakage-safe intrusion detection on network flows, with a live demo

Clean raw traffic captures, derive useful flow features, train a classifier that
separates benign from malicious flows, and watch it work in a live dashboard.

<p>
  <img src="https://img.shields.io/badge/Python-3.12%2B-3776AB?logo=python&logoColor=white" alt="Python 3.12 or newer">
  <img src="https://img.shields.io/badge/Notebooks-7-F37626?logo=jupyter&logoColor=white" alt="Seven Jupyter notebooks">
  <img src="https://img.shields.io/badge/Status-reproducible-2ea44f" alt="Reproducible pipeline">
</p>

</div>

---

## What this project does

AI Network Guardian detects malicious network traffic from flow records. It
prepares labelled network-flow data with a strong focus on **data quality,
feature construction, and leakage prevention**, trains and evaluates a
classifier, and serves it in a local **live-monitoring demo**.

For a presentation-ready overview of the workflow, algorithms, and results, see
[`docs/PRESENTATION.md`](docs/PRESENTATION.md).

Starting with `data/raw/network_traffic.csv`, the pipeline:

1. validates and cleans the input schema;
2. canonicalizes types and column definitions;
3. creates a reproducible, stratified 80/20 train/test split;
4. enriches each flow with rate, ratio, port, and network-context features and
   encodes them (log1p + scaling, one-hot, cyclical time) on **TRAIN only**;
5. selects features with a variance filter, a correlation filter, mutual
   information, and RFECV;
6. compares ten classifiers (linear, bagging, boosting, voting, stacking; with
   and without class weights) by **average precision** in cross-validation on
   **TRAIN only**;
7. picks a precision-first decision threshold on TRAIN and evaluates the chosen
   model once on the held-out TEST set;
8. exports a single model artifact that scores raw flows end to end; and
9. stress-tests the model against port and time-of-day shortcuts and a
   chronological split.

The target is `label`:

| Value | Meaning |
| ---: | --- |
| `0` | Benign traffic |
| `1` | Malicious or anomalous traffic |

## Why the pipeline is safe for experimentation

The notebooks make the boundaries between raw context, model features, and the
target explicit:

- **Stratified split:** 10,005 flows become 8,004 training rows and 2,001 test rows.
- **Deterministic split:** `random_state=42` and `test_size=0.20`.
- **No feature twins:** train/test overlap checks report zero identical feature rows.
- **Train-only fitting:** imputation, skew handling, and scaling decisions are
  learned from training data and then applied to test data.
- **Identifier control:** IP addresses, ports, timestamps, and `row_id` remain
  available as context but are excluded from model features.
- **Outlier transparency:** outliers are reported by class; they are not silently
  discarded.
- **Leakage check:** single-feature predictive power is checked on TRAIN only,
  with features above `0.95` flagged for review.

## Pipeline stages

Run the stages in this order. The notebooks are interactive entry points for
the same reusable functions in `guardian/`; `scripts/run_pipeline.py` calls those
functions directly and captures generated plots.

| Stage | Notebook | What it does | Main outputs |
| --- | --- | --- | --- |
| 1. Cleaning | [`01_data_cleaning.ipynb`](notebooks/01_data_cleaning.ipynb) | Validates the fixed schema, preserves row identity, coerces invalid cells to missing values, and records outliers. | `flows_clean.csv`, `cleaning_log.json`, `outlier_summary.csv` |
| 2. Transformation | [`02_data_transformation.ipynb`](notebooks/02_data_transformation.ipynb) | Applies canonical dtypes and column definitions. | `flows_transformed.csv` |
| 3. Splitting | [`03_data_splitting.ipynb`](notebooks/03_data_splitting.ipynb) | Builds the stratified split and records the feature/context plan. | `train.csv`, `test.csv`, `feature_plan.json` |
| 4. Enrichment | [`04_data_enrichment.ipynb`](notebooks/04_data_enrichment.ipynb) | Derives flow features, checks leakage, and fits the train-only encoder/scaler. | `X_*.csv`, `y_*.csv`, `preprocessor.joblib`, `feature_names.json`, `feature_dictionary.csv` |
| 5. Feature selection | [`05_feature_selection.ipynb`](notebooks/05_feature_selection.ipynb) | Drops constant and duplicate columns, compares label correlation with mutual information and random-forest importance, and runs RFECV with a class-weighted random forest. | `selected_features.json`, `feature_selection.csv` |
| 6. Model training | [`06_model_training.ipynb`](notebooks/06_model_training.ipynb) | Compares ten candidates by average precision with 5-fold CV on TRAIN, chooses a precision-first threshold, evaluates once on TEST, and exports the model. | `guardian_model.joblib`, `model_metrics.json`, `model_comparison.csv` |
| 7. Robustness | [`07_robustness_evaluation.ipynb`](notebooks/07_robustness_evaluation.ipynb) | Compares the model with one-line port and time rules, retrains it without port features or with time features, and on a chronological split. | `robustness.csv`, `robustness.json` |

The per-flow feature code in [`guardian/enrichment.py`](guardian/enrichment.py)
(`add_flow_features` and `model_frame`) is shared by enrichment, training, and
the demo, so live predictions are computed exactly like the training data.

### Model results

Held-out TEST set (2,001 flows, 401 malicious). The selected model is a
class-weighted **extra trees** ensemble on 17 selected features, with a
decision threshold of **0.65** chosen on TRAIN:

| Precision | Recall | Average precision | F1 | Accuracy | ROC-AUC |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 99.25% | 99.00% | 0.9997 | 99.13% | 99.65% | 0.9999 |

Confusion matrix: 1,597 benign correct, 3 false alarms, 4 missed attacks,
397 attacks caught. Full numbers are in
[`reports/model_metrics.json`](reports/model_metrics.json).

### Method choices

**Precision and recall instead of F1 alone.** Attacks are the minority class
(20% of flows), and a false alarm costs analyst time. The pipeline therefore:

- ranks models by **average precision** (the area under the precision-recall
  curve), with precision and F1 as tie-breakers;
- plots the precision-recall curve, precision and recall against the decision
  threshold, and precision/recall per model and per robustness scenario; and
- chooses the decision threshold that maximizes **F0.5** (precision weighted
  twice as much as recall) on out-of-fold TRAIN predictions. On TEST this moves
  precision from 98.76% (threshold 0.5) to 99.25%, while recall goes from
  99.50% to 99.00%.

**Ensemble methods and class weights.** Ten candidates are compared with 5-fold
stratified cross-validation on TRAIN:

| Model | Type | Class weights | Avg precision | Precision | Recall | F1 | CV time (s) |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| **extra trees weighted** | bagging ensemble | balanced | **0.9997** | 0.9895 | 0.9994 | 0.9944 | 1.9 |
| extra trees | bagging ensemble | – | 0.9996 | 0.9895 | 0.9988 | 0.9941 | 1.7 |
| random forest | bagging ensemble | – | 0.9996 | 0.9901 | 0.9956 | 0.9929 | 2.7 |
| stacking | stacking ensemble | balanced | 0.9995 | 0.9895 | 0.9963 | 0.9929 | 45.0 |
| gradient boosting | boosting ensemble | – | 0.9995 | 0.9895 | 0.9956 | 0.9925 | 1.0 |
| random forest weighted | bagging ensemble | balanced | 0.9994 | 0.9907 | 0.9994 | 0.9950 | 2.7 |
| soft voting | voting ensemble | balanced | 0.9994 | 0.9895 | 0.9975 | 0.9935 | 8.2 |
| gradient boosting weighted | boosting ensemble | balanced | 0.9990 | 0.9882 | 0.9950 | 0.9916 | 5.8 |
| logistic regression weighted | linear | balanced | 0.9876 | 0.8798 | 0.9694 | 0.9224 | 0.2 |
| logistic regression | linear | – | 0.9855 | 0.9746 | 0.8778 | 0.9235 | 0.1 |

Every tree ensemble beats the linear baseline. Soft voting and stacking match
the best single ensemble but take 4-25 times longer, so a single extra-trees
model is kept. Balanced class weights mainly trade precision for recall: for
logistic regression, precision drops from 0.975 to 0.880 while recall rises
from 0.878 to 0.969; for the tree ensembles the effect is small.

**Feature encoding.** Each feature's formula, missing-value rule, and encoding
is listed in [`feature_dictionary.csv`](reports/feature_dictionary.csv):

- skewed non-negative measurements: median imputation, `log1p`, standard scaling;
- other numeric features: median imputation, standard scaling;
- categories (`protocol`, port ranges): one-hot encoding, with a single column
  for two-category features (`drop="if_binary"`) and zeros for unseen values;
- time of day: cyclical `sin`/`cos` encoding so 23:00 and 00:00 are neighbours.

Time features are **left out of the final model** (`INCLUDE_TIME_FEATURES =
False`): every attack in this capture happens between 20:00 and 02:00, so the
clock describes when these attacks happened rather than how attacks behave.

**Feature selection.** Stage 5 works on TRAIN only:

1. a variance filter drops constant columns (`is_zero_duration`, `dst_is_private`);
2. a correlation filter drops near-duplicates (|r| ≥ 0.98);
3. every feature is ranked three ways: correlation with the label, mutual
   information, and random-forest importance (impurity and permutation); and
4. RFECV with a class-weighted random forest, scored by average precision,
   eliminates features one at a time. The **one-standard-error rule** then keeps
   the smallest set within one standard error of the best score.

17 of 24 encoded features are kept. The dropped ones (IP-privacy flags,
`same_subnet_24`, source-port range, two protocol columns) carry almost no
information. See [`feature_selection.csv`](reports/feature_selection.csv).

**Why a random forest rather than correlation.** Correlation with the label
only measures a straight-line trend, one feature at a time. A random forest
learns any shape of relationship and how features combine:

| Feature | Correlation with label (rank of 22) | Random-forest importance (rank of 22) |
| --- | ---: | ---: |
| `dst_port_range_well_known` | 0.83 (1) | 0.220 (1) |
| `total_bytes` | 0.02 (20) | 0.136 (2) |
| `packet_count` | 0.25 (11) | 0.127 (3) |
| `bytes_sent` | 0.14 (14) | 0.121 (4) |
| `out_in_byte_ratio` | 0.52 (3) | 0.027 (10) |

A correlation filter would drop `total_bytes`, yet the forest ranks it second:
attacks include both tiny flows (scans, brute force) and huge flows
(exfiltration), with normal traffic in between, so low and high values cancel
out in a correlation. The selection decision is therefore made by the
class-weighted forest (RFECV); correlation is only used to find duplicate
features.
Permutation importance is concentrated on `dst_port_range_well_known`, because
the many correlated volume features (bytes, packets, rates) can stand in for one
another when one of them is shuffled.

### What the model really learned

Near-perfect scores call for a check that the model is not exploiting a
shortcut. The capture has two:

- **Ports:** every benign flow uses a well-known destination port (< 1024);
  74% of attacks use a higher port.
- **Time of day:** every attack happens between 20:00 and 02:00; the rest of
  the capture is benign only.

Stage 7 measures both on the TEST set (precision / recall, malicious = positive
class):

| Scenario | All flows | Well-known-port flows only |
| --- | ---: | ---: |
| Trained model (no time features) | 0.993 / 0.990 | 0.974 / 0.965 |
| Port rule only (dst port ≥ 1024) | 1.000 / 0.713 | – / 0.000 |
| Time rule only (20:00–01:59) | 0.486 / 1.000 | 0.213 / 1.000 |
| Model retrained without port features | 0.990 / 0.995 | 0.966 / 0.983 |
| Model retrained with time features added | 0.995 / 1.000 | 0.983 / 1.000 |

Without ports and without the clock, the model still reaches about 0.99
precision and recall: it detects attacks from traffic behaviour (bytes,
packets, duration, and rates). Adding the clock would look slightly better, but
only because it learns when this capture's attacks happened.

A chronological split (train on the first 80% of time, test on the last 20%)
is closest to deployment, but the later period contains no attacks. It can
only show the false-alarm rate on unseen benign traffic: 0.25% (5 of 2,001
flows). Full results are in [`reports/robustness.csv`](reports/robustness.csv).

### Derived features

The enrichment stage adds:

- **Volume and rate:** `total_bytes`, `total_bytes_per_packet`,
  `packets_per_sec`, `bytes_sent_per_sec`, `bytes_received_per_sec`,
  `total_bytes_per_sec`
- **Ratios and flags:** `out_in_byte_ratio`, `is_zero_duration`
- **Port context:** `src_port_range`, `dst_port_range`
- **Time context (excluded from the model by default):** `hour_sin`,
  `hour_cos`, `day_of_week`, `is_weekend`
- **Network context:** `src_is_private`, `dst_is_private`, `same_subnet_24`

The encoded matrix combines original numeric flow measurements, derived
numeric context, and one-hot encoded `protocol`, `src_port_range`, and
`dst_port_range` values ([`feature_names.json`](data/processed/feature_names.json)).
The model uses the subset kept by feature selection
([`selected_features.json`](data/processed/selected_features.json)).

## Quick start

### 1. Create an environment

Python 3.12 or newer is required (the pinned scientific stack needs it).

```bash
python -m venv .venv
```

Activate it:

```bash
# macOS/Linux
source .venv/bin/activate

# Windows PowerShell
.venv\Scripts\Activate.ps1
```

### 2. Install dependencies

```bash
python -m pip install -r requirements.lock
python -m pip install -e . --no-deps
```

The lock file pins the full dependency closure, so two machines resolve the
same versions; `requirements.txt` holds the direct pins and is what the package
metadata reads. Installing the project in editable mode with `--no-deps` then
makes `guardian` importable from any directory without re-resolving versions.
CI installs exactly this way. If you prefer pip to resolve the runtime
dependencies itself, `python -m pip install -e .` on its own is enough.

### 3. Provide the raw capture

Place the input file at:

```text
data/raw/network_traffic.csv
```

The expected 12-column schema is:

```text
time, source_ip_int, destination_ip_int, source_port, destination_port,
protocol, duration, packet_count, bytes_sent, bytes_received, label,
bytes_per_packet
```

### 4. Run the complete pipeline

```bash
python -m scripts.run_pipeline
```

The runner keeps `build/pipeline_manifest.json` current: `running` before the
first stage, `failed` (with the stage and error) if a stage raises, and
`success` with the completed stages, generated graphs, processed outputs, and
model outputs at the end.

To explore a stage interactively, open the notebooks in Jupyter and run the
cells from top to bottom. The runner is the recommended path when you need a
repeatable, headless execution. Notebooks are committed without stored outputs;
run the cells locally to generate them.

Run the test suite (47 tests) with:

```bash
python -m unittest discover -s tests
```

For the coverage gate CI enforces (50% of `guardian/`):

```bash
python -m coverage run --source=guardian -m unittest discover -s tests
python -m coverage report --fail-under=50
```

For type checking and linting, install the development dependencies and run
Pyright and Ruff:

```bash
python -m pip install -r requirements-dev.txt
pyright
ruff check .
ruff format --check .
```

Pyright is configured in strict mode against Python 3.14, matching the
development interpreter; the pipeline's runtime minimum is Python 3.12. Some
remaining diagnostics come from third-party stubs rather than this code.

[`.github/workflows/checks.yml`](.github/workflows/checks.yml) runs the tests on
Python 3.12 and 3.14, and the coverage and lint gates on 3.14, for every push
and pull request.

### 5. Start the live demo

```bash
python -m demo.server
```

This opens `http://127.0.0.1:8000/` in your browser (use `--port` to change the
port, `--no-browser` to skip opening it). The API is unauthenticated, so binding
it beyond loopback with `--host` is refused unless you also pass
`--allow-remote`. The server runs on FastAPI and uvicorn from the pinned
requirements and needs no internet connection. Interactive API docs are
available at `http://127.0.0.1:8000/docs`. The dashboard has three tabs:

- **Live monitor:** replays the 2,001 held-out TEST flows in time order through
  the model, showing a traffic feed, threat alerts, live accuracy against the
  true labels, and a traffic timeline.
- **Analyze a flow:** score any flow you type in, or one-click scenarios
  (normal web browsing, DNS lookup, port scan, data exfiltration, RDP brute
  force). Each verdict lists which measurements fall outside the range of
  normal training traffic.
- **How the model works:** pipeline overview, test metrics, confusion matrix,
  precision-recall and ROC curves, feature importance, the ten-model
  cross-validation comparison, and the robustness checks (precision and recall
  per shortcut scenario, from stage 7).

## Repository layout

```text
.
├── .github/workflows/checks.yml  # CI: tests, coverage gate, lint
├── data/
│   ├── raw/                 # Source network-traffic capture
│   └── processed/           # Cleaned, split, and model-ready tables
├── demo/
│   ├── server.py            # FastAPI live demo server
│   └── index.html           # Dashboard page
├── docs/
│   └── PRESENTATION.md      # Presentation-ready walkthrough
├── models/                  # Train-fitted preprocessor and classifier
├── notebooks/               # Ordered pipeline stages (01-07)
├── plots/                   # Persisted figures from the runner
├── reports/                 # Cleaning, exclusion, outlier, and feature reports
├── scripts/
│   └── run_pipeline.py      # Headless pipeline entry point
├── guardian/                # The importable library
│   ├── artifacts.py         # Stage artifact contract checks and atomic writes
│   ├── cleaning.py          # Schema validation and cleaning reports
│   ├── config.py            # Shared paths, schema, and split settings
│   ├── enrichment.py        # Derived features and train-only preprocessing
│   ├── robustness.py        # Shortcut baselines, ablations, chronological split
│   ├── selection.py         # Variance/duplicate filters, forest vs correlation, RFECV
│   ├── splitting.py         # Train/test split and feature plan
│   ├── training.py          # Ten candidates, threshold choice, evaluation, export
│   └── transformation.py    # Canonical datetime, protocol, port, and IP values
├── tests/
│   ├── test_demo_server.py  # Demo API contract tests
│   └── test_pipeline.py     # Cleaning, encoding, splitting, selection, training,
│                            # robustness, composition, and runner tests
├── pyproject.toml           # Package metadata and editable install
├── pyrightconfig.json       # Strict type-check configuration
├── requirements.txt         # Direct runtime pins
├── requirements.lock        # Full pinned dependency closure
├── requirements-dev.txt     # Test, lint, and type-check tools
├── scorecard.png            # Code-health scorecard
└── README.md
```

## Output reference

### Processed data

| File | Description |
| --- | --- |
| `flows_clean.csv` | Input after schema validation and cleaning |
| `flows_transformed.csv` | Clean data with canonical types |
| `train.csv`, `test.csv` | Full stratified split tables, including context |
| `X_train.csv`, `X_test.csv` | Model feature matrices |
| `y_train.csv`, `y_test.csv` | Target vectors |
| `feature_plan.json` | Raw-column feature candidates, context, exclusions, and split metadata |
| `feature_names.json` | Ordered names of the encoded features |
| `selected_features.json` | Features kept by the selection stage and why others were dropped |

### Reports and models

| File | Description |
| --- | --- |
| `reports/cleaning_log.json` | Row/column counts and cleaning actions |
| `reports/outlier_summary.csv` | Outlier counts grouped by class |
| `reports/excluded_columns.csv` | Why each input column is included or excluded |
| `reports/feature_dictionary.csv` | Every candidate feature's formula, missing-value rule, encoding, and status |
| `reports/feature_selection.csv` | Label correlation, mutual information, random-forest and permutation importance, elimination rank, and keep/drop reason per feature |
| `models/preprocessor.joblib` | Preprocessor fitted on training data only |
| `models/guardian_model.joblib` | Preprocessor + selected columns + classifier; scores raw flows after `add_flow_features` |
| `reports/model_metrics.json` | Test metrics (chosen threshold and 0.5), confusion matrix, precision-recall and ROC curves, feature importance |
| `reports/model_comparison.csv` | Cross-validation scores, type, and class weights of each candidate model |
| `reports/robustness.csv` | Scores for every robustness scenario, on all flows and on well-known-port flows |
| `reports/robustness.json` | Robustness scenarios plus shortcut shares and chronological-split periods |
| `build/pipeline_manifest.json` | Execution manifest: running, failed, or success |
| `plots/graph_*.png` | Figures captured during headless execution |

## Configuration

Shared settings live in [`guardian/config.py`](guardian/config.py):

- `RANDOM_STATE = 42`
- `TEST_SIZE = 0.20`
- `SPLIT_STRATEGY = "stratified"`
- `INCLUDE_IDENTIFIERS = False`
- `PROTOCOL_CODE_MAP = {0: "TCP", 1: "UDP", 2: "ICMP"}` (other codes are treated as missing)
- `INCLUDE_TIME_FEATURES = False` (clock features are a capture artifact)
- `CV_FOLDS = 5`
- `SELECTION_METRIC = "average_precision"`
- `THRESHOLD_BETA = 0.5` (the threshold maximizes F0.5 on out-of-fold TRAIN predictions)

Keep the split seed and feature plan stable when comparing experiments. If the
input schema changes, update the shared configuration and the cleaning stage
together so the generated reports remain trustworthy.

## Reproducibility checklist

Before using a generated dataset in an experiment:

1. confirm the raw file is the intended capture;
2. run `python -m scripts.run_pipeline` from the repository root;
3. inspect `build/pipeline_manifest.json`;
4. review `reports/cleaning_log.json` and `reports/outlier_summary.csv`;
5. verify `feature_plan.json` matches the experiment design; and
6. load the preprocessor from `models/preprocessor.joblib` rather than fitting
   a second preprocessor on combined train/test data.

## Code health

The repository is scanned with [desloppify](https://github.com/peteromallet/desloppify),
which combines mechanical checks (dead code, duplication, security, test
health) with a reviewed assessment of design and API quality:

<img src="scorecard.png" width="100%" alt="Scorecard: overall 88.0, objective 97.4, strict 86.4, verified 97.4 out of 100">

| Measure | Score | What it covers |
| --- | ---: | --- |
| Overall | 88.0 | All checks, lenient on accepted debt |
| Strict | 86.4 | Same, with accepted debt counted as open |
| Objective | 97.4 | Mechanical checks only |
| Verified | 97.4 | Findings confirmed fixed by a rescan |

The supporting gates run on every push: 47 tests on Python 3.12 and 3.14, a
50% coverage floor over `guardian/`, and Ruff lint and format checks. Pyright
runs locally in strict mode.

## Limitations

- The capture is small (about 22 hours) and very cleanly separable; the
  robustness stage shows the model does not depend on its port or time
  shortcuts, but scores on real, noisier captures will be lower.
- All attacks fall in one six-hour window, so a chronological evaluation can
  measure false alarms but not detection of future attacks.
- The demo replays recorded flows; it does not capture live packets.
- The pipeline expects the fixed CSV schema above.
- The preprocessor is an experiment artifact, not a production model registry
  entry.
- Results depend on the supplied capture and the versions installed from
  `requirements.lock`.

## License

No license file is currently included. Treat this repository as
all-rights-reserved unless the project owner provides separate permission.
