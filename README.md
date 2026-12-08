<div align="center">

# AI Network Guardian

### Leakage-safe intrusion detection on network flows, with a live demo

Clean raw traffic captures, derive useful flow features, train a classifier that
separates benign from malicious flows, and watch it work in a live dashboard.

<p>
  <img src="https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white" alt="Python 3.10 or newer">
  <img src="https://img.shields.io/badge/Notebooks-6-F37626?logo=jupyter&logoColor=white" alt="Six Jupyter notebooks">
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
4. enriches each flow with rate, ratio, time, port, and network-context features;
5. fits the preprocessing pipeline on **TRAIN only**;
6. writes datasets and proof artifacts for inspection;
7. selects a classifier with cross-validation on **TRAIN only** and evaluates it
   once on the held-out TEST set;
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
the same reusable functions in `src/`; `scripts/run_pipeline.py` calls those
functions directly and captures generated plots.

| Stage | Notebook | What it does | Main outputs |
| --- | --- | --- | --- |
| 1. Cleaning | [`01_data_cleaning.ipynb`](notebooks/01_data_cleaning.ipynb) | Validates the fixed schema, preserves row identity, coerces invalid cells to missing values, and records outliers. | `flows_clean.csv`, `cleaning_log.json`, `outlier_summary.csv` |
| 2. Transformation | [`02_data_transformation.ipynb`](notebooks/02_data_transformation.ipynb) | Applies canonical dtypes and column definitions. | `flows_transformed.csv` |
| 3. Integration | [`03_data_integration.ipynb`](notebooks/03_data_integration.ipynb) | Builds the stratified split and records the feature/context plan. | `train.csv`, `test.csv`, `feature_plan.json` |
| 4. Enrichment | [`04_data_enrichment.ipynb`](notebooks/04_data_enrichment.ipynb) | Derives flow features, checks leakage, and fits the train-only preprocessor. | `X_*.csv`, `y_*.csv`, `preprocessor.joblib`, `feature_names.json`, `feature_dictionary.csv` |
| 5. Model training | [`05_model_training.ipynb`](notebooks/05_model_training.ipynb) | Compares logistic regression, random forest, and gradient boosting with 5-fold CV on TRAIN, evaluates the winner once on TEST, and exports it. | `guardian_model.joblib`, `model_metrics.json`, `model_comparison.csv` |
| 6. Robustness | [`06_robustness_evaluation.ipynb`](notebooks/06_robustness_evaluation.ipynb) | Compares the model with one-line port and time rules, retrains it without port and/or time features, and on a chronological split. | `robustness.csv`, `robustness.json` |

The per-flow feature code in [`src/enrichment.py`](src/enrichment.py)
(`add_flow_features` and `model_frame`) is shared by enrichment, training, and
the demo, so live predictions are computed exactly like the training data.

### Model results

Held-out TEST set (2,001 flows, 401 malicious), gradient boosting selected by
train-only cross-validation:

| Accuracy | Precision | Recall | F1 | ROC-AUC |
| ---: | ---: | ---: | ---: | ---: |
| 99.85% | 99.50% | 99.75% | 99.63% | 0.99999 |

Confusion matrix: 1,598 benign correct, 2 false alarms, 1 missed attack,
400 attacks caught. Full numbers are in
[`reports/model_metrics.json`](reports/model_metrics.json).

### What the model really learned

Near-perfect scores call for a check that the model is not exploiting a
shortcut. The capture has two:

- **Ports:** every benign flow uses a well-known destination port (< 1024);
  74% of attacks use a higher port.
- **Time of day:** every attack happens between 20:00 and 02:00; the rest of
  the capture is benign only.

Stage 6 measures both on the TEST set (F1, malicious = positive class):

| Scenario | All flows | Well-known-port flows only |
| --- | ---: | ---: |
| Trained model | 0.996 | 0.987 |
| Port rule only (dst port ≥ 1024) | 0.833 | 0.000 |
| Time rule only (20:00–01:59) | 0.654 | 0.352 |
| Model retrained without port features | 0.996 | 0.987 |
| Model retrained without time features | 0.993 | 0.974 |
| Model retrained without port **or** time features | 0.994 | 0.979 |

Removing both shortcuts costs less than 0.3 points of F1: the model detects
attacks from traffic behaviour (bytes, packets, duration, and rates), not from
ports or the clock. The hard cases, attacks on well-known ports that the port
rule cannot see, are still caught 99% of the time.

A chronological split (train on the first 80% of time, test on the last 20%)
is closest to deployment, but the later period contains no attacks. It can
only show the false-alarm rate on unseen benign traffic: 0.1% (2 of 2,001
flows). Full results are in [`reports/robustness.csv`](reports/robustness.csv).

### Derived features

The enrichment stage adds:

- **Volume and rate:** `total_bytes`, `total_bytes_per_packet`,
  `packets_per_sec`, `bytes_sent_per_sec`, `bytes_received_per_sec`,
  `total_bytes_per_sec`
- **Ratios and flags:** `out_in_byte_ratio`, `is_zero_duration`
- **Port context:** `src_port_range`, `dst_port_range`
- **Time context:** `hour`, `day_of_week`, `is_weekend`
- **Network context:** `src_is_private`, `dst_is_private`, `same_subnet_24`

The final model matrix combines original numeric flow measurements, derived
numeric context, and one-hot encoded `protocol`, `src_port_range`, and
`dst_port_range` values. The exact selected order is recorded in
[`feature_names.json`](data/processed/feature_names.json).

## Quick start

### 1. Create an environment

Python 3.10 or newer is required.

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
python -m pip install -e .
```

This installs the runtime dependencies and the project itself in editable
mode, so notebooks and scripts can import `src` from any directory.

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
python scripts/run_pipeline.py
```

On success, the command writes `build/pipeline_success.json`, including the
completed stages, generated graphs, processed outputs, and model outputs.

To explore a stage interactively, open the notebooks in Jupyter and run the
cells from top to bottom. The runner is the recommended path when you need a
repeatable, headless execution. Notebooks are committed without stored outputs;
run the cells locally to generate them.

Run the test suite with:

```bash
python -m unittest discover -s tests
```

For type checking and linting, install the development dependencies and run
Pyright and Ruff:

```bash
python -m pip install -e .
python -m pip install -r requirements-dev.txt
pyright
ruff check .
ruff format --check .
```

Pyright is configured to check against Python 3.14, matching the development
interpreter; the pipeline's runtime minimum remains Python 3.10.

### 5. Start the live demo

```bash
python demo/server.py
```

This opens `http://127.0.0.1:8000/` in your browser (use `--host` to bind a
different address, `--port` to change the port, `--no-browser` to skip opening
it). The server runs on FastAPI and uvicorn from `requirements.txt` and needs no
internet connection. Interactive API docs are available at
`http://127.0.0.1:8000/docs`. The dashboard has three tabs:

- **Live monitor:** replays the 2,001 held-out TEST flows in time order through
  the model, showing a traffic feed, threat alerts, live accuracy against the
  true labels, and a traffic timeline.
- **Analyze a flow:** score any flow you type in, or one-click scenarios
  (normal web browsing, DNS lookup, port scan, data exfiltration, RDP brute
  force). Each verdict lists which measurements fall outside the range of
  normal training traffic.
- **How the model works:** pipeline overview, test metrics, confusion matrix,
  ROC curve, feature importance, the cross-validation comparison, and the
  robustness checks (shortcut baselines and ablations from stage 6).

## Repository layout

```text
.
├── data/
│   ├── raw/                 # Source network-traffic capture
│   └── processed/           # Cleaned, split, and model-ready tables
├── demo/
│   ├── server.py            # FastAPI live demo server
│   └── index.html           # Dashboard page
├── models/                  # Train-fitted preprocessor and classifier
├── notebooks/               # Ordered pipeline stages (01-06)
├── plots/                   # Persisted figures from the runner
├── reports/                 # Cleaning, exclusion, outlier, and feature reports
├── scripts/
│   └── run_pipeline.py      # Headless pipeline entry point
├── src/
│   ├── cleaning.py          # Schema validation and cleaning reports
│   ├── config.py            # Shared paths, schema, and split settings
│   ├── enrichment.py        # Derived features and train-only preprocessing
│   ├── integration.py       # Train/test split and feature plan
│   ├── robustness.py        # Shortcut baselines, ablations, chronological split
│   ├── training.py          # Model selection, evaluation, and export
│   └── transformation.py    # Canonical datetime, protocol, port, and IP values
├── tests/
│   ├── test_demo_server.py  # Demo API contract tests
│   └── test_pipeline.py     # Cleaning, feature, training, and robustness tests
├── pyproject.toml           # Package metadata and editable install
├── requirements.txt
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
| `feature_plan.json` | Feature, context, exclusion, and split decisions |
| `feature_names.json` | Ordered names of the final model features |

### Reports and models

| File | Description |
| --- | --- |
| `reports/cleaning_log.json` | Row/column counts and cleaning actions |
| `reports/outlier_summary.csv` | Outlier counts grouped by class |
| `reports/excluded_columns.csv` | Why each input column is included or excluded |
| `reports/feature_dictionary.csv` | Derived-feature definitions and zero/missing handling |
| `models/preprocessor.joblib` | Preprocessor fitted on training data only |
| `models/guardian_model.joblib` | Preprocessor + selected classifier; scores raw flows after `add_flow_features` |
| `reports/model_metrics.json` | Test metrics, confusion matrix, ROC curve, feature importance |
| `reports/model_comparison.csv` | Cross-validation scores of each candidate model |
| `reports/robustness.csv` | Scores for every robustness scenario, on all flows and on well-known-port flows |
| `reports/robustness.json` | Robustness scenarios plus shortcut shares and chronological-split periods |
| `build/pipeline_success.json` | Execution manifest written by the runner |
| `plots/graph_*.png` | Figures captured during headless execution |

## Configuration

Shared settings live in [`src/config.py`](src/config.py):

- `RANDOM_STATE = 42`
- `TEST_SIZE = 0.20`
- `SPLIT_STRATEGY = "stratified"`
- `INCLUDE_IDENTIFIERS = False`
- `PROTOCOL_CODE_MAP = {0: "TCP", 1: "UDP", 2: "ICMP"}` (other codes are treated as missing)
- `CV_FOLDS = 5`
- `DECISION_THRESHOLD = 0.5`

Keep the split seed and feature plan stable when comparing experiments. If the
input schema changes, update the shared configuration and the cleaning stage
together so the generated reports remain trustworthy.

## Reproducibility checklist

Before using a generated dataset in an experiment:

1. confirm the raw file is the intended capture;
2. run `python scripts/run_pipeline.py` from the repository root;
3. inspect `build/pipeline_success.json`;
4. review `reports/cleaning_log.json` and `reports/outlier_summary.csv`;
5. verify `feature_plan.json` matches the experiment design; and
6. load the preprocessor from `models/preprocessor.joblib` rather than fitting
   a second preprocessor on combined train/test data.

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
  `requirements.txt`.

## License

No license file is currently included. Treat this repository as
all-rights-reserved unless the project owner provides separate permission.
