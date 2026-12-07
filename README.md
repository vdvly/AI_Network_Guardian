<div align="center">

# AI Network Guardian

### Leakage-safe intrusion detection on network flows, with a live demo

Clean raw traffic captures, derive useful flow features, train a classifier that
separates benign from malicious flows, and watch it work in a live dashboard.

<p>
  <img src="https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white" alt="Python 3.10 or newer">
  <img src="https://img.shields.io/badge/Notebooks-5-F37626?logo=jupyter&logoColor=white" alt="Five Jupyter notebooks">
  <img src="https://img.shields.io/badge/Status-reproducible-2ea44f" alt="Reproducible pipeline">
</p>

</div>

---

## What this project does

AI Network Guardian detects malicious network traffic from flow records. It
prepares labelled network-flow data with a strong focus on **data quality,
feature construction, and leakage prevention**, trains and evaluates a
classifier, and serves it in a local **live-monitoring demo**.

Starting with `data/raw/network_traffic.csv`, the pipeline:

1. validates and cleans the input schema;
2. canonicalizes types and column definitions;
3. creates a reproducible, stratified 80/20 train/test split;
4. enriches each flow with rate, ratio, time, port, and network-context features;
5. fits the preprocessing pipeline on **TRAIN only**;
6. writes datasets and proof artifacts for inspection;
7. selects a classifier with cross-validation on **TRAIN only** and evaluates it
   once on the held-out TEST set; and
8. exports a single model artifact that scores raw flows end to end.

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
python -m pip install -r requirements.txt
```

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
repeatable, headless execution.

Run the focused unit tests with:

```bash
python -m unittest tests.test_pipeline
```

For strict type checking, install the development dependencies and run Pyright:

```bash
python -m pip install -r requirements-dev.txt
pyright
```

Pyright is configured to check against Python 3.14, matching the development
interpreter; the pipeline's runtime minimum remains Python 3.10.

### 5. Start the live demo

```bash
python demo/server.py
```

This opens `http://127.0.0.1:8000/` in your browser (use `--port` to change the
port, `--no-browser` to skip opening it). It needs no extra packages and no
internet connection. The dashboard has three tabs:

- **Live monitor:** replays the 2,001 held-out TEST flows in time order through
  the model, showing a traffic feed, threat alerts, live accuracy against the
  true labels, and a traffic timeline.
- **Analyze a flow:** score any flow you type in, or one-click scenarios
  (normal web browsing, DNS lookup, port scan, data exfiltration, RDP brute
  force). Each verdict lists which measurements fall outside the range of
  normal training traffic.
- **How the model works:** pipeline overview, test metrics, confusion matrix,
  ROC curve, feature importance, and the cross-validation comparison.

## Repository layout

```text
.
├── data/
│   ├── raw/                 # Source network-traffic capture
│   └── processed/           # Cleaned, split, and model-ready tables
├── demo/
│   ├── server.py            # Live demo server (standard library only)
│   └── index.html           # Dashboard page
├── models/                  # Train-fitted preprocessor and classifier
├── notebooks/               # Ordered pipeline stages (01-05)
├── plots/                   # Persisted figures from the runner
├── reports/                 # Cleaning, exclusion, outlier, and feature reports
├── scripts/
│   └── run_pipeline.py      # Headless pipeline entry point
├── src/
│   ├── cleaning.py          # Schema validation and cleaning reports
│   ├── config.py            # Shared paths, schema, and split settings
│   ├── enrichment.py        # Derived features and train-only preprocessing
│   ├── integration.py       # Train/test split and feature plan
│   ├── training.py          # Model selection, evaluation, and export
│   └── transformation.py    # Canonical datetime, protocol, port, and IP values
├── tests/
│   └── test_pipeline.py     # Focused cleaning, feature, and training tests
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

- The dataset is very cleanly separable, which is why scores are close to
  perfect. Benign flows only use well-known destination ports, so destination
  port range is the most important feature. Expect lower scores on real
  captures.
- The demo replays recorded flows; it does not capture live packets.
- The pipeline expects the fixed CSV schema above.
- The preprocessor is an experiment artifact, not a production model registry
  entry.
- Results depend on the supplied capture and the versions installed from
  `requirements.txt`.

## License

No license file is currently included. Treat this repository as
all-rights-reserved unless the project owner provides separate permission.
