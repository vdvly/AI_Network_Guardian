"""Shared paths, schema, and settings for the network-flow pipeline.

Treat these settings as fixed once the package is imported: several modules
derive constants from them at import time (feature families, demo paths), so
changing a toggle mid-process is not supported. Functions that support
variants take explicit arguments instead.
"""

from pathlib import Path
from typing import Literal

ROOT = Path(__file__).resolve().parents[1]
# Shared directories used by every pipeline stage.
DATA_RAW = ROOT / "data" / "raw"
DATA_PROCESSED = ROOT / "data" / "processed"
MODELS = ROOT / "models"
REPORTS = ROOT / "reports"
PLOTS = ROOT / "plots"

# Stable split settings make generated datasets reproducible.
RANDOM_STATE = 42
TEST_SIZE = 0.20
RAW_FILE = "network_traffic.csv"
RAW_PATH = DATA_RAW / RAW_FILE

# Artifact filenames shared by a stage's writer and its readers.
FLOWS_CLEAN_FILE = "flows_clean.csv"
FLOWS_TRANSFORMED_FILE = "flows_transformed.csv"
TRAIN_FILE = "train.csv"
TEST_FILE = "test.csv"
X_TRAIN_FILE = "X_train.csv"
X_TEST_FILE = "X_test.csv"
Y_TRAIN_FILE = "y_train.csv"
Y_TEST_FILE = "y_test.csv"
MODEL_METRICS_FILE = "model_metrics.json"
ROBUSTNESS_FILE = "robustness.json"
PREPROCESSOR_FILE = "preprocessor.joblib"

# Column names for the input schema and pipeline-generated row identity.
TIME = "time"
ROW_ID = "row_id"
SRC_IP = "source_ip_int"
DST_IP = "destination_ip_int"
SRC_PORT = "source_port"
DST_PORT = "destination_port"
PROTOCOL = "protocol"
DURATION = "duration"
PACKETS = "packet_count"
BYTES_SENT = "bytes_sent"
BYTES_RECEIVED = "bytes_received"
LABEL = "label"
BYTES_PER_PACKET = "bytes_per_packet"

# Measurements used as numeric input features.
NUMERIC_COLS = (
    DURATION,
    PACKETS,
    BYTES_SENT,
    BYTES_RECEIVED,
    BYTES_PER_PACKET,
)
# Every raw input file must provide these columns before cleaning can begin.
REQUIRED_COLUMNS = (
    TIME,
    SRC_IP,
    DST_IP,
    SRC_PORT,
    DST_PORT,
    PROTOCOL,
    DURATION,
    PACKETS,
    BYTES_SENT,
    BYTES_RECEIVED,
    LABEL,
    BYTES_PER_PACKET,
)

# Select either a random stratified split or a chronological split.
SPLIT_STRATEGY: Literal["stratified", "time"] = "stratified"
# Identifiers are context by default, not model predictors.
INCLUDE_IDENTIFIERS = False
# Map dataset protocol codes to human-readable names.
PROTOCOL_CODE_MAP: dict[int, str] | None = {
    0: "TCP",
    1: "UDP",
    2: "ICMP",
}

# Time-of-day features describe when this capture's attacks happened (all
# between 20:00 and 02:00), not how attacks behave, so they are excluded from
# the model by default. The robustness stage measures what they would add.
INCLUDE_TIME_FEATURES = False

# Model selection and scoring settings.
CV_FOLDS = 5
# Candidates are ranked by average precision (area under the precision-recall
# curve), which suits the minority malicious class better than accuracy or F1.
SELECTION_METRIC = "average_precision"
# The decision threshold is chosen on out-of-fold TRAIN predictions to maximize
# F-beta; beta < 1 weights precision (fewer false alarms) above recall.
THRESHOLD_BETA = 0.5
MODEL_FILE = "guardian_model.joblib"
