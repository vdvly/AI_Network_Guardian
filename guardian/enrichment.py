"""Derive flow features and fit leakage-safe model preprocessing."""

from __future__ import annotations

import ipaddress
import json
from collections.abc import Sequence
from dataclasses import dataclass
from math import isnan
from numbers import Real

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

from guardian import config as cfg
from guardian.artifacts import require_artifact

__all__ = [
    "CATEGORICAL_FEATURES",
    "NUMERIC_FEATURES",
    "PORT_FEATURES",
    "TIME_FEATURES",
    "WELL_KNOWN_PORT_LIMIT",
    "EnrichmentResult",
    "add_flow_features",
    "build_preprocessor",
    "choose_log_features",
    "encoded_column_owners",
    "model_frame",
    "run_enrichment",
    "safe_divide",
]

# Port-bucket features: derived from the numeric ports, modelled as categories.
PORT_FEATURES = ("src_port_range", "dst_port_range")
# Ports below this value are well-known (system) ports.
WELL_KNOWN_PORT_LIMIT = 1024

# Features computed from each flow, not learned across the full dataset.
DERIVED_FEATURES = (
    "total_bytes",
    "total_bytes_per_packet",
    "out_in_byte_ratio",
    "packets_per_sec",
    "bytes_sent_per_sec",
    "bytes_received_per_sec",
    "total_bytes_per_sec",
    "is_zero_duration",
    "src_port_range",
    "dst_port_range",
    "hour_sin",
    "hour_cos",
    "day_of_week",
    "is_weekend",
    "src_is_private",
    "dst_is_private",
    "same_subnet_24",
)

# Numeric measurements considered for a log1p transform when their training
# values are non-negative, varied, and strongly right-skewed.
LOG_FEATURES = (
    "duration",
    "packet_count",
    "bytes_sent",
    "bytes_per_packet",
    "total_bytes",
    "total_bytes_per_packet",
    "out_in_byte_ratio",
    "packets_per_sec",
    "bytes_sent_per_sec",
    "bytes_received_per_sec",
    "total_bytes_per_sec",
)

# Clock-based features; excluded from the model unless INCLUDE_TIME_FEATURES.
TIME_FEATURES = ("hour_sin", "hour_cos", "day_of_week", "is_weekend")

# Every numeric candidate, before the time-feature setting is applied.
ALL_NUMERIC_FEATURES: tuple[str, ...] = (
    *cfg.NUMERIC_COLS,
    *(feature for feature in DERIVED_FEATURES if feature not in PORT_FEATURES),
)
# Model inputs shared by enrichment, training, and live scoring.
NUMERIC_FEATURES: tuple[str, ...] = tuple(
    feature
    for feature in ALL_NUMERIC_FEATURES
    if cfg.INCLUDE_TIME_FEATURES or feature not in TIME_FEATURES
)
CATEGORICAL_FEATURES: tuple[str, ...] = (
    cfg.PROTOCOL,
    *PORT_FEATURES,
    *((cfg.SRC_IP, cfg.DST_IP) if cfg.INCLUDE_IDENTIFIERS else ()),
)


@dataclass
class EnrichmentResult:
    """Return enriched rows, leakage diagnostics, and preprocessing metadata."""

    train_enriched: pd.DataFrame
    test_enriched: pd.DataFrame
    leakage: pd.DataFrame
    output_feature_names: list[str]
    numeric_features: list[str]
    categorical_features: list[str]
    log_features: list[str]


def safe_divide(numerator: pd.Series, denominator: pd.Series) -> pd.Series:
    """Divide numeric series: zero for non-positive denominators, NaN if missing."""
    numerator = pd.to_numeric(numerator, errors="coerce")
    denominator = pd.to_numeric(denominator, errors="coerce")
    return (
        (numerator / denominator)
        .where(denominator > 0, 0)
        .where(
            numerator.notna() & denominator.notna(),
            np.nan,
        )
    )


def _port_range(values: pd.Series) -> pd.Series:
    """Group ports into standard well-known, registered, dynamic, or missing bins."""
    numeric_values = pd.to_numeric(values, errors="coerce")
    categories = np.select(
        [
            numeric_values.between(0, WELL_KNOWN_PORT_LIMIT - 1),
            numeric_values.between(WELL_KNOWN_PORT_LIMIT, 49151),
            numeric_values >= 49152,
        ],
        ["well_known", "registered", "dynamic"],
        default="missing",
    )
    return pd.Series(categories, index=values.index)


def _ip_string(value: object) -> str | None:
    """Accept an IP string or missing value; reject unsupported input types."""
    if value is None or value is pd.NA:
        return None
    if isinstance(value, str):
        return value
    if isinstance(value, Real) and isnan(value):
        return None
    raise TypeError(
        f"IP address must be text or missing, received {type(value).__name__}"
    )


def _is_private_address(value: object) -> float:
    """Return 1.0 for a private IP, 0.0 for public, and NaN when missing."""
    address = _ip_string(value)
    if address is None:
        return np.nan
    return float(ipaddress.ip_address(address).is_private)


def _network_24(value: object) -> ipaddress.IPv4Network | ipaddress.IPv6Network | None:
    """Return the /24 network containing an address, if it is present.

    The network uses the address's own version, so IPv4 and IPv6 are accepted
    consistently with ``_is_private_address``.
    """
    address = _ip_string(value)
    if address is None:
        return None
    return ipaddress.ip_network(f"{address}/24", strict=False)


def add_flow_features(frame: pd.DataFrame) -> pd.DataFrame:
    """Return a copy with per-flow traffic, time, port, and IP context features.

    IP columns must hold text addresses or missing values.

    Raises:
        TypeError: if an IP column holds a non-text, non-missing value.
        ValueError: if ``time`` cannot be parsed as datetimes.
    """
    enriched = frame.copy()
    enriched[cfg.TIME] = pd.to_datetime(enriched[cfg.TIME])
    total_bytes = enriched[cfg.BYTES_SENT] + enriched[cfg.BYTES_RECEIVED]

    # Traffic totals and rates describe volume and speed for this individual flow.
    enriched["total_bytes"] = total_bytes
    enriched["total_bytes_per_packet"] = safe_divide(total_bytes, enriched[cfg.PACKETS])
    enriched["out_in_byte_ratio"] = safe_divide(
        enriched[cfg.BYTES_SENT], enriched[cfg.BYTES_RECEIVED]
    )
    enriched["packets_per_sec"] = safe_divide(
        enriched[cfg.PACKETS], enriched[cfg.DURATION]
    )
    enriched["bytes_sent_per_sec"] = safe_divide(
        enriched[cfg.BYTES_SENT], enriched[cfg.DURATION]
    )
    enriched["bytes_received_per_sec"] = safe_divide(
        enriched[cfg.BYTES_RECEIVED], enriched[cfg.DURATION]
    )
    enriched["total_bytes_per_sec"] = safe_divide(total_bytes, enriched[cfg.DURATION])
    # Keep zero-duration flows identifiable rather than relying only on rates.
    enriched["is_zero_duration"] = (enriched[cfg.DURATION] == 0).astype(float)
    enriched["src_port_range"] = _port_range(enriched[cfg.SRC_PORT])
    enriched["dst_port_range"] = _port_range(enriched[cfg.DST_PORT])
    # Cyclical encoding keeps 23:00 and 00:00 neighbours instead of 23 apart.
    hour = enriched[cfg.TIME].dt.hour + enriched[cfg.TIME].dt.minute / 60
    enriched["hour_sin"] = np.sin(2 * np.pi * hour / 24)
    enriched["hour_cos"] = np.cos(2 * np.pi * hour / 24)
    enriched["day_of_week"] = enriched[cfg.TIME].dt.day_of_week.astype(float)
    enriched["is_weekend"] = (enriched["day_of_week"] >= 5).astype(float)
    # IP context flags describe endpoint privacy and shared /24 network membership.
    enriched["src_is_private"] = enriched[cfg.SRC_IP].map(_is_private_address)
    enriched["dst_is_private"] = enriched[cfg.DST_IP].map(_is_private_address)

    source_networks = enriched[cfg.SRC_IP].map(_network_24)
    destination_networks = enriched[cfg.DST_IP].map(_network_24)
    same_subnet = source_networks == destination_networks
    enriched["same_subnet_24"] = same_subnet.astype(float).where(
        source_networks.notna() & destination_networks.notna(),
        np.nan,
    )
    return enriched


def model_frame(
    frame: pd.DataFrame,
    numeric_features: Sequence[str] = NUMERIC_FEATURES,
    categorical_features: Sequence[str] = CATEGORICAL_FEATURES,
) -> pd.DataFrame:
    """Select model columns from enriched flows and coerce their types."""
    model_data: pd.DataFrame = pd.DataFrame(index=frame.index)
    for column in numeric_features:
        model_data[column] = pd.to_numeric(frame[column], errors="coerce")
    for column in categorical_features:
        # Normalize missing to NaN: sklearn's imputer cannot test pd.NA in objects.
        model_data[column] = frame[column].astype("object").fillna(np.nan)
    return model_data


def choose_log_features(
    train_matrix: pd.DataFrame,
    numeric_features: Sequence[str],
) -> list[str]:
    """Pick log1p candidates that are non-negative, varied, and right-skewed in TRAIN."""
    log_features: list[str] = []
    for column in LOG_FEATURES:
        if column not in numeric_features:
            continue
        feature_values: pd.Series = train_matrix[column]
        minimum: float = np.asarray(
            feature_values.min(),
            dtype=np.float64,
        ).item()
        unique_values: int = feature_values.nunique()
        skewness: float = np.asarray(
            feature_values.skew(),
            dtype=np.float64,
        ).item()
        if minimum >= 0 and unique_values > 2 and skewness > 2:
            log_features.append(column)
    return log_features


def _leakage_report(
    frame: pd.DataFrame,
    numeric_features: list[str],
    categorical_features: list[str],
) -> pd.DataFrame:
    """Measure how strongly each feature alone predicts the target in training."""
    target = frame[cfg.LABEL].astype(int)
    checks: list[tuple[str, str, float]] = []

    for column in numeric_features:
        values = pd.to_numeric(frame[column], errors="coerce")
        # Median filling is only for this diagnostic; the fitted pipeline handles imputation.
        values = values.fillna(values.median())
        if values.nunique() > 1:
            auc = roc_auc_score(target, values)
            checks.append((column, "numeric", float(max(auc, 1 - auc))))

    for column in categorical_features:
        values = frame[column].astype("object").fillna("missing")
        # Score the share of rows covered by each category's majority class.
        power = pd.crosstab(values, target).max(axis=1).sum() / len(values)
        checks.append((column, "categorical", float(power)))

    leakage: pd.DataFrame = pd.DataFrame(
        checks,
        columns=["feature", "kind", "single_feature_power"],
    )
    return leakage.sort_values("single_feature_power", ascending=False)


def build_preprocessor(
    numeric_features: Sequence[str],
    categorical_features: Sequence[str],
    log_features: Sequence[str],
) -> ColumnTransformer:
    """Build separate imputation/scaling pipelines for each feature family."""
    plain_numeric_features = [
        column for column in numeric_features if column not in log_features
    ]
    # Order matters: impute before log1p (missing values are not loggable) and
    # scale after it, so the scaler sees the logged distribution.
    log_pipeline = Pipeline(
        [
            ("impute", SimpleImputer(strategy="median")),
            (
                "log1p",
                FunctionTransformer(np.log1p, feature_names_out="one-to-one"),
            ),
            ("scale", StandardScaler()),
        ]
    )
    numeric_pipeline = Pipeline(
        [
            ("impute", SimpleImputer(strategy="median")),
            ("scale", StandardScaler()),
        ]
    )
    # Unknown categories at inference time are ignored by the one-hot encoder.
    categorical_pipeline = Pipeline(
        [
            (
                "impute",
                SimpleImputer(strategy="constant", fill_value="missing"),
            ),
            (
                "onehot",
                # Two-category features keep one column; unseen categories map to zeros.
                OneHotEncoder(
                    drop="if_binary",
                    handle_unknown="ignore",
                    sparse_output=False,
                ),
            ),
        ]
    )

    # Omit empty feature groups so ColumnTransformer receives only valid blocks.
    transformers = [
        ("num_log", log_pipeline, list(log_features)),
        ("num", numeric_pipeline, plain_numeric_features),
        ("cat", categorical_pipeline, list(categorical_features)),
    ]
    return ColumnTransformer(
        [block for block in transformers if block[2]],
        remainder="drop",
        verbose_feature_names_out=False,
    )


def encoded_column_owners(preprocessor: ColumnTransformer) -> dict[str, list[int]]:
    """Map each source column to the encoded output positions it produces.

    ``preprocessor`` must be fitted. Numeric blocks pass one output per input
    column; a categorical block expands each column to its one-hot categories.
    Ownership is read from the fitted blocks' own metadata, never from the
    generated feature-name strings, so a preprocessing change cannot silently
    misattribute columns.
    """
    owners: dict[str, list[int]] = {}
    for block, transformer, columns in preprocessor.transformers_:
        indices = preprocessor.output_indices_.get(block)
        if indices is None or isinstance(transformer, str):
            continue
        encoder = (
            transformer.named_steps.get("onehot")
            if isinstance(transformer, Pipeline)
            else transformer
        )
        if isinstance(encoder, OneHotEncoder):
            dropped = encoder.drop_idx_
            widths = [
                len(categories) - (0 if drop is None else 1)
                for categories, drop in zip(
                    encoder.categories_,
                    dropped
                    if dropped is not None
                    else [None] * len(encoder.categories_),
                )
            ]
        else:
            widths = [1] * len(columns)
        position = int(indices.start)
        for column, width in zip(columns, widths):
            owners[str(column)] = list(range(position, position + width))
            position += width
    return owners


# Human-readable formula and missing-value rule for every model candidate.
FEATURE_FORMULAS: dict[str, tuple[str, str]] = {
    cfg.DURATION: ("raw: flow duration in seconds", "negative/invalid -> missing"),
    cfg.PACKETS: ("raw: packets in the flow", "negative/invalid -> missing"),
    cfg.BYTES_SENT: (
        "raw: bytes from source to destination",
        "negative/invalid -> missing",
    ),
    cfg.BYTES_RECEIVED: (
        "raw: bytes from destination to source",
        "negative/invalid -> missing",
    ),
    cfg.BYTES_PER_PACKET: (
        "raw: bytes_sent / packet_count",
        "negative/invalid -> missing",
    ),
    "total_bytes": ("bytes_sent + bytes_received", "missing if either part is missing"),
    "total_bytes_per_packet": (
        "total_bytes / packet_count",
        "0 when packet_count is 0",
    ),
    "out_in_byte_ratio": ("bytes_sent / bytes_received", "0 when bytes_received is 0"),
    "packets_per_sec": ("packet_count / duration", "0 when duration is 0"),
    "bytes_sent_per_sec": ("bytes_sent / duration", "0 when duration is 0"),
    "bytes_received_per_sec": ("bytes_received / duration", "0 when duration is 0"),
    "total_bytes_per_sec": ("total_bytes / duration", "0 when duration is 0"),
    "is_zero_duration": ("1 if duration == 0 else 0", "missing duration -> 0"),
    "hour_sin": ("sin(2*pi*hour/24), hour includes minutes", "from the flow timestamp"),
    "hour_cos": ("cos(2*pi*hour/24), hour includes minutes", "from the flow timestamp"),
    "day_of_week": ("weekday, Monday = 0 ... Sunday = 6", "from the flow timestamp"),
    "is_weekend": ("1 if day_of_week >= 5 else 0", "from the flow timestamp"),
    "src_is_private": (
        "1 if the source IP is private/reserved per ipaddress.is_private else 0",
        "missing IP -> missing",
    ),
    "dst_is_private": (
        "1 if the destination IP is private/reserved per ipaddress.is_private else 0",
        "missing IP -> missing",
    ),
    "same_subnet_24": (
        "1 if source and destination share a /24 network",
        "missing IP -> missing",
    ),
    cfg.PROTOCOL: (
        "protocol code mapped to TCP / UDP / ICMP",
        "unmapped code -> 'missing'",
    ),
    "src_port_range": (
        "source port: well_known <1024, registered <49152, dynamic",
        "missing port -> 'missing'",
    ),
    "dst_port_range": (
        "destination port: same bins as src_port_range",
        "missing port -> 'missing'",
    ),
}


def _save_feature_dictionary(
    numeric_features: Sequence[str],
    categorical_features: Sequence[str],
    log_features: Sequence[str],
) -> None:
    """Write each candidate feature's formula, encoding, and model status."""
    definitions: list[dict[str, str]] = []
    for feature in [*ALL_NUMERIC_FEATURES, *CATEGORICAL_FEATURES]:
        formula, missing_rule = FEATURE_FORMULAS.get(feature, ("", ""))
        if feature in CATEGORICAL_FEATURES:
            encoding = "impute 'missing' -> one-hot (one column if binary)"
        elif feature in log_features:
            encoding = "median impute -> log1p -> standard scale"
        else:
            encoding = "median impute -> standard scale"
        in_model = feature in numeric_features or feature in categorical_features
        if in_model:
            status = "model input"
        elif feature in TIME_FEATURES:
            status = "excluded: time-of-day shortcut (INCLUDE_TIME_FEATURES)"
        else:
            status = "excluded"
        definitions.append(
            {
                "feature": feature,
                "kind": "categorical" if feature in CATEGORICAL_FEATURES else "numeric",
                "formula": formula,
                "missing/zero handling": missing_rule,
                "encoding": encoding,
                "status": status,
            }
        )
    pd.DataFrame(definitions).to_csv(
        cfg.REPORTS / "feature_dictionary.csv",
        index=False,
    )


def run_enrichment() -> EnrichmentResult:
    """Enrich both splits, fit preprocessing on training rows, and save artifacts.

    The test split is transformed by the fitted training preprocessor but never
    participates in fitting its imputers, scalers, or category vocabulary.
    """
    cfg.DATA_PROCESSED.mkdir(parents=True, exist_ok=True)
    cfg.MODELS.mkdir(parents=True, exist_ok=True)
    cfg.REPORTS.mkdir(parents=True, exist_ok=True)

    train: pd.DataFrame = pd.read_csv(
        require_artifact(cfg.DATA_PROCESSED / cfg.TRAIN_FILE, "splitting")
    )
    test: pd.DataFrame = pd.read_csv(
        require_artifact(cfg.DATA_PROCESSED / cfg.TEST_FILE, "splitting")
    )
    train[cfg.TIME] = pd.to_datetime(train[cfg.TIME])
    test[cfg.TIME] = pd.to_datetime(test[cfg.TIME])
    train_enriched = add_flow_features(train)
    test_enriched = add_flow_features(test)

    numeric_features = list(NUMERIC_FEATURES)
    categorical_features = list(CATEGORICAL_FEATURES)

    # Check for individual features that may encode the target unusually well.
    leakage = _leakage_report(
        train_enriched,
        numeric_features,
        categorical_features,
    )
    print("Single-feature power above 0.95:")
    print(leakage.loc[leakage["single_feature_power"] > 0.95, "feature"].tolist())

    train_matrix = model_frame(train_enriched, numeric_features, categorical_features)
    test_matrix = model_frame(test_enriched, numeric_features, categorical_features)
    # Choose log transforms using training statistics only.
    log_features = choose_log_features(train_matrix, numeric_features)
    _save_feature_dictionary(numeric_features, categorical_features, log_features)

    # Fit every learned preprocessing step on training features only.
    preprocessor = build_preprocessor(
        numeric_features,
        categorical_features,
        log_features,
    )
    preprocessor.fit(train_matrix)
    transformed_train = preprocessor.transform(train_matrix)
    transformed_test = preprocessor.transform(test_matrix)
    if not isinstance(transformed_train, np.ndarray) or not isinstance(
        transformed_test, np.ndarray
    ):
        raise TypeError("Preprocessor returned an unsupported matrix type")
    feature_names: list[str] = list(preprocessor.get_feature_names_out())

    if np.isnan(transformed_train).any() or np.isnan(transformed_test).any():
        raise ValueError("Preprocessed feature matrices contain missing values")

    # Preserve source row IDs as CSV indexes so feature rows remain traceable.
    train_index = train_enriched[cfg.ROW_ID]
    test_index = test_enriched[cfg.ROW_ID]
    pd.DataFrame(
        transformed_train,
        columns=feature_names,
        index=train_index,
    ).to_csv(cfg.DATA_PROCESSED / cfg.X_TRAIN_FILE)
    pd.DataFrame(
        transformed_test,
        columns=feature_names,
        index=test_index,
    ).to_csv(cfg.DATA_PROCESSED / cfg.X_TEST_FILE)

    train_enriched[cfg.LABEL].set_axis(train_index).to_csv(
        cfg.DATA_PROCESSED / cfg.Y_TRAIN_FILE,
        header=[cfg.LABEL],
    )
    test_enriched[cfg.LABEL].set_axis(test_index).to_csv(
        cfg.DATA_PROCESSED / cfg.Y_TEST_FILE,
        header=[cfg.LABEL],
    )
    # Save the fitted object so downstream inference can use identical transforms.
    joblib.dump(preprocessor, cfg.MODELS / cfg.PREPROCESSOR_FILE)

    # Record output names and feature families for downstream consumers.
    feature_metadata: dict[str, list[str]] = {
        "output_features": feature_names,
        "numeric": numeric_features,
        "categorical": categorical_features,
        "log1p": log_features,
    }
    (cfg.DATA_PROCESSED / "feature_names.json").write_text(
        json.dumps(feature_metadata, indent=2),
        encoding="utf-8",
    )

    return EnrichmentResult(
        train_enriched=train_enriched,
        test_enriched=test_enriched,
        leakage=leakage,
        output_feature_names=feature_names,
        numeric_features=numeric_features,
        categorical_features=categorical_features,
        log_features=log_features,
    )
