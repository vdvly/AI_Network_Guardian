"""Canonicalize cleaned network-flow values and write the transformed table."""

from __future__ import annotations

import ipaddress
from dataclasses import dataclass
from math import isnan
from numbers import Real

import numpy as np
import pandas as pd

from guardian import config as cfg
from guardian.artifacts import require_artifact

__all__ = ["TransformationResult", "run_transformation", "transform_data"]


def _protocol_name(value: object) -> str | None:
    """Return the configured name for a numeric protocol code."""
    if value is None or value is pd.NA:
        return None
    if not isinstance(value, Real):
        raise TypeError(
            f"Protocol code must be numeric, received {type(value).__name__}"
        )
    numeric_value = float(value)
    if isnan(numeric_value):
        return None

    return (cfg.PROTOCOL_CODE_MAP or {}).get(int(numeric_value))


def _format_ipv4(value: object) -> str | None:
    """Convert an integer-encoded IPv4 address to dotted-decimal notation."""
    if value is None or value is pd.NA:
        return None
    if not isinstance(value, Real):
        raise TypeError(
            f"IPv4 address must be numeric, received {type(value).__name__}"
        )
    numeric_value = float(value)
    if isnan(numeric_value):
        return None
    return str(ipaddress.IPv4Address(int(numeric_value)))


def transform_data(frame: pd.DataFrame) -> pd.DataFrame:
    """Return a copy with canonical datetime, protocol, port, and IP values.

    Keeping this operation on a copy leaves the input frame unchanged.

    Raises:
        TypeError: if a protocol code or IP address is not numeric.
        ValueError: if a timestamp or IPv4 address cannot be parsed.
    """
    transformed = frame.copy()
    # Standardize timestamp parsing and protocol labels for consistent analysis.
    transformed[cfg.TIME] = pd.to_datetime(transformed[cfg.TIME])
    transformed[cfg.PROTOCOL] = (
        transformed[cfg.PROTOCOL].map(_protocol_name).astype("string")
    )

    for column in (cfg.SRC_PORT, cfg.DST_PORT):
        # Nullable integer dtype preserves missing ports without using floats.
        transformed[column] = (
            pd.to_numeric(transformed[column], errors="coerce").round().astype("Int64")
        )

    for column in (cfg.SRC_IP, cfg.DST_IP):
        # Convert integer IP encodings to a consistent readable representation.
        transformed[column] = transformed[column].map(_format_ipv4).astype("string")

    return transformed


@dataclass
class TransformationResult:
    """Return the canonicalized flow table."""

    frame: pd.DataFrame


def run_transformation() -> TransformationResult:
    """Read cleaned data, report a consistency check, and save transformed data."""
    source_path = require_artifact(
        cfg.DATA_PROCESSED / cfg.FLOWS_CLEAN_FILE, "cleaning"
    )
    frame: pd.DataFrame = pd.read_csv(source_path)
    transformed = transform_data(frame)

    # Check that the supplied bytes-per-packet field agrees with its formula.
    consistency = np.isclose(
        transformed[cfg.BYTES_PER_PACKET],
        transformed[cfg.BYTES_SENT] / transformed[cfg.PACKETS],
        equal_nan=False,
    ).mean()
    print(
        f"{cfg.BYTES_PER_PACKET} == {cfg.BYTES_SENT} / {cfg.PACKETS}: "
        f"{consistency:.1%} of rows"
    )

    transformed.to_csv(cfg.DATA_PROCESSED / cfg.FLOWS_TRANSFORMED_FILE, index=False)
    return TransformationResult(frame=transformed)
