"""Input validation, cleaning, and cleaning-stage reports."""

from __future__ import annotations

import json
from dataclasses import dataclass

import numpy as np
import pandas as pd

from guardian import config as cfg

__all__ = ["CleaningResult", "clean_data", "run_cleaning"]


@dataclass
class CleaningResult:
    """Bundle the cleaned rows and audit tables returned by cleaning."""

    frame: pd.DataFrame
    log: dict[str, object]
    outliers: pd.DataFrame


def _validate_schema(frame: pd.DataFrame) -> None:
    """Raise an error listing required input columns that are absent."""
    missing_columns = sorted(set(cfg.REQUIRED_COLUMNS) - set(frame.columns))
    if missing_columns:
        raise ValueError(f"Raw data is missing required columns: {missing_columns}")


def _coerce_numeric_columns(frame: pd.DataFrame) -> dict[str, int]:
    """Convert measurement, address, and port columns to numeric values.

    Values that cannot be parsed become missing, and each column's invalid
    conversion count is returned for the audit log.
    """
    invalid_counts: dict[str, int] = {}
    numeric_columns = [
        *cfg.NUMERIC_COLS,
        cfg.SRC_PORT,
        cfg.DST_PORT,
        cfg.SRC_IP,
        cfg.DST_IP,
    ]

    for column in numeric_columns:
        original = frame[column]
        converted = pd.to_numeric(original, errors="coerce")
        # Count only values that were present but could not be converted.
        invalid_mask = original.notna() & converted.isna()
        invalid_counts[column] = int(invalid_mask.sum())
        frame[column] = converted

    return invalid_counts


def _validate_numeric_ranges(frame: pd.DataFrame) -> dict[str, int]:
    """Replace negative measurements and out-of-range network values with NaN."""
    numeric_columns = (
        *cfg.NUMERIC_COLS,
        cfg.SRC_PORT,
        cfg.DST_PORT,
        cfg.SRC_IP,
        cfg.DST_IP,
    )
    invalid_counts = {column: 0 for column in numeric_columns}
    for column in cfg.NUMERIC_COLS:
        # Negative flow measurements are invalid but should not drop a row.
        invalid_mask = frame[column] < 0
        invalid_counts[column] += int(invalid_mask.sum())
        frame.loc[invalid_mask, column] = np.nan

    valid_ranges = {
        cfg.SRC_PORT: (0, 65535),
        cfg.DST_PORT: (0, 65535),
        cfg.SRC_IP: (0, 4294967295),
        cfg.DST_IP: (0, 4294967295),
    }
    # IPv4 addresses and transport ports must fit their standard bit ranges.
    for column, (minimum, maximum) in valid_ranges.items():
        invalid_mask = (frame[column] < minimum) | (frame[column] > maximum)
        invalid_counts[column] += int(invalid_mask.sum())
        frame.loc[invalid_mask, column] = np.nan

    return invalid_counts


def _replace_infinite_measurements(frame: pd.DataFrame) -> int:
    """Replace infinite measurement values with NaN and return their count."""
    infinite_count = 0
    for column in cfg.NUMERIC_COLS:
        numeric_values = pd.to_numeric(frame[column], errors="coerce")
        infinite_mask = np.isinf(numeric_values)
        infinite_count += int(infinite_mask.sum())
        frame.loc[infinite_mask, column] = np.nan
    return infinite_count


def _outlier_summary(frame: pd.DataFrame) -> pd.DataFrame:
    """Summarize per-feature IQR outliers overall and by traffic label."""
    rows: list[dict[str, str | int | float]] = []
    for column in cfg.NUMERIC_COLS:
        values = frame[column]
        first_quartile, third_quartile = values.quantile([0.25, 0.75])
        interquartile_range = third_quartile - first_quartile
        # The 1.5-IQR rule flags unusually low or high observations.
        outlier_mask = (values < first_quartile - 1.5 * interquartile_range) | (
            values > third_quartile + 1.5 * interquartile_range
        )
        rows.append(
            {
                "column": column,
                "outliers": int(outlier_mask.sum()),
                "share": float(outlier_mask.mean()),
                "share_in_normal": float(outlier_mask[frame[cfg.LABEL] == 0].mean()),
                "share_in_anomalous": float(outlier_mask[frame[cfg.LABEL] == 1].mean()),
            }
        )

    return pd.DataFrame(rows).sort_values("share", ascending=False)


def clean_data(raw_frame: pd.DataFrame) -> CleaningResult:
    """Validate and clean a raw capture while preserving invalid rows.

    Missing labels and exact duplicate records are removed; invalid feature
    values are retained as missing values and described in the audit log.

    Raises:
        ValueError: if required columns are missing or the label is not binary.
    """
    _validate_schema(raw_frame)

    # Preserve the input row identity so later outputs can be traced to source.
    frame = raw_frame.copy()
    frame.insert(0, cfg.ROW_ID, np.arange(len(frame)))
    log: dict[str, object] = {
        "raw_file": cfg.RAW_FILE,
        "raw_rows": len(raw_frame),
        "raw_columns": int(raw_frame.shape[1]),
        "infinite_values_set_to_nan": 0,
        "rows_dropped_missing_label": 0,
        "exact_duplicates_removed": 0,
        "invalid_cells_set_to_nan": {},
        "class_counts": {},
        "clean_rows": 0,
        "clean_columns": 0,
        "rows_removed_total": 0,
    }

    frame[cfg.LABEL] = pd.to_numeric(frame[cfg.LABEL], errors="coerce")
    observed_labels = sorted(frame[cfg.LABEL].dropna().unique().tolist())
    if observed_labels != [0, 1]:
        raise ValueError(
            f"Expected both binary labels 0 and 1; received {observed_labels}"
        )
    log["infinite_values_set_to_nan"] = _replace_infinite_measurements(frame)

    # Rows without a target cannot be used in supervised train/test data.
    missing_label_count = int(frame[cfg.LABEL].isna().sum())
    frame = frame.dropna(subset=[cfg.LABEL]).copy()
    log["rows_dropped_missing_label"] = missing_label_count

    # Exclude the generated row ID so identical source records count as duplicates.
    duplicate_mask = frame.duplicated(
        subset=[column for column in frame.columns if column != cfg.ROW_ID],
        keep="first",
    )
    duplicate_count = int(duplicate_mask.sum())
    frame = frame.loc[~duplicate_mask].copy()
    log["exact_duplicates_removed"] = duplicate_count

    invalid_counts = _coerce_numeric_columns(frame)
    range_invalid_counts = _validate_numeric_ranges(frame)
    for column, count in range_invalid_counts.items():
        invalid_counts[column] += count
    log["invalid_cells_set_to_nan"] = invalid_counts

    class_counts: dict[int, int] = {
        0: int((frame[cfg.LABEL] == 0).sum()),
        1: int((frame[cfg.LABEL] == 1).sum()),
    }
    # Record final dimensions and label balance alongside cleaning actions.
    log.update(
        {
            "class_counts": class_counts,
            "clean_rows": len(frame),
            "clean_columns": int(frame.shape[1]),
            "rows_removed_total": int(len(raw_frame) - len(frame)),
        }
    )

    return CleaningResult(
        frame=frame,
        log=log,
        outliers=_outlier_summary(frame),
    )


def run_cleaning() -> CleaningResult:
    """Load raw input, execute cleaning, and write stage outputs and reports."""
    cfg.DATA_PROCESSED.mkdir(parents=True, exist_ok=True)
    cfg.REPORTS.mkdir(parents=True, exist_ok=True)

    raw_frame: pd.DataFrame = pd.read_csv(cfg.RAW_PATH)
    result = clean_data(raw_frame)
    # Persist the cleaned table and a separate summary of unusual measurements.
    result.frame.to_csv(cfg.DATA_PROCESSED / cfg.FLOWS_CLEAN_FILE, index=False)
    result.outliers.to_csv(cfg.REPORTS / "outlier_summary.csv", index=False)

    import matplotlib.pyplot as plt
    import seaborn as sns

    sns.set_theme(style="whitegrid")
    _, axis = plt.subplots()
    # The class-count chart makes label imbalance visible after cleaning.
    sns.countplot(x=cfg.LABEL, data=result.frame, ax=axis)
    plt.title("Class distribution after cleaning")

    # Keep a machine-readable record of row and cell changes.
    (cfg.REPORTS / "cleaning_log.json").write_text(
        json.dumps(result.log, indent=2),
        encoding="utf-8",
    )
    return result
