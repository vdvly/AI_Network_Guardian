"""Create reproducible train/test splits and document feature decisions."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from typing import Literal

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedShuffleSplit

from guardian import config as cfg
from guardian.artifacts import require_artifact

__all__ = ["FeaturePlan", "IntegrationResult", "run_integration", "split_data"]


@dataclass
class IntegrationResult:
    """Return the train/test split and the reports that describe it."""

    train: pd.DataFrame
    test: pd.DataFrame
    reports: dict[str, object]


@dataclass(frozen=True)
class FeaturePlan:
    """Assign raw transformed columns to roles at split time.

    This is a pre-enrichment plan: it records which raw columns are candidates
    for model features, which are analysis context, and which are excluded.
    The encoded model feature families (NUMERIC_FEATURES, CATEGORICAL_FEATURES)
    are owned by enrichment, which runs after this stage.
    """

    numeric_features: list[str]
    categorical_features: list[str]
    identifiers: list[str]
    port_cols: list[str]
    datetime: str
    feature_candidates: list[str]
    context: list[str]
    excluded: dict[str, str]


def _feature_plan(frame: pd.DataFrame) -> tuple[FeaturePlan, pd.DataFrame]:
    """Describe candidate model features, context columns, and exclusions."""
    numeric_features = list(cfg.NUMERIC_COLS)
    categorical_features = [cfg.PROTOCOL]
    identifiers = [cfg.SRC_IP, cfg.DST_IP]
    port_columns = [cfg.SRC_PORT, cfg.DST_PORT]
    feature_candidates = numeric_features + categorical_features
    context = [cfg.ROW_ID, cfg.TIME, *identifiers, *port_columns]

    # Keep the label separate from predictors and retain raw context only for analysis.
    excluded = {cfg.LABEL: "target (kept separately as y)"}
    if not cfg.INCLUDE_IDENTIFIERS:
        excluded.update(
            {
                column: "identifier: excluded from model features"
                for column in identifiers
            }
        )
    excluded.update(
        {
            column: "raw context: used for enrichment"
            for column in [cfg.ROW_ID, cfg.TIME, *port_columns]
        }
    )

    # Provide a per-column explanation alongside the serialized feature plan.
    column_summary = pd.DataFrame({"column": frame.columns})
    column_summary["status"] = column_summary["column"].map(
        lambda column: "excluded" if column in excluded else "feature candidate"
    )
    column_summary["reason"] = column_summary["column"].map(excluded).fillna("")

    plan = FeaturePlan(
        numeric_features=numeric_features,
        categorical_features=categorical_features,
        identifiers=identifiers,
        port_cols=port_columns,
        datetime=cfg.TIME,
        feature_candidates=feature_candidates,
        context=context,
        excluded=excluded,
    )
    return plan, column_summary


def split_data(
    frame: pd.DataFrame,
    strategy: Literal["stratified", "time"] | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split rows deterministically; ``strategy`` defaults to the configured one."""
    if (strategy or cfg.SPLIT_STRATEGY) == "time":
        # A chronological cut avoids training on future observations.
        ordered = frame.sort_values(cfg.TIME)
        split_index = int(len(ordered) * (1 - cfg.TEST_SIZE))
        return ordered.iloc[:split_index].copy(), ordered.iloc[split_index:].copy()

    # Stratification preserves the class proportions in both random partitions.
    splitter = StratifiedShuffleSplit(
        n_splits=1,
        test_size=cfg.TEST_SIZE,
        random_state=cfg.RANDOM_STATE,
    )
    train_indices, test_indices = next(splitter.split(frame, frame[cfg.LABEL]))
    train: pd.DataFrame = frame.iloc[np.asarray(train_indices, dtype=int)].copy()
    test: pd.DataFrame = frame.iloc[np.asarray(test_indices, dtype=int)].copy()
    return train, test


def run_integration() -> IntegrationResult:
    """Split transformed data, summarize the split, and save tables and metadata."""
    cfg.DATA_PROCESSED.mkdir(parents=True, exist_ok=True)
    cfg.REPORTS.mkdir(parents=True, exist_ok=True)

    frame: pd.DataFrame = pd.read_csv(
        require_artifact(
            cfg.DATA_PROCESSED / cfg.FLOWS_TRANSFORMED_FILE, "transformation"
        )
    )
    frame[cfg.TIME] = pd.to_datetime(frame[cfg.TIME])
    plan, column_summary = _feature_plan(frame)
    column_summary.to_csv(cfg.REPORTS / "excluded_columns.csv", index=False)

    train, test = split_data(frame)
    # Compare class proportions to make the split's balance inspectable.
    class_share = pd.DataFrame(
        {
            "train": train[cfg.LABEL].value_counts(normalize=True),
            "test": test[cfg.LABEL].value_counts(normalize=True),
        }
    ).round(4)

    feature_columns = plan.feature_candidates
    context_columns = plan.context
    # Detect identical candidate features/context occurring on both sides.
    comparison_columns = list(dict.fromkeys([*feature_columns, *context_columns[1:]]))
    overlap_count = (
        train[comparison_columns]
        .merge(
            test[comparison_columns].drop_duplicates(),
            on=comparison_columns,
            how="inner",
        )
        .shape[0]
    )

    # Store reproducibility settings and a leakage-oriented overlap count.
    split_metadata: dict[str, str | float | int] = {
        "strategy": cfg.SPLIT_STRATEGY,
        "test_size": cfg.TEST_SIZE,
        "random_state": cfg.RANDOM_STATE,
        "train_rows": len(train),
        "test_rows": len(test),
        "train_test_feature_twins": int(overlap_count),
    }
    complete_plan: dict[str, object] = {**asdict(plan), "split": split_metadata}

    # Persist split tables and the plan that explains how columns were assigned.
    train.to_csv(cfg.DATA_PROCESSED / cfg.TRAIN_FILE, index=False)
    test.to_csv(cfg.DATA_PROCESSED / cfg.TEST_FILE, index=False)
    (cfg.DATA_PROCESSED / "feature_plan.json").write_text(
        json.dumps(complete_plan, indent=2),
        encoding="utf-8",
    )

    print(f"train {train.shape} test {test.shape} twins {overlap_count}")
    reports: dict[str, object] = {
        "plan": complete_plan,
        "class_share": class_share,
        "columns": column_summary,
    }
    return IntegrationResult(train=train, test=test, reports=reports)
