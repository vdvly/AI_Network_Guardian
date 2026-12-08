"""Stress-test the trained model against shortcuts and a chronological split.

Two properties of the capture could let a model score well for the wrong
reason: every benign flow uses a well-known destination port (below 1024), and
every malicious flow happens between 20:00 and 02:00. This stage measures how
much the model relies on each shortcut:

1. one-line port and time-of-day rule baselines;
2. the trained model on well-known-port flows only (the hard cases);
3. the same model type retrained without port and/or time features; and
4. the same model type retrained on a chronological train/test split.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.axes import Axes
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline

from src import config as cfg
from src.enrichment import (
    CATEGORICAL_FEATURES,
    NUMERIC_FEATURES,
    add_flow_features,
    build_preprocessor,
    choose_log_features,
    model_frame,
)
from src.integration import split_data
from src.training import candidate_models

# Ports below this value are "well-known"; every benign flow in the capture uses one.
WELL_KNOWN_PORT_LIMIT = 1024
PORT_FEATURES = ("src_port_range", "dst_port_range")
TIME_FEATURES = ("hour", "day_of_week", "is_weekend")
# Every malicious flow in the capture falls in this clock window (20:00-01:59).
ATTACK_HOURS = (20, 21, 22, 23, 0, 1)


@dataclass
class RobustnessResult:
    """Return the scenario table and the supporting split details."""

    table: pd.DataFrame
    details: dict[str, Any]


def port_rule_predictions(frame: pd.DataFrame) -> np.ndarray:
    """Flag a flow as malicious when its destination port is 1024 or higher."""
    ports = pd.to_numeric(frame[cfg.DST_PORT], errors="coerce")
    return (ports >= WELL_KNOWN_PORT_LIMIT).to_numpy(dtype=int)


def time_rule_predictions(frame: pd.DataFrame) -> np.ndarray:
    """Flag a flow as malicious when it happens between 20:00 and 01:59."""
    return frame[cfg.TIME].dt.hour.isin(ATTACK_HOURS).to_numpy(dtype=int)


def well_known_port_mask(frame: pd.DataFrame) -> pd.Series:
    """Select flows whose destination port is well-known (the hard cases)."""
    ports = pd.to_numeric(frame[cfg.DST_PORT], errors="coerce")
    return ports < WELL_KNOWN_PORT_LIMIT


def score_predictions(
    target: pd.Series,
    predicted: np.ndarray,
    risk: np.ndarray | None = None,
) -> dict[str, float | int]:
    """Summarize predictions, leaving undefined metrics empty (NaN).

    Recall, F1, and ROC-AUC need malicious flows; precision needs at least one
    flagged flow; the false-alarm rate needs benign flows.
    """
    labels = target.to_numpy(dtype=int)
    has_malicious = bool(labels.sum() > 0)
    has_benign = bool((labels == 0).sum() > 0)
    flagged = bool(predicted.sum() > 0)
    return {
        "flows": len(labels),
        "malicious": int(labels.sum()),
        "accuracy": float(accuracy_score(labels, predicted)),
        "precision": (float(precision_score(labels, predicted)) if flagged else np.nan),
        "recall": float(recall_score(labels, predicted)) if has_malicious else np.nan,
        "f1": float(f1_score(labels, predicted)) if has_malicious else np.nan,
        "false_alarm_rate": (
            float(predicted[labels == 0].mean()) if has_benign else np.nan
        ),
        "roc_auc": (
            float(roc_auc_score(labels, risk))
            if risk is not None and has_malicious and has_benign
            else np.nan
        ),
    }


def fit_and_score(
    train: pd.DataFrame,
    test: pd.DataFrame,
    model_name: str,
    exclude: Sequence[str] = (),
) -> np.ndarray:
    """Rebuild the full TRAIN-only pipeline without ``exclude`` and return TEST risks."""
    numeric_features = [c for c in NUMERIC_FEATURES if c not in exclude]
    categorical = [c for c in CATEGORICAL_FEATURES if c not in exclude]
    train_matrix = model_frame(add_flow_features(train), numeric_features, categorical)
    test_matrix = model_frame(add_flow_features(test), numeric_features, categorical)

    log_features = choose_log_features(train_matrix, numeric_features)
    pipeline = Pipeline(
        [
            (
                "preprocess",
                build_preprocessor(numeric_features, categorical, log_features),
            ),
            ("classifier", candidate_models()[model_name]),
        ]
    )
    pipeline.fit(train_matrix, train[cfg.LABEL].astype(int))
    risk: np.ndarray = pipeline.predict_proba(test_matrix)[:, 1]
    return risk


def _read_split(name: str) -> pd.DataFrame:
    """Read a split table written by integration with parsed timestamps."""
    return pd.read_csv(cfg.DATA_PROCESSED / name, parse_dates=[cfg.TIME])


def _add_rows(
    rows: list[dict[str, Any]],
    scenario: str,
    test: pd.DataFrame,
    predicted: np.ndarray,
    risk: np.ndarray | None,
) -> None:
    """Score a scenario on all TEST flows and on the well-known-port subset."""
    target = test[cfg.LABEL].astype(int)
    hard = well_known_port_mask(test).to_numpy()
    subsets = (
        ("all test flows", np.ones(len(test), dtype=bool)),
        ("well-known destination ports", hard),
    )
    for subset, mask in subsets:
        scores = score_predictions(
            target[mask],
            predicted[mask],
            None if risk is None else risk[mask],
        )
        rows.append({"scenario": scenario, "subset": subset, **scores})


def _plot(table: pd.DataFrame) -> None:
    """Compare F1 on all flows with F1 on the hard (well-known-port) cases."""
    scored = table.dropna(subset=["f1"])
    pivot: pd.DataFrame = scored.pivot(index="scenario", columns="subset", values="f1")
    pivot = pivot.loc[scored["scenario"].unique()]
    axis: Axes = pivot.plot.barh(figsize=(9, 5), color=["#2b6cb0", "#e53e3e"])
    axis.invert_yaxis()
    axis.set_xlim(0, 1.05)
    axis.set_xlabel("F1 score (malicious = positive class)")
    axis.set_ylabel("")
    axis.set_title("Robustness: F1 on all flows vs. well-known-port flows (TEST)")
    axis.legend(loc="upper center", bbox_to_anchor=(0.5, -0.15), ncol=2, frameon=False)
    plt.tight_layout()


def run_robustness() -> RobustnessResult:
    """Run every robustness scenario and save the comparison table and details."""
    cfg.REPORTS.mkdir(parents=True, exist_ok=True)
    metrics = json.loads(
        (cfg.REPORTS / "model_metrics.json").read_text(encoding="utf-8")
    )
    model_name = str(metrics["selected_model"])
    threshold = float(metrics["threshold"])

    train = _read_split("train.csv")
    test = _read_split("test.csv")
    rows: list[dict[str, Any]] = []

    # 1. The exported model on the stratified split, as reported by training.
    guardian = joblib.load(cfg.MODELS / cfg.MODEL_FILE)
    risk = guardian.predict_proba(model_frame(add_flow_features(test)))[:, 1]
    _add_rows(
        rows,
        "trained model (stratified split)",
        test,
        (risk >= threshold).astype(int),
        risk,
    )

    # 2. One-line rules that use nothing but the destination port or the clock.
    _add_rows(
        rows,
        "port rule only (dst port >= 1024)",
        test,
        port_rule_predictions(test),
        None,
    )
    _add_rows(
        rows, "time rule only (20:00-01:59)", test, time_rule_predictions(test), None
    )

    # 3. Same model type, retrained with shortcut features removed.
    ablations = (
        ("model without port features", PORT_FEATURES),
        ("model without time features", TIME_FEATURES),
        ("model without port or time features", PORT_FEATURES + TIME_FEATURES),
    )
    for scenario, excluded in ablations:
        ablation_risk = fit_and_score(train, test, model_name, excluded)
        _add_rows(
            rows,
            scenario,
            test,
            (ablation_risk >= threshold).astype(int),
            ablation_risk,
        )

    # 4. Same model type, trained on earlier traffic and tested on later traffic.
    # The later period contains no attacks, so only false alarms can be measured.
    flows = pd.read_csv(
        cfg.DATA_PROCESSED / "flows_transformed.csv", parse_dates=[cfg.TIME]
    )
    time_train, time_test = split_data(flows, strategy="time")
    time_risk = fit_and_score(time_train, time_test, model_name)
    _add_rows(
        rows,
        "trained model (chronological split)",
        time_test,
        (time_risk >= threshold).astype(int),
        time_risk,
    )

    table = pd.DataFrame(rows)
    table.to_csv(cfg.REPORTS / "robustness.csv", index=False)
    _plot(table)

    details: dict[str, Any] = {
        "model": model_name,
        "threshold": threshold,
        "benign_flows_on_well_known_ports": float(
            well_known_port_mask(train.loc[train[cfg.LABEL] == 0]).mean()
        ),
        "malicious_flows_on_well_known_ports": float(
            well_known_port_mask(train.loc[train[cfg.LABEL] == 1]).mean()
        ),
        "malicious_flows_in_attack_hours": float(
            time_rule_predictions(train.loc[train[cfg.LABEL] == 1]).mean()
        ),
        "chronological_split": {
            "train_period": [
                str(time_train[cfg.TIME].min()),
                str(time_train[cfg.TIME].max()),
            ],
            "test_period": [
                str(time_test[cfg.TIME].min()),
                str(time_test[cfg.TIME].max()),
            ],
            "train_malicious_share": float(time_train[cfg.LABEL].mean()),
            "test_malicious_share": float(time_test[cfg.LABEL].mean()),
        },
        "scenarios": table.round(5).replace({np.nan: None}).to_dict(orient="records"),
    }
    (cfg.REPORTS / "robustness.json").write_text(
        json.dumps(details, indent=2),
        encoding="utf-8",
    )
    print(table.round(4).to_string(index=False))
    return RobustnessResult(table=table, details=details)
