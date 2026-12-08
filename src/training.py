"""Select, evaluate, explain, and export the network-flow classifier."""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any, cast

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    RocCurveDisplay,
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.pipeline import Pipeline

from src import config as cfg
from src.enrichment import add_flow_features, model_frame

# Cross-validation scores used to compare candidates; F1 decides, ROC-AUC breaks ties.
CV_SCORES = ("roc_auc", "f1", "precision", "recall")


@dataclass
class TrainingResult:
    """Return the selected model, its comparison table, and test metrics."""

    selected_model: str
    comparison: pd.DataFrame
    metrics: dict[str, Any]
    model: Pipeline


def candidate_models() -> dict[str, Any]:
    """Build fresh, unfitted classifiers to compare on training data."""
    return {
        "logistic_regression": LogisticRegression(
            max_iter=2000,
            class_weight="balanced",
        ),
        "random_forest": RandomForestClassifier(
            n_estimators=300,
            class_weight="balanced",
            random_state=cfg.RANDOM_STATE,
            n_jobs=-1,
        ),
        "gradient_boosting": HistGradientBoostingClassifier(
            random_state=cfg.RANDOM_STATE,
        ),
    }


def compare_models(
    features: np.ndarray,
    target: pd.Series,
    candidates: dict[str, Any],
) -> pd.DataFrame:
    """Score each candidate with stratified k-fold CV and rank best first."""
    folds = StratifiedKFold(
        n_splits=cfg.CV_FOLDS,
        shuffle=True,
        random_state=cfg.RANDOM_STATE,
    )
    rows: list[dict[str, object]] = []
    for name, model in candidates.items():
        scores = cast(
            "dict[str, Any]",
            cross_validate(model, features, target, cv=folds, scoring=list(CV_SCORES)),
        )
        row: dict[str, object] = {"model": name}
        for score in CV_SCORES:
            row[score] = float(np.mean(scores[f"test_{score}"]))
        row["f1_std"] = float(np.std(scores["test_f1"]))
        rows.append(row)

    comparison = pd.DataFrame(rows)
    return comparison.sort_values(["f1", "roc_auc"], ascending=False).reset_index(
        drop=True
    )


def _load_split() -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """Read the preprocessed matrices and labels written by enrichment."""
    x_train = pd.read_csv(cfg.DATA_PROCESSED / "X_train.csv", index_col=cfg.ROW_ID)
    x_test = pd.read_csv(cfg.DATA_PROCESSED / "X_test.csv", index_col=cfg.ROW_ID)
    y_train = pd.read_csv(cfg.DATA_PROCESSED / "y_train.csv", index_col=cfg.ROW_ID)[
        cfg.LABEL
    ]
    y_test = pd.read_csv(cfg.DATA_PROCESSED / "y_test.csv", index_col=cfg.ROW_ID)[
        cfg.LABEL
    ]
    if not (x_train.index.equals(y_train.index) and x_test.index.equals(y_test.index)):
        raise ValueError("Feature matrices and labels are not aligned by row_id")
    return x_train, x_test, y_train.astype(int), y_test.astype(int)


def _plot_evaluation(
    model_name: str,
    matrix: np.ndarray,
    y_test: pd.Series,
    risk: np.ndarray,
) -> None:
    """Draw the TEST confusion matrix and ROC curve side by side."""
    figure, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    ConfusionMatrixDisplay(matrix, display_labels=["benign", "malicious"]).plot(
        ax=axes[0],
        cmap="Blues",
        colorbar=False,
    )
    axes[0].set_title(f"Confusion matrix - {model_name} (TEST)")
    axes[0].grid(False)
    RocCurveDisplay.from_predictions(y_test, risk, ax=axes[1], name=model_name)
    axes[1].set_title("ROC curve (TEST)")
    figure.tight_layout()


def _plot_importance(importance: pd.Series) -> None:
    """Draw the strongest permutation importances as a horizontal bar chart."""
    figure, axis = plt.subplots(figsize=(8, 5))
    importance.head(12)[::-1].plot.barh(ax=axis, color="#2b6cb0")
    axis.set_title("Top features - permutation importance (drop in TEST F1)")
    figure.tight_layout()


def run_training() -> TrainingResult:
    """Choose a model by TRAIN cross-validation, evaluate it once on TEST, and export it.

    The exported pipeline chains the TRAIN-fitted preprocessor with the
    classifier, so it scores raw flows after ``add_flow_features``.
    """
    cfg.MODELS.mkdir(parents=True, exist_ok=True)
    cfg.REPORTS.mkdir(parents=True, exist_ok=True)

    x_train, x_test, y_train, y_test = _load_split()
    # Plain arrays match what the preprocessor hands the classifier at inference.
    train_values = x_train.to_numpy()
    test_values = x_test.to_numpy()

    candidates = candidate_models()
    comparison = compare_models(train_values, y_train, candidates)
    comparison.to_csv(cfg.REPORTS / "model_comparison.csv", index=False)
    best_name = str(comparison.loc[0, "model"])
    print(f"Selected by TRAIN cross-validation: {best_name}")

    # TEST is used once, after the model choice is fixed.
    classifier = candidates[best_name].fit(train_values, y_train)
    risk: np.ndarray = classifier.predict_proba(test_values)[:, 1]
    predicted = (risk >= cfg.DECISION_THRESHOLD).astype(int)
    matrix = confusion_matrix(y_test, predicted)
    _plot_evaluation(best_name, matrix, y_test, risk)

    importances: Any = permutation_importance(
        classifier,
        test_values,
        y_test,
        scoring="f1",
        n_repeats=5,
        random_state=cfg.RANDOM_STATE,
        n_jobs=-1,
    )
    importance = pd.Series(
        importances["importances_mean"],
        index=x_test.columns,
    ).sort_values(ascending=False)
    _plot_importance(importance)

    # Chain preprocessing and classifier, then confirm raw flows reproduce the scores.
    preprocessor = joblib.load(cfg.MODELS / "preprocessor.joblib")
    guardian = Pipeline([("preprocess", preprocessor), ("classifier", classifier)])
    raw_test = pd.read_csv(cfg.DATA_PROCESSED / "test.csv", parse_dates=[cfg.TIME])
    end_to_end = guardian.predict_proba(model_frame(add_flow_features(raw_test)))[:, 1]
    if not np.allclose(end_to_end, risk):
        raise ValueError("Raw-flow pipeline does not reproduce the matrix predictions")
    joblib.dump(guardian, cfg.MODELS / cfg.MODEL_FILE)

    # Thin the ROC curve so the demo payload stays small.
    false_positive_rate, true_positive_rate, _ = roc_curve(y_test, risk)
    keep = np.unique(
        np.linspace(
            0, len(false_positive_rate) - 1, min(len(false_positive_rate), 60)
        ).astype(int)
    )
    metrics: dict[str, Any] = {
        "selected_model": best_name,
        "threshold": cfg.DECISION_THRESHOLD,
        "selection": (
            f"highest mean F1 (then ROC-AUC) in {cfg.CV_FOLDS}-fold stratified CV on TRAIN"
        ),
        "train_rows": len(y_train),
        "test_rows": len(y_test),
        "test": {
            "accuracy": float(accuracy_score(y_test, predicted)),
            "precision": float(precision_score(y_test, predicted)),
            "recall": float(recall_score(y_test, predicted)),
            "f1": float(f1_score(y_test, predicted)),
            "roc_auc": float(roc_auc_score(y_test, risk)),
        },
        "confusion_matrix": {
            "tn": int(matrix[0, 0]),
            "fp": int(matrix[0, 1]),
            "fn": int(matrix[1, 0]),
            "tp": int(matrix[1, 1]),
        },
        "roc_curve": {
            "fpr": false_positive_rate[keep].round(5).tolist(),
            "tpr": true_positive_rate[keep].round(5).tolist(),
        },
        "cv_comparison": comparison.round(5).to_dict(orient="records"),
        "top_features": [
            {"feature": str(feature), "importance": round(float(value), 5)}
            for feature, value in importance.head(12).items()
        ],
    }
    (cfg.REPORTS / "model_metrics.json").write_text(
        json.dumps(metrics, indent=2),
        encoding="utf-8",
    )
    print(json.dumps(metrics["test"], indent=2))

    return TrainingResult(
        selected_model=best_name,
        comparison=comparison,
        metrics=metrics,
        model=guardian,
    )
