"""Select, evaluate, explain, and export the network-flow classifier.

Candidates cover a linear model, bagging ensembles (random forest, extra
trees), and boosting (histogram gradient boosting), each with and without
balanced class weights, plus two meta-ensembles (soft voting and stacking)
exported in their balanced form only. They are compared with stratified
cross-validation on TRAIN using the selected features, ranked by average
precision, and the winner is evaluated once on TEST with a decision threshold
chosen on out-of-fold TRAIN predictions.
"""

from __future__ import annotations

import json
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from functools import partial
from typing import Any, TypeAlias, cast

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import (
    ExtraTreesClassifier,
    HistGradientBoostingClassifier,
    RandomForestClassifier,
    StackingClassifier,
    VotingClassifier,
)
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import StratifiedKFold, cross_val_predict, cross_validate
from sklearn.pipeline import Pipeline

from guardian import config as cfg
from guardian.artifacts import require_artifact
from guardian.enrichment import add_flow_features, model_frame
from guardian.selection import load_selected_features

__all__ = [
    "CANDIDATES",
    "Candidate",
    "Classifier",
    "TrainingResult",
    "build_model_pipeline",
    "candidate_models",
    "choose_threshold",
    "compare_models",
    "run_training",
]

# Cross-validation scores reported for every candidate.
CV_SCORES = ("average_precision", "precision", "recall", "f1", "roc_auc")
# Ties on the selection metric are broken by precision, then F1.
RANK_BY = (cfg.SELECTION_METRIC, "precision", "f1")


# Every estimator type produced by the candidate registry.
Classifier: TypeAlias = (
    LogisticRegression
    | RandomForestClassifier
    | ExtraTreesClassifier
    | HistGradientBoostingClassifier
    | VotingClassifier
    | StackingClassifier
)


@dataclass(frozen=True)
class Candidate:
    """Describe one candidate: comparison metadata plus an estimator factory."""

    family: str
    class_weight: str
    build: Callable[[], Classifier]


@dataclass
class TrainingResult:
    """Return the selected model, its comparison table, and test metrics."""

    selected_model: str
    comparison: pd.DataFrame
    metrics: dict[str, Any]
    model: Pipeline


def _logistic(weight: str | None) -> LogisticRegression:
    return LogisticRegression(max_iter=2000, class_weight=weight)


def _forest(weight: str | None) -> RandomForestClassifier:
    return RandomForestClassifier(
        n_estimators=300, class_weight=weight, random_state=cfg.RANDOM_STATE, n_jobs=-1
    )


def _extra(weight: str | None) -> ExtraTreesClassifier:
    return ExtraTreesClassifier(
        n_estimators=300, class_weight=weight, random_state=cfg.RANDOM_STATE, n_jobs=-1
    )


def _boosting(weight: str | None) -> HistGradientBoostingClassifier:
    return HistGradientBoostingClassifier(
        class_weight=weight, random_state=cfg.RANDOM_STATE
    )


def _members() -> list[tuple[str, Any]]:
    return [
        ("lr", _logistic("balanced")),
        ("rf", _forest("balanced")),
        ("gb", _boosting("balanced")),
    ]


def _voting() -> VotingClassifier:
    return VotingClassifier(_members(), voting="soft")


def _stacking() -> StackingClassifier:
    return StackingClassifier(
        _members(),
        final_estimator=LogisticRegression(max_iter=2000),
        cv=cfg.CV_FOLDS,
    )


CANDIDATES: dict[str, Candidate] = {
    "logistic_regression": Candidate("linear", "none", partial(_logistic, None)),
    "logistic_regression_weighted": Candidate(
        "linear", "balanced", partial(_logistic, "balanced")
    ),
    "random_forest": Candidate("bagging ensemble", "none", partial(_forest, None)),
    "random_forest_weighted": Candidate(
        "bagging ensemble", "balanced", partial(_forest, "balanced")
    ),
    "extra_trees": Candidate("bagging ensemble", "none", partial(_extra, None)),
    "extra_trees_weighted": Candidate(
        "bagging ensemble", "balanced", partial(_extra, "balanced")
    ),
    "gradient_boosting": Candidate(
        "boosting ensemble", "none", partial(_boosting, None)
    ),
    "gradient_boosting_weighted": Candidate(
        "boosting ensemble", "balanced", partial(_boosting, "balanced")
    ),
    "soft_voting": Candidate("voting ensemble (LR + RF + GB)", "balanced", _voting),
    "stacking": Candidate(
        "stacking ensemble (LR + RF + GB -> LR)", "balanced", _stacking
    ),
}


def candidate_models() -> dict[str, Classifier]:
    """Build fresh, unfitted classifiers from the candidate registry."""
    return {name: candidate.build() for name, candidate in CANDIDATES.items()}


def _folds() -> StratifiedKFold:
    return StratifiedKFold(
        n_splits=cfg.CV_FOLDS,
        shuffle=True,
        random_state=cfg.RANDOM_STATE,
    )


def compare_models(
    features: np.ndarray,
    target: pd.Series,
    candidates: Mapping[str, Classifier],
) -> pd.DataFrame:
    """Score each candidate with stratified k-fold CV and rank best first."""
    rows: list[dict[str, object]] = []
    for name, model in candidates.items():
        started = time.perf_counter()
        scores = cast(
            "dict[str, Any]",
            cross_validate(
                model, features, target, cv=_folds(), scoring=list(CV_SCORES)
            ),
        )
        info = CANDIDATES[name]
        row: dict[str, object] = {
            "model": name,
            "family": info.family,
            "class_weight": info.class_weight,
        }
        for score in CV_SCORES:
            row[score] = float(np.mean(scores[f"test_{score}"]))
        row["precision_std"] = float(np.std(scores["test_precision"]))
        row["cv_seconds"] = round(time.perf_counter() - started, 1)
        rows.append(row)

    comparison = pd.DataFrame(rows)
    return comparison.sort_values(list(RANK_BY), ascending=False).reset_index(drop=True)


def choose_threshold(target: pd.Series, risk: np.ndarray, beta: float) -> float:
    """Return the risk threshold that maximizes F-beta (beta < 1 favours precision)."""
    precision, recall, thresholds = precision_recall_curve(target, risk)
    precision, recall = precision[:-1], recall[:-1]
    denominator = beta**2 * precision + recall
    f_beta = np.divide(
        (1 + beta**2) * precision * recall,
        denominator,
        out=np.zeros_like(denominator),
        where=denominator > 0,
    )
    return float(thresholds[int(np.argmax(f_beta))])


def build_model_pipeline(
    preprocessor: Any,
    keep_columns: Sequence[int],
    classifier: Any,
) -> Pipeline:
    """Chain preprocessing, the selected-column filter, and the classifier."""
    selector = ColumnTransformer(
        [("selected", "passthrough", list(keep_columns))],
        remainder="drop",
    )
    return Pipeline(
        [("preprocess", preprocessor), ("select", selector), ("classifier", classifier)]
    )


def _load_split() -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """Read the preprocessed matrices and labels written by enrichment."""

    def read_split(name: str) -> pd.DataFrame:
        return pd.read_csv(
            require_artifact(cfg.DATA_PROCESSED / name, "enrichment"),
            index_col=cfg.ROW_ID,
        )

    x_train = read_split(cfg.X_TRAIN_FILE)
    x_test = read_split(cfg.X_TEST_FILE)
    y_train = read_split(cfg.Y_TRAIN_FILE)[cfg.LABEL]
    y_test = read_split(cfg.Y_TEST_FILE)[cfg.LABEL]
    if not (x_train.index.equals(y_train.index) and x_test.index.equals(y_test.index)):
        raise ValueError("Feature matrices and labels are not aligned by row_id")
    return x_train, x_test, y_train.astype(int), y_test.astype(int)


def _load_selected(columns: pd.Index) -> list[str]:
    """Keep the features chosen by the selection stage, in matrix column order."""
    chosen = set(load_selected_features(columns))
    return [str(column) for column in columns if column in chosen]


def _plot_comparison(comparison: pd.DataFrame) -> None:
    """Grouped bars of CV precision, recall, and average precision per candidate."""
    import matplotlib.pyplot as plt

    ordered = comparison.iloc[::-1]
    labels = ordered["model"].str.replace("_", " ")
    positions = np.arange(len(ordered))
    height = 0.27
    figure, axis = plt.subplots(figsize=(10, 6))
    series = (
        ("precision", "Precision", "#2b6cb0"),
        ("recall", "Recall", "#38a169"),
        ("average_precision", "Average precision", "#805ad5"),
    )
    for offset, (column, label, color) in zip((-height, 0, height), series):
        axis.barh(positions + offset, ordered[column], height, label=label, color=color)
    axis.set_yticks(positions, labels)
    low = float(comparison[["precision", "recall", "average_precision"]].min().min())
    axis.set_xlim(max(0.0, low - 0.02), 1.0005)
    axis.set_xlabel(f"Mean score, {cfg.CV_FOLDS}-fold stratified CV on TRAIN")
    axis.set_title("Model comparison: precision, recall, and average precision")
    axis.legend(loc="upper center", bbox_to_anchor=(0.5, -0.1), ncol=3, frameon=False)
    figure.tight_layout()


def _plot_evaluation(
    model_name: str,
    matrix: np.ndarray,
    y_test: pd.Series,
    risk: np.ndarray,
    threshold: float,
) -> None:
    """Confusion matrix, precision-recall curve, and ROC curve on TEST."""
    import matplotlib.pyplot as plt

    figure, axes = plt.subplots(1, 3, figsize=(16, 4.8))
    ConfusionMatrixDisplay(matrix, display_labels=["benign", "malicious"]).plot(
        ax=axes[0], cmap="Blues", colorbar=False
    )
    axes[0].set_title(f"Confusion matrix (TEST, threshold {threshold:.2f})")
    axes[0].grid(False)

    precision, recall, _ = precision_recall_curve(y_test, risk)
    chosen = risk >= threshold
    axes[1].plot(recall, precision, color="#2b6cb0", linewidth=2)
    axes[1].scatter(
        [recall_score(y_test, chosen)],
        [precision_score(y_test, chosen)],
        color="#e53e3e",
        zorder=3,
        label="chosen threshold",
    )
    axes[1].axhline(
        y_test.mean(), color="#a0aec0", linestyle="--", label="random classifier"
    )
    axes[1].set_xlabel("Recall")
    axes[1].set_ylabel("Precision")
    axes[1].set_title(
        f"Precision-recall (TEST), AP = {average_precision_score(y_test, risk):.4f}"
    )
    axes[1].legend(loc="lower left")

    false_positive_rate, true_positive_rate, _ = roc_curve(y_test, risk)
    axes[2].plot(false_positive_rate, true_positive_rate, color="#2b6cb0", linewidth=2)
    axes[2].plot([0, 1], [0, 1], color="#a0aec0", linestyle="--")
    axes[2].set_xlabel("False positive rate")
    axes[2].set_ylabel("True positive rate")
    axes[2].set_title(f"ROC (TEST), AUC = {roc_auc_score(y_test, risk):.4f}")
    figure.suptitle(model_name.replace("_", " "))
    figure.tight_layout()


def _plot_threshold(y_test: pd.Series, risk: np.ndarray, threshold: float) -> None:
    """Precision and recall on TEST as the decision threshold moves."""
    import matplotlib.pyplot as plt

    precision, recall, thresholds = precision_recall_curve(y_test, risk)
    figure, axis = plt.subplots(figsize=(8, 4.5))
    axis.plot(
        thresholds, precision[:-1], label="Precision", color="#2b6cb0", linewidth=2
    )
    axis.plot(thresholds, recall[:-1], label="Recall", color="#38a169", linewidth=2)
    axis.axvline(
        threshold,
        color="#e53e3e",
        linestyle="--",
        label=f"chosen threshold {threshold:.2f}",
    )
    axis.set_xlabel("Decision threshold on predicted risk")
    axis.set_ylabel("Score (TEST)")
    axis.set_title(
        f"Precision and recall vs. threshold (chosen on TRAIN, F{cfg.THRESHOLD_BETA})"
    )
    axis.legend(loc="lower left")
    figure.tight_layout()


def _plot_importance(importance: pd.Series) -> None:
    """Draw the strongest permutation importances as a horizontal bar chart."""
    import matplotlib.pyplot as plt

    figure, axis = plt.subplots(figsize=(8, 5))
    importance.head(12)[::-1].plot.barh(ax=axis, color="#2b6cb0")
    axis.set_title(
        "Top features - permutation importance (drop in TEST average precision)"
    )
    figure.tight_layout()


def _thin(*curves: np.ndarray, points: int = 80) -> list[list[float]]:
    """Keep evenly spaced points so curves stay small in the metrics file."""
    keep = np.unique(
        np.linspace(0, len(curves[0]) - 1, min(len(curves[0]), points)).astype(int)
    )
    return [curve[keep].round(5).tolist() for curve in curves]


def _test_scores(
    y_test: pd.Series, predicted: np.ndarray, risk: np.ndarray
) -> dict[str, float]:
    return {
        "accuracy": float(accuracy_score(y_test, predicted)),
        "precision": float(precision_score(y_test, predicted)),
        "recall": float(recall_score(y_test, predicted)),
        "f1": float(f1_score(y_test, predicted)),
        "average_precision": float(average_precision_score(y_test, risk)),
        "roc_auc": float(roc_auc_score(y_test, risk)),
    }


def run_training() -> TrainingResult:
    """Choose a model by TRAIN cross-validation, evaluate it once on TEST, and export it.

    The exported pipeline chains the TRAIN-fitted preprocessor, the selected
    feature columns, and the classifier, so it scores raw flows after
    ``add_flow_features``.
    """
    cfg.MODELS.mkdir(parents=True, exist_ok=True)
    cfg.REPORTS.mkdir(parents=True, exist_ok=True)

    x_train, x_test, y_train, y_test = _load_split()
    selected = _load_selected(x_train.columns)
    keep_columns = [x_train.columns.get_loc(column) for column in selected]
    # Plain arrays match what the pipeline hands the classifier at inference.
    train_values = x_train[selected].to_numpy()
    test_values = x_test[selected].to_numpy()

    models = candidate_models()
    comparison = compare_models(train_values, y_train, models)
    comparison.to_csv(cfg.REPORTS / "model_comparison.csv", index=False)
    _plot_comparison(comparison)
    best_name = str(comparison.loc[0, "model"])
    print(f"Selected by TRAIN cross-validation ({cfg.SELECTION_METRIC}): {best_name}")

    # The threshold comes from out-of-fold TRAIN predictions, never from TEST.
    out_of_fold = cross_val_predict(
        models[best_name],
        train_values,
        y_train,
        cv=_folds(),
        method="predict_proba",
    )[:, 1]
    threshold = choose_threshold(y_train, out_of_fold, cfg.THRESHOLD_BETA)

    # TEST is used once, after the model and threshold are fixed.
    classifier = models[best_name].fit(train_values, y_train)
    risk: np.ndarray = classifier.predict_proba(test_values)[:, 1]
    predicted = (risk >= threshold).astype(int)
    matrix = confusion_matrix(y_test, predicted)
    _plot_evaluation(best_name, matrix, y_test, risk, threshold)
    _plot_threshold(y_test, risk, threshold)

    importances: Any = permutation_importance(
        classifier,
        test_values,
        y_test,
        scoring="average_precision",
        n_repeats=5,
        random_state=cfg.RANDOM_STATE,
        n_jobs=-1,
    )
    importance = pd.Series(importances["importances_mean"], index=selected).sort_values(
        ascending=False
    )
    _plot_importance(importance)

    # Chain preprocessing, column selection, and classifier; check raw flows reproduce scores.
    preprocessor = joblib.load(
        require_artifact(cfg.MODELS / cfg.PREPROCESSOR_FILE, "enrichment")
    )
    guardian = build_model_pipeline(preprocessor, keep_columns, classifier)
    # The column filter only needs to learn the matrix width; the other steps are already fitted.
    guardian.named_steps["select"].fit(x_train.to_numpy())
    raw_test = pd.read_csv(
        require_artifact(cfg.DATA_PROCESSED / cfg.TEST_FILE, "integration"),
        parse_dates=[cfg.TIME],
    )
    end_to_end = guardian.predict_proba(model_frame(add_flow_features(raw_test)))[:, 1]
    if not np.allclose(end_to_end, risk):
        raise ValueError("Raw-flow pipeline does not reproduce the matrix predictions")
    joblib.dump(guardian, cfg.MODELS / cfg.MODEL_FILE)

    false_positive_rate, true_positive_rate, _ = roc_curve(y_test, risk)
    pr_precision, pr_recall, _ = precision_recall_curve(y_test, risk)
    roc_fpr, roc_tpr = _thin(false_positive_rate, true_positive_rate)
    curve_precision, curve_recall = _thin(pr_precision, pr_recall)
    default_predicted = (risk >= 0.5).astype(int)
    info = CANDIDATES[best_name]
    metrics: dict[str, Any] = {
        "selected_model": best_name,
        "family": info.family,
        "class_weight": info.class_weight,
        "threshold": threshold,
        "threshold_selection": (
            f"maximizes F{cfg.THRESHOLD_BETA} on out-of-fold TRAIN predictions "
            "(precision weighted above recall)"
        ),
        "selection": (
            f"highest mean {cfg.SELECTION_METRIC.replace('_', ' ')} (then precision, F1) "
            f"in {cfg.CV_FOLDS}-fold stratified CV on TRAIN"
        ),
        "selected_features": selected,
        "train_rows": len(y_train),
        "test_rows": len(y_test),
        "test": _test_scores(y_test, predicted, risk),
        "test_at_threshold_0.5": _test_scores(y_test, default_predicted, risk),
        "confusion_matrix": {
            "tn": int(matrix[0, 0]),
            "fp": int(matrix[0, 1]),
            "fn": int(matrix[1, 0]),
            "tp": int(matrix[1, 1]),
        },
        "roc_curve": {"fpr": roc_fpr, "tpr": roc_tpr},
        "pr_curve": {"precision": curve_precision, "recall": curve_recall},
        "cv_comparison": comparison.round(5).to_dict(orient="records"),
        "top_features": [
            {"feature": str(feature), "importance": round(float(value), 5)}
            for feature, value in importance.head(12).items()
        ],
    }
    (cfg.REPORTS / cfg.MODEL_METRICS_FILE).write_text(
        json.dumps(metrics, indent=2),
        encoding="utf-8",
    )
    print(f"Threshold {threshold:.4f}; TEST scores:")
    print(json.dumps(metrics["test"], indent=2))

    return TrainingResult(
        selected_model=best_name,
        comparison=comparison,
        metrics=metrics,
        model=guardian,
    )
