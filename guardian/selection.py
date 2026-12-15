"""Select model features on TRAIN only: filter, rank, then recursive elimination.

1. Drop constant columns (zero variance).
2. Drop near-duplicates (|correlation| >= 0.98), keeping the more informative one.
3. Rank every feature three ways and compare them: absolute correlation with
   the label (linear, one feature at a time), mutual information, and
   random-forest importance (impurity and permutation). Correlation misses
   non-linear patterns and interactions; the forest sees both.
4. Run RFECV: a class-weighted random forest repeatedly drops the weakest
   feature and cross-validated average precision is measured at every size.
5. Keep the smallest feature set whose score is within one standard error of
   the best (the "one-standard-error rule"), preferring a simpler model when
   the extra features do not measurably help.
"""

from __future__ import annotations

import json
from collections.abc import Iterable
from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import RFE, RFECV, VarianceThreshold, mutual_info_classif
from sklearn.inspection import permutation_importance
from sklearn.model_selection import StratifiedKFold, train_test_split

from guardian import config as cfg
from guardian.artifacts import load_json_artifact, require_artifact

__all__ = [
    "SelectionResult",
    "constant_features",
    "duplicate_features",
    "forest_importance",
    "label_correlation",
    "load_selected_features",
    "one_standard_error_size",
    "run_selection",
]

# Correlation above which two features are treated as duplicates.
DUPLICATE_CORRELATION = 0.98
_SELECTED_FEATURES_FILE = "selected_features.json"


def load_selected_features(available: Iterable[str] | None = None) -> list[str]:
    """Read the encoded feature names kept by the selection stage.

    When ``available`` is given, every stored name must exist in it, so a stale
    selection file fails loudly instead of silently shrinking the feature set.
    """
    payload = load_json_artifact(
        cfg.DATA_PROCESSED / _SELECTED_FEATURES_FILE, "selection"
    )
    selected = payload.get("selected")
    if not isinstance(selected, list):
        raise TypeError(
            f"{_SELECTED_FEATURES_FILE} is malformed; rerun the selection stage"
        )
    names = [str(name) for name in selected]
    if available is not None:
        known = set(available)
        unknown = [name for name in names if name not in known]
        if unknown:
            raise RuntimeError(
                f"{len(unknown)} selected features are not in the current matrix "
                f"(e.g. {unknown[0]}); rerun the selection stage"
            )
    return names


@dataclass
class SelectionResult:
    """Return the selected feature names and the per-feature report."""

    selected: list[str]
    report: pd.DataFrame
    cv_scores: pd.DataFrame


def constant_features(features: pd.DataFrame) -> list[str]:
    """Return columns that hold a single value in TRAIN."""
    selector = VarianceThreshold(threshold=0.0).fit(features)
    return [
        str(c) for c, keep in zip(features.columns, selector.get_support()) if not keep
    ]


def duplicate_features(
    features: pd.DataFrame, information: pd.Series
) -> dict[str, str]:
    """Map each near-duplicate column to the more informative column it repeats."""
    correlation = features.corr().abs()
    dropped: dict[str, str] = {}
    # Visit features from most to least informative so the stronger one is kept.
    ordered = [
        c
        for c in information.sort_values(ascending=False).index
        if c in features.columns
    ]
    for position, keeper in enumerate(ordered):
        if keeper in dropped:
            continue
        for other in ordered[position + 1 :]:
            if (
                other not in dropped
                and correlation.loc[keeper, other] >= DUPLICATE_CORRELATION
            ):
                dropped[other] = keeper
    return dropped


def _one_standard_error_floor(cv_scores: pd.DataFrame, folds: int) -> float:
    """Best mean score minus one standard error of the best candidate."""
    best = cv_scores.loc[cv_scores["mean_average_precision"].idxmax()]
    return float(best["mean_average_precision"]) - float(
        best["std_average_precision"]
    ) / np.sqrt(folds)


def one_standard_error_size(cv_scores: pd.DataFrame, folds: int) -> int:
    """Smallest feature count whose mean score is within one standard error of the best."""
    floor = _one_standard_error_floor(cv_scores, folds)
    good_enough = cv_scores[cv_scores["mean_average_precision"] >= floor]
    return int(good_enough["features"].min())


def label_correlation(features: pd.DataFrame, target: pd.Series) -> pd.Series:
    """Absolute Pearson correlation of each feature with the 0/1 label."""
    return features.apply(lambda column: abs(float(np.corrcoef(column, target)[0, 1])))


def forest_importance(features: pd.DataFrame, target: pd.Series) -> pd.DataFrame:
    """Random-forest impurity importance and permutation importance per feature.

    Impurity importance comes from a forest fitted on all of TRAIN. Permutation
    importance is measured on a stratified 25% validation part of TRAIN that the
    forest did not see, as the drop in average precision when a column is shuffled.
    """
    forest = _ranking_forest().fit(features, target)
    fit_part, check_part, fit_target, check_target = train_test_split(
        features,
        target,
        test_size=0.25,
        stratify=target,
        random_state=cfg.RANDOM_STATE,
    )
    held_out = _ranking_forest().fit(fit_part, fit_target)
    permutation = permutation_importance(
        held_out,
        check_part,
        check_target,
        scoring="average_precision",
        n_repeats=10,
        random_state=cfg.RANDOM_STATE,
        n_jobs=1,
    )
    return pd.DataFrame(
        {
            "forest_importance": forest.feature_importances_,
            "permutation_importance": permutation.importances_mean,
        },
        index=features.columns,
    )


def _ranking_forest() -> RandomForestClassifier:
    """Class-weighted forest used to rank features during elimination."""
    return RandomForestClassifier(
        n_estimators=200,
        class_weight="balanced",
        random_state=cfg.RANDOM_STATE,
        n_jobs=-1,
    )


def _plot(report: pd.DataFrame, cv_scores: pd.DataFrame, chosen: int) -> None:
    """Show mutual information per feature and the RFECV score curve."""
    import matplotlib.pyplot as plt

    figure, (left, right) = plt.subplots(1, 2, figsize=(13, 5.5))
    ranked = report.sort_values("mutual_information")
    colors = ranked["selected"].map({True: "#2b6cb0", False: "#a0aec0"})
    left.barh(ranked["feature"], ranked["mutual_information"], color=colors)
    left.set_title("Mutual information with the label (blue = selected)")
    left.set_xlabel("Mutual information (TRAIN)")
    left.tick_params(axis="y", labelsize=8)

    right.errorbar(
        cv_scores["features"],
        cv_scores["mean_average_precision"],
        yerr=cv_scores["std_average_precision"],
        marker="o",
        markersize=3,
        color="#2b6cb0",
        capsize=2,
    )
    right.axhline(
        _one_standard_error_floor(cv_scores, cfg.CV_FOLDS),
        color="#a0aec0",
        linestyle=":",
        label="best score - 1 standard error",
    )
    right.axvline(
        chosen, color="#e53e3e", linestyle="--", label=f"selected: {chosen} features"
    )
    right.set_title("RFECV: cross-validated average precision")
    right.set_xlabel("Number of features kept")
    right.set_ylabel("Average precision (5-fold CV on TRAIN)")
    right.legend(loc="lower right")
    figure.tight_layout()


def _plot_correlation_vs_forest(report: pd.DataFrame) -> None:
    """Compare label correlation with random-forest importance, both scaled to 0-1."""
    import matplotlib.pyplot as plt

    ranked = report.dropna(subset=["forest_importance"]).sort_values(
        "forest_importance"
    )
    scaled = pd.DataFrame(
        {
            "|correlation| with label": ranked["label_correlation"]
            / ranked["label_correlation"].max(),
            "random-forest importance": ranked["forest_importance"]
            / ranked["forest_importance"].max(),
        }
    )
    positions = np.arange(len(ranked))
    height = 0.4
    figure, axis = plt.subplots(figsize=(11, 7))
    axis.barh(
        positions + height / 2,
        scaled.iloc[:, 0],
        height,
        color="#a0aec0",
        label=scaled.columns[0],
    )
    axis.barh(
        positions - height / 2,
        scaled.iloc[:, 1],
        height,
        color="#2b6cb0",
        label=scaled.columns[1],
    )
    labels = [
        f"{name}{'' if keep else '  (dropped)'}"
        for name, keep in zip(ranked["feature"], ranked["selected"])
    ]
    axis.set_yticks(positions, labels, fontsize=8)
    axis.set_xlabel("Score scaled to the largest value (TRAIN)")
    axis.set_title("Correlation with the label vs. random-forest importance")

    # Point out the feature correlation undervalues the most.
    gap = (scaled.iloc[:, 1] - scaled.iloc[:, 0]).to_numpy()
    worst = int(np.argmax(gap))
    name = ranked["feature"].iloc[worst]
    axis.annotate(
        f"{name}: correlation rank {int(ranked['correlation_rank'].iloc[worst])}, "
        f"forest rank {int(ranked['forest_rank'].iloc[worst])}",
        xy=(scaled.iloc[worst, 1], worst - height / 2),
        xytext=(0.35, max(worst - 4, 0.5)),
        fontsize=9,
        arrowprops={"arrowstyle": "->", "color": "#e53e3e"},
        color="#e53e3e",
    )
    axis.legend(loc="lower center", bbox_to_anchor=(0.5, -0.16), ncol=2, frameon=False)
    figure.tight_layout()


def _rounded(value: object) -> float | None:
    """Round a score for the report; constant and duplicate columns have none."""
    return None if value is None or pd.isna(value) else round(float(value), 5)


def run_selection() -> SelectionResult:
    """Select features from the TRAIN matrix and save the decision and report."""
    cfg.REPORTS.mkdir(parents=True, exist_ok=True)
    features = pd.read_csv(
        require_artifact(cfg.DATA_PROCESSED / cfg.X_TRAIN_FILE, "enrichment"),
        index_col=cfg.ROW_ID,
    )
    target = pd.read_csv(
        require_artifact(cfg.DATA_PROCESSED / cfg.Y_TRAIN_FILE, "enrichment"),
        index_col=cfg.ROW_ID,
    )[cfg.LABEL]
    target = target.astype(int)

    information = pd.Series(
        mutual_info_classif(features, target, random_state=cfg.RANDOM_STATE),
        index=features.columns,
    )
    constants = constant_features(features)
    duplicates = duplicate_features(features.drop(columns=constants), information)
    candidates = [
        c for c in features.columns if c not in constants and c not in duplicates
    ]
    correlation = label_correlation(features[candidates], target)
    importance = forest_importance(features[candidates], target)

    folds = StratifiedKFold(
        n_splits=cfg.CV_FOLDS, shuffle=True, random_state=cfg.RANDOM_STATE
    )
    elimination = RFECV(
        _ranking_forest(),
        step=1,
        cv=folds,
        scoring="average_precision",
        min_features_to_select=3,
        n_jobs=1,
    ).fit(features[candidates], target)
    results = elimination.cv_results_
    cv_scores = pd.DataFrame(
        {
            "features": np.asarray(results["n_features"], dtype=int),
            "mean_average_precision": results["mean_test_score"],
            "std_average_precision": results["std_test_score"],
        }
    )
    size = one_standard_error_size(cv_scores, cfg.CV_FOLDS)
    # A full elimination run gives each feature its removal order (1 = kept longest).
    order = RFE(_ranking_forest(), n_features_to_select=1, step=1).fit(
        features[candidates], target
    )
    rank = {c: int(r) for c, r in zip(candidates, order.ranking_)}
    selected = [c for c in candidates if rank[c] <= size]

    rows: list[dict[str, object]] = []
    for column in features.columns:
        if column in constants:
            reason = "dropped: constant in TRAIN"
        elif column in duplicates:
            reason = f"dropped: duplicate of {duplicates[column]}"
        elif column in selected:
            reason = f"selected (elimination rank {rank[column]})"
        else:
            reason = f"dropped by RFECV one-standard-error rule (rank {rank[column]})"
        rows.append(
            {
                "feature": column,
                "mutual_information": round(float(information[column]), 5),
                "label_correlation": _rounded(correlation.get(column)),
                "forest_importance": _rounded(
                    importance["forest_importance"].get(column)
                ),
                "permutation_importance": _rounded(
                    importance["permutation_importance"].get(column)
                ),
                "elimination_rank": rank.get(column),
                "selected": column in selected,
                "reason": reason,
            }
        )
    report = pd.DataFrame(rows)
    for score_column, rank_column in (
        ("label_correlation", "correlation_rank"),
        ("forest_importance", "forest_rank"),
    ):
        report[rank_column] = (
            report[score_column].rank(ascending=False, method="min").astype("Int64")
        )
    report["elimination_rank"] = report["elimination_rank"].astype("Int64")
    report = report.sort_values(
        "forest_importance", ascending=False, na_position="last"
    )
    report = report[
        [
            "feature",
            "label_correlation",
            "correlation_rank",
            "mutual_information",
            "forest_importance",
            "forest_rank",
            "permutation_importance",
            "elimination_rank",
            "selected",
            "reason",
        ]
    ]
    report.to_csv(cfg.REPORTS / "feature_selection.csv", index=False)

    _plot(report, cv_scores, len(selected))
    _plot_correlation_vs_forest(report)

    (cfg.DATA_PROCESSED / _SELECTED_FEATURES_FILE).write_text(
        json.dumps(
            {
                "selected": selected,
                "dropped_constant": constants,
                "dropped_duplicate": duplicates,
                "method": (
                    "variance filter -> correlation filter (|r| >= "
                    f"{DUPLICATE_CORRELATION}) -> label correlation vs mutual information vs "
                    "random-forest importance -> RFECV with class-weighted random forest, "
                    f"{cfg.CV_FOLDS}-fold average precision, one-standard-error rule, TRAIN only"
                ),
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"Selected {len(selected)} of {features.shape[1]} features: {selected}")
    return SelectionResult(selected=selected, report=report, cv_scores=cv_scores)
