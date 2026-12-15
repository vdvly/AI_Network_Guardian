"""Focused tests for data validation and derived-flow calculations."""

import io
import ipaddress
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest import mock

import numpy as np
import pandas as pd

import scripts.run_pipeline as runner
from guardian import config as cfg
from guardian.artifacts import load_json_artifact, require_artifact
from guardian.cleaning import clean_data
from guardian.enrichment import (
    CATEGORICAL_FEATURES,
    NUMERIC_FEATURES,
    TIME_FEATURES,
    add_flow_features,
    build_preprocessor,
    choose_log_features,
    model_frame,
    safe_divide,
)
from guardian.robustness import (
    port_rule_predictions,
    score_predictions,
    time_rule_predictions,
)
from guardian.selection import (
    constant_features,
    duplicate_features,
    forest_importance,
    label_correlation,
    one_standard_error_size,
)
from guardian.splitting import split_data
from guardian.training import (
    CANDIDATES,
    candidate_models,
    choose_threshold,
    compare_models,
)
from guardian.transformation import transform_data


def sample_flows() -> pd.DataFrame:
    return pd.DataFrame(
        {
            cfg.TIME: ["2024-01-01 10:00:00", "2024-01-06 12:00:00"],
            cfg.SRC_IP: [3232235777, 3232235778],
            cfg.DST_IP: [3232235780, 134744072],
            cfg.SRC_PORT: [443, 53000],
            cfg.DST_PORT: [53000, 53],
            cfg.PROTOCOL: [6, 17],
            cfg.DURATION: [2.0, 0.0],
            cfg.PACKETS: [4, 2],
            cfg.BYTES_SENT: [100, 40],
            cfg.BYTES_RECEIVED: [50, 20],
            cfg.LABEL: [0, 1],
            cfg.BYTES_PER_PACKET: [25.0, 20.0],
        }
    )


class CleaningTests(unittest.TestCase):
    def test_invalid_measurements_become_missing_and_are_reported(self) -> None:
        frame = sample_flows()
        frame.loc[0, cfg.DURATION] = -1

        result = clean_data(frame)

        self.assertTrue(result.frame[cfg.DURATION].isna().iloc[0])
        self.assertEqual(
            result.log["invalid_cells_set_to_nan"],
            {
                cfg.DURATION: 1,
                cfg.PACKETS: 0,
                cfg.BYTES_SENT: 0,
                cfg.BYTES_RECEIVED: 0,
                cfg.BYTES_PER_PACKET: 0,
                cfg.SRC_PORT: 0,
                cfg.DST_PORT: 0,
                cfg.SRC_IP: 0,
                cfg.DST_IP: 0,
            },
        )
        self.assertEqual(result.frame[cfg.ROW_ID].tolist(), [0, 1])

    def test_missing_required_column_fails_with_column_name(self) -> None:
        frame = sample_flows().drop(columns=[cfg.LABEL])

        with self.assertRaisesRegex(ValueError, cfg.LABEL):
            clean_data(frame)

    def test_duplicate_and_unlabeled_rows_are_dropped_and_counted(self) -> None:
        frame = pd.concat([sample_flows(), sample_flows().iloc[[0]]], ignore_index=True)
        frame.loc[3, cfg.LABEL] = np.nan

        result = clean_data(frame)

        self.assertEqual(result.log["exact_duplicates_removed"], 1)
        self.assertEqual(result.log["rows_dropped_missing_label"], 1)
        self.assertEqual(result.frame[cfg.ROW_ID].tolist(), [0, 1])

    def test_non_binary_label_fails(self) -> None:
        frame = sample_flows()
        frame.loc[0, cfg.LABEL] = 2

        with self.assertRaisesRegex(ValueError, "binary labels"):
            clean_data(frame)


class EnrichmentTests(unittest.TestCase):
    def test_safe_divide_handles_non_positive_and_missing_denominators(self) -> None:
        numerator: pd.Series = pd.Series([10.0, 10.0, 10.0, np.nan])
        denominator: pd.Series = pd.Series([2.0, 0.0, -2.0, 1.0])
        result = safe_divide(numerator, denominator)

        self.assertEqual(result.iloc[:3].tolist(), [5.0, 0.0, 0.0])
        self.assertTrue(pd.isna(result.iloc[3]))

    def test_flow_features_use_flow_level_context(self) -> None:
        frame = sample_flows()
        frame[cfg.TIME] = pd.to_datetime(frame[cfg.TIME])
        frame[cfg.SRC_IP] = frame[cfg.SRC_IP].map(
            lambda value: str(ipaddress.IPv4Address(value))
        )
        frame[cfg.DST_IP] = frame[cfg.DST_IP].map(
            lambda value: str(ipaddress.IPv4Address(value))
        )

        enriched = add_flow_features(frame)

        self.assertEqual(enriched.loc[0, "total_bytes"], 150)
        self.assertEqual(enriched.loc[0, "packets_per_sec"], 2)
        self.assertEqual(enriched.loc[0, "src_port_range"], "well_known")
        self.assertEqual(enriched.loc[0, "same_subnet_24"], 1.0)
        self.assertEqual(enriched.loc[1, "is_weekend"], 1.0)

    def test_model_frame_selects_shared_model_columns(self) -> None:
        frame = sample_flows()
        frame[cfg.TIME] = pd.to_datetime(frame[cfg.TIME])
        frame[cfg.SRC_IP] = frame[cfg.SRC_IP].map(
            lambda value: str(ipaddress.IPv4Address(value))
        )
        frame[cfg.DST_IP] = frame[cfg.DST_IP].map(
            lambda value: str(ipaddress.IPv4Address(value))
        )

        matrix = model_frame(add_flow_features(frame))

        self.assertEqual(
            matrix.columns.tolist(),
            [*NUMERIC_FEATURES, *CATEGORICAL_FEATURES],
        )
        self.assertNotIn(cfg.LABEL, matrix.columns)

    def test_hour_is_encoded_on_a_circle(self) -> None:
        frame = pd.concat([sample_flows().iloc[[0]]] * 3, ignore_index=True)
        frame[cfg.TIME] = pd.to_datetime(
            ["2024-01-01 23:00:00", "2024-01-02 00:00:00", "2024-01-01 12:00:00"]
        )
        frame[cfg.SRC_IP] = "192.168.1.1"
        frame[cfg.DST_IP] = "192.168.1.4"

        enriched = add_flow_features(frame)
        points = enriched[["hour_sin", "hour_cos"]].to_numpy()

        # 23:00 and 00:00 sit next to each other; noon is on the far side.
        self.assertLess(np.linalg.norm(points[0] - points[1]), 0.3)
        self.assertGreater(np.linalg.norm(points[1] - points[2]), 1.9)

    def test_time_features_follow_the_config_switch(self) -> None:
        for feature in TIME_FEATURES:
            self.assertEqual(feature in NUMERIC_FEATURES, cfg.INCLUDE_TIME_FEATURES)


class SelectionTests(unittest.TestCase):
    def test_constant_and_duplicate_columns_are_found(self) -> None:
        frame = pd.DataFrame(
            {
                "useful": [1.0, 2.0, 3.0, 4.0],
                "copy": [2.0, 4.0, 6.0, 8.0],
                "constant": [5.0, 5.0, 5.0, 5.0],
            }
        )
        information = pd.Series({"useful": 0.5, "copy": 0.4, "constant": 0.0})

        self.assertEqual(constant_features(frame), ["constant"])
        self.assertEqual(
            duplicate_features(frame.drop(columns=["constant"]), information),
            {"copy": "useful"},
        )

    def test_forest_finds_a_pattern_that_correlation_misses(self) -> None:
        rng = np.random.default_rng(0)
        size = 600
        flow_size = rng.uniform(-1.0, 1.0, size)
        # Very small and very large flows are attacks: a U-shape with no linear trend.
        target = pd.Series((np.abs(flow_size) > 0.6).astype(int))
        frame = pd.DataFrame({"flow_size": flow_size, "noise": rng.normal(size=size)})

        correlation = label_correlation(frame, target)
        importance = forest_importance(frame, target)

        self.assertLess(correlation["flow_size"], 0.15)
        self.assertGreater(
            importance.loc["flow_size", "forest_importance"],
            importance.loc["noise", "forest_importance"],
        )
        self.assertGreater(importance.loc["flow_size", "permutation_importance"], 0.1)

    def test_one_standard_error_rule_prefers_fewer_features(self) -> None:
        scores = pd.DataFrame(
            {
                "features": [3, 4, 5, 6],
                "mean_average_precision": [0.90, 0.985, 0.99, 0.991],
                "std_average_precision": [0.02, 0.01, 0.01, 0.02],
            }
        )

        # Best is 0.991 with standard error 0.02 / sqrt(4) = 0.01, so 4 features suffice.
        self.assertEqual(one_standard_error_size(scores, folds=4), 4)


class TrainingTests(unittest.TestCase):
    def test_candidate_registry_builds_every_model(self) -> None:
        models = candidate_models()

        self.assertEqual(set(models), set(CANDIDATES))

    def test_compare_models_ranks_every_candidate_by_selection_metric(self) -> None:
        generator = np.random.default_rng(cfg.RANDOM_STATE)
        target = pd.Series(np.repeat([0, 1], 30))
        features = generator.normal(size=(60, 3)) + target.to_numpy()[:, None] * 2
        fast = {
            name: candidate_models()[name]
            for name in ("logistic_regression", "logistic_regression_weighted")
        }

        comparison = compare_models(features, target, fast)

        self.assertEqual(set(comparison["model"]), set(fast))
        self.assertTrue(comparison[cfg.SELECTION_METRIC].is_monotonic_decreasing)
        self.assertEqual(
            set(comparison["class_weight"]),
            {"none", "balanced"},
        )

    def test_precision_weighted_threshold_avoids_false_alarms(self) -> None:
        target = pd.Series([0, 0, 0, 0, 1, 1, 1, 1])
        # One benign flow scores 0.6; recall-only thinking would set the threshold below it.
        risk = np.array([0.1, 0.2, 0.3, 0.6, 0.55, 0.7, 0.8, 0.9])

        threshold = choose_threshold(target, risk, beta=0.5)

        self.assertEqual(threshold, 0.7)


class SplittingTests(unittest.TestCase):
    def test_time_split_keeps_later_flows_for_testing(self) -> None:
        frame = pd.concat([sample_flows()] * 5, ignore_index=True)
        frame[cfg.TIME] = pd.date_range("2024-01-01", periods=len(frame), freq="h")

        train, test = split_data(frame, strategy="time")

        self.assertLess(train[cfg.TIME].max(), test[cfg.TIME].min())
        self.assertEqual(len(test), 2)

    def test_default_split_is_stratified_and_reproducible(self) -> None:
        frame = pd.concat([sample_flows()] * 50, ignore_index=True)

        train, test = split_data(frame)

        self.assertEqual((len(train), len(test)), (80, 20))
        self.assertFalse(set(train.index) & set(test.index))
        for label in (0, 1):
            share = frame[cfg.LABEL].eq(label).mean()
            self.assertAlmostEqual(train[cfg.LABEL].eq(label).mean(), share, delta=0.1)
            self.assertAlmostEqual(test[cfg.LABEL].eq(label).mean(), share, delta=0.1)
        again_train, again_test = split_data(frame)
        pd.testing.assert_frame_equal(train, again_train)
        pd.testing.assert_frame_equal(test, again_test)


class RobustnessTests(unittest.TestCase):
    def test_rule_baselines_use_port_and_clock_only(self) -> None:
        frame = sample_flows()
        frame[cfg.TIME] = pd.to_datetime(["2024-01-01 21:00:00", "2024-01-01 09:00:00"])

        self.assertEqual(port_rule_predictions(frame).tolist(), [1, 0])
        self.assertEqual(time_rule_predictions(frame).tolist(), [1, 0])

    def test_scores_leave_recall_empty_without_malicious_flows(self) -> None:
        scores = score_predictions(pd.Series([0, 0, 0]), np.array([0, 1, 0]))

        self.assertTrue(np.isnan(scores["recall"]))
        self.assertAlmostEqual(scores["false_alarm_rate"], 1 / 3)


class TransformationTests(unittest.TestCase):
    def test_protocol_codes_are_mapped_to_names(self) -> None:
        frame = pd.concat([sample_flows().iloc[[0]]] * 3, ignore_index=True)
        frame[cfg.PROTOCOL] = [0, 1, 2]

        transformed = transform_data(frame)

        self.assertEqual(
            transformed[cfg.PROTOCOL].tolist(),
            ["TCP", "UDP", "ICMP"],
        )

    def test_integer_ips_become_dotted_quads(self) -> None:
        frame = pd.concat([sample_flows().iloc[[0]]] * 2, ignore_index=True)
        frame[cfg.SRC_IP] = [3232235777, np.nan]
        frame[cfg.DST_IP] = [134744072, 3232235778]

        transformed = transform_data(frame)

        self.assertEqual(transformed[cfg.SRC_IP].iloc[0], "192.168.1.1")
        self.assertTrue(pd.isna(transformed[cfg.SRC_IP].iloc[1]))
        self.assertEqual(transformed[cfg.DST_IP].iloc[0], "8.8.8.8")

    def test_unknown_and_missing_protocol_stay_missing(self) -> None:
        frame = pd.concat([sample_flows().iloc[[0]]] * 2, ignore_index=True)
        frame[cfg.PROTOCOL] = [np.nan, 99]

        transformed = transform_data(frame)

        self.assertTrue(transformed[cfg.PROTOCOL].isna().all())

    def test_non_numeric_protocol_and_ip_are_type_errors(self) -> None:
        frame = sample_flows()
        frame[cfg.PROTOCOL] = ["TCP", "UDP"]
        frame[cfg.SRC_IP] = ["192.168.1.1", "10.0.0.1"]

        with self.assertRaisesRegex(TypeError, "Protocol code must be numeric"):
            transform_data(frame)

        numeric_protocol = frame.assign(**{cfg.PROTOCOL: [6, 17]})
        with self.assertRaisesRegex(TypeError, "IPv4 address must be numeric"):
            transform_data(numeric_protocol)


class PipelineCompositionTests(unittest.TestCase):
    def test_stages_compose_from_raw_capture_to_model_matrix(self) -> None:
        tiles = [sample_flows() for _ in range(30)]
        for index, tile in enumerate(tiles):
            # Keep every row distinct so cleaning does not drop exact duplicates.
            tile[cfg.DURATION] = tile[cfg.DURATION] + index
        raw = pd.concat(tiles, ignore_index=True)

        cleaned = clean_data(raw).frame
        transformed = transform_data(cleaned)
        train, test = split_data(transformed)
        train_enriched = add_flow_features(train)
        test_enriched = add_flow_features(test)
        numeric = list(NUMERIC_FEATURES)
        categorical = list(CATEGORICAL_FEATURES)
        log_features = choose_log_features(
            model_frame(train_enriched, numeric, categorical), numeric
        )
        preprocessor = build_preprocessor(numeric, categorical, log_features).fit(
            model_frame(train_enriched, numeric, categorical)
        )
        matrix = preprocessor.transform(
            model_frame(test_enriched, numeric, categorical)
        )

        self.assertEqual((len(train), len(test)), (48, 12))
        self.assertEqual(matrix.shape[0], len(test))
        self.assertTrue(np.isfinite(np.asarray(matrix, dtype=float)).all())

        # Transforming TEST must not update statistics fitted on TRAIN.
        scaler = preprocessor.named_transformers_["num"].named_steps["scale"]
        before = scaler.mean_.copy()
        preprocessor.transform(model_frame(test_enriched, numeric, categorical))
        np.testing.assert_array_equal(scaler.mean_, before)


class RunnerTests(unittest.TestCase):
    def setUp(self) -> None:
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.manifest_path = Path(directory.name) / "pipeline_manifest.json"
        patcher = mock.patch.multiple(
            runner,
            BUILD=Path(directory.name),
            MANIFEST_PATH=self.manifest_path,
        )
        patcher.start()
        self.addCleanup(patcher.stop)

    def test_manifest_reports_success(self) -> None:
        with redirect_stdout(io.StringIO()):
            runner.main([("first", lambda: None), ("second", lambda: None)])

        manifest = json.loads(self.manifest_path.read_text(encoding="utf-8"))
        self.assertEqual(manifest["status"], "success")
        self.assertEqual(manifest["stages"], ["first", "second"])

    def test_manifest_reports_the_failed_stage(self) -> None:
        def explode() -> None:
            raise RuntimeError("stage exploded")

        with (
            self.assertRaisesRegex(RuntimeError, "stage exploded"),
            redirect_stdout(io.StringIO()),
        ):
            runner.main([("first", lambda: None), ("second", explode)])

        manifest = json.loads(self.manifest_path.read_text(encoding="utf-8"))
        self.assertEqual(manifest["status"], "failed")
        self.assertEqual(manifest["failed_stage"], "second")
        self.assertEqual(manifest["stages"], ["first"])
        self.assertIn("stage exploded", manifest["error"])


class ArtifactTests(unittest.TestCase):
    def test_require_artifact_names_the_producing_stage(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            missing = Path(directory) / "X_train.csv"

            with self.assertRaisesRegex(RuntimeError, "run the enrichment stage"):
                require_artifact(missing, "enrichment")

    def test_load_json_artifact_rejects_malformed_payloads(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "selected_features.json"

            path.write_text("{not json", encoding="utf-8")
            with self.assertRaisesRegex(RuntimeError, "malformed"):
                load_json_artifact(path, "selection")

            path.write_text("[]", encoding="utf-8")
            with self.assertRaisesRegex(TypeError, "malformed"):
                load_json_artifact(path, "selection")


if __name__ == "__main__":
    unittest.main()
