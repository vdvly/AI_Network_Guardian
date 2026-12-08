"""Focused tests for data validation and derived-flow calculations."""

import ipaddress
import unittest

import numpy as np
import pandas as pd

from src import config as cfg
from src.cleaning import clean_data
from src.enrichment import (
    CATEGORICAL_FEATURES,
    NUMERIC_FEATURES,
    add_flow_features,
    model_frame,
    safe_divide,
)
from src.integration import split_data
from src.robustness import (
    port_rule_predictions,
    score_predictions,
    time_rule_predictions,
)
from src.training import candidate_models, compare_models
from src.transformation import transform_data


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


class EnrichmentTests(unittest.TestCase):
    def test_safe_divide_handles_zero_and_missing_denominators(self) -> None:
        numerator: pd.Series = pd.Series([10.0, 10.0, np.nan])
        denominator: pd.Series = pd.Series([2.0, 0.0, 1.0])
        result = safe_divide(numerator, denominator)

        self.assertEqual(result.iloc[:2].tolist(), [5.0, 0.0])
        self.assertTrue(pd.isna(result.iloc[2]))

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


class TrainingTests(unittest.TestCase):
    def test_compare_models_ranks_every_candidate_by_f1(self) -> None:
        generator = np.random.default_rng(cfg.RANDOM_STATE)
        target = pd.Series(np.repeat([0, 1], 30))
        features = generator.normal(size=(60, 3)) + target.to_numpy()[:, None] * 2

        comparison = compare_models(features, target, candidate_models())

        self.assertEqual(
            set(comparison["model"]),
            {"logistic_regression", "random_forest", "gradient_boosting"},
        )
        self.assertTrue(comparison["f1"].is_monotonic_decreasing)


class RobustnessTests(unittest.TestCase):
    def test_rule_baselines_use_port_and_clock_only(self) -> None:
        frame = sample_flows()
        frame[cfg.TIME] = pd.to_datetime(["2024-01-01 21:00:00", "2024-01-01 09:00:00"])

        self.assertEqual(port_rule_predictions(frame).tolist(), [1, 0])
        self.assertEqual(time_rule_predictions(frame).tolist(), [1, 0])

    def test_scores_leave_recall_empty_without_malicious_flows(self) -> None:
        scores = score_predictions(pd.Series([0, 0, 0]), np.array([0, 1, 0]))

        self.assertTrue(np.isnan(float(scores["recall"])))
        self.assertAlmostEqual(float(scores["false_alarm_rate"]), 1 / 3)

    def test_time_split_keeps_later_flows_for_testing(self) -> None:
        frame = pd.concat([sample_flows()] * 5, ignore_index=True)
        frame[cfg.TIME] = pd.date_range("2024-01-01", periods=len(frame), freq="h")

        train, test = split_data(frame, strategy="time")

        self.assertLess(train[cfg.TIME].max(), test[cfg.TIME].min())
        self.assertEqual(len(test), 2)


class TransformationTests(unittest.TestCase):
    def test_protocol_codes_are_mapped_to_names(self) -> None:
        frame = pd.concat([sample_flows().iloc[[0]]] * 3, ignore_index=True)
        frame[cfg.PROTOCOL] = [0, 1, 2]

        transformed = transform_data(frame)

        self.assertEqual(
            transformed[cfg.PROTOCOL].tolist(),
            ["TCP", "UDP", "ICMP"],
        )


if __name__ == "__main__":
    unittest.main()
