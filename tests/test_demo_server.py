"""Contract tests for the FastAPI demo server."""

from __future__ import annotations

import unittest

import numpy as np
import pandas as pd
from fastapi.testclient import TestClient
from pydantic import ValidationError

from demo.server import (
    EXPLAIN,
    OTHER_PROTOCOL,
    DemoState,
    FlowRecord,
    PredictRequest,
    StreamResponse,
    SummaryResponse,
    app,
    benign_ranges,
    endpoint,
    get_demo_state,
    is_loopback,
    replay_stream,
    scored_stream,
)
from guardian import config as cfg
from guardian.enrichment import CATEGORICAL_FEATURES, NUMERIC_FEATURES


class FakeModel:
    """Return a fixed malicious probability for every row of a feature matrix."""

    def __init__(self, risk: float = 0.1) -> None:
        self.risk = risk

    def predict_proba(self, frame: pd.DataFrame) -> np.ndarray:
        return np.tile([1.0 - self.risk, self.risk], (len(frame), 1))


class BrokenModel:
    """Fail like a misconfigured model would."""

    def predict_proba(self, _frame: pd.DataFrame) -> np.ndarray:
        raise ValueError("model exploded")


def make_flow(index: int) -> FlowRecord:
    """Build one replayed flow with the fields the dashboard reads."""
    return FlowRecord(
        id=index,
        time="10:00:00",
        src="?:?",
        dst="?:?",
        protocol="TCP",
        bytes=0,
        packets=0,
        duration=0.0,
        risk=0.0,
        predicted=0,
        actual=0,
    )


def make_state(stream: list[FlowRecord] | None = None) -> DemoState:
    """Build a demo state without loading the trained artifacts."""
    flows = stream or []
    return DemoState(
        model=FakeModel(),
        threshold=0.5,
        normal_range={column: (0.0, 1000.0) for column in EXPLAIN},
        stream=flows,
        summary=SummaryResponse(
            metrics={},
            robustness=None,
            presets={},
            protocols=[],
            stream_size=len(flows),
            test_malicious=0,
        ),
    )


def enriched_replay_frame() -> pd.DataFrame:
    """Two complete flows, out of order, with every model column present."""
    return pd.DataFrame(
        {
            **{column: 0.0 for column in NUMERIC_FEATURES},
            **{column: "x" for column in CATEGORICAL_FEATURES},
            cfg.ROW_ID: [2, 1],
            cfg.TIME: pd.to_datetime(["2026-01-01 10:00:01", "2026-01-01 10:00:00"]),
            cfg.SRC_IP: ["10.0.0.1", "10.0.0.2"],
            cfg.SRC_PORT: [1000, 2000],
            cfg.DST_IP: ["10.0.0.3", "10.0.0.4"],
            cfg.DST_PORT: [80, 443],
            cfg.PROTOCOL: ["TCP", "UDP"],
            cfg.BYTES_SENT: [100.0, 200.0],
            cfg.BYTES_RECEIVED: [50.0, 60.0],
            cfg.PACKETS: [2.0, 3.0],
            cfg.DURATION: [0.5, 1.0],
            cfg.LABEL: [0, 1],
        }
    )


def payload(**overrides: object) -> dict[str, object]:
    """Return a valid dashboard form payload with optional overrides."""
    values: dict[str, object] = {
        "src_ip": "192.168.1.24",
        "dst_ip": "10.0.12.80",
        "source_port": 51544,
        "destination_port": 443,
        "protocol": "TCP",
        "time": "2026-12-08T10:00:00",
        "duration": 2.4,
        "packet_count": 48,
        "bytes_sent": 4800,
        "bytes_received": 7600,
    }
    values.update(overrides)
    return values


class DemoApiTests(unittest.TestCase):
    """Exercise the JSON contract used by demo/index.html."""

    state: DemoState
    client: TestClient

    def setUp(self) -> None:
        self.state = make_state(stream=[make_flow(index) for index in range(3)])
        app.dependency_overrides[get_demo_state] = lambda: self.state
        self.client = TestClient(app)

    def tearDown(self) -> None:
        app.dependency_overrides.clear()
        self.client.close()

    def test_index_is_served_without_caching(self) -> None:
        response = self.client.get("/")

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.headers["cache-control"], "no-store")
        self.assertIn("text/html", response.headers["content-type"])

    def test_summary_returns_loaded_state(self) -> None:
        response = self.client.get("/api/summary")

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json(), self.state.summary.model_dump())

    def test_stream_returns_requested_batch_and_next_offset(self) -> None:
        response = self.client.get("/api/stream", params={"offset": 0, "n": 2})

        self.assertEqual(response.status_code, 200)
        body = response.json()
        self.assertEqual([flow["id"] for flow in body["flows"]], [0, 1])
        self.assertEqual(body["next"], 2)

    def test_stream_wraps_offset_and_clamps_batch_size(self) -> None:
        response = self.client.get("/api/stream", params={"offset": 4, "n": 0})

        self.assertEqual(response.status_code, 200)
        body = response.json()
        self.assertEqual(len(body["flows"]), 1)
        self.assertEqual(body["flows"][0]["id"], 1)
        self.assertEqual(body["next"], 2)

    def test_predict_returns_score_and_signals(self) -> None:
        response = self.client.post("/api/predict", json=payload())

        self.assertEqual(response.status_code, 200)
        body = response.json()
        self.assertAlmostEqual(body["risk"], 0.1)
        self.assertFalse(body["malicious"])
        self.assertEqual(body["threshold"], 0.5)
        self.assertEqual(len(body["signals"]), len(EXPLAIN))
        self.assertTrue(any(signal["unusual"] for signal in body["signals"]))

    def test_predict_rejects_missing_field_with_dashboard_shape(self) -> None:
        values = payload()
        del values["src_ip"]

        response = self.client.post("/api/predict", json=values)

        self.assertEqual(response.status_code, 400)
        self.assertEqual(response.json(), {"error": "missing field 'src_ip'"})

    def test_predict_rejects_out_of_range_port(self) -> None:
        response = self.client.post("/api/predict", json=payload(source_port=70000))

        self.assertEqual(response.status_code, 400)
        self.assertIn("source_port", response.json()["error"])

    def test_predict_rejects_unknown_protocol(self) -> None:
        response = self.client.post("/api/predict", json=payload(protocol="XYZ"))

        self.assertEqual(response.status_code, 400)
        self.assertIn("protocol must be one of", response.json()["error"])

    def test_predict_rejects_invalid_ip(self) -> None:
        response = self.client.post("/api/predict", json=payload(src_ip="not-an-ip"))

        self.assertEqual(response.status_code, 400)
        self.assertIn("src_ip", response.json()["error"])

    def test_unhandled_error_returns_dashboard_shape(self) -> None:
        self.state.model = BrokenModel()
        client = TestClient(app, raise_server_exceptions=False)
        try:
            response = client.post("/api/predict", json=payload())
        finally:
            client.close()

        self.assertEqual(response.status_code, 500)
        self.assertEqual(response.json(), {"error": "internal error"})

    def test_unknown_path_returns_dashboard_shape(self) -> None:
        response = self.client.get("/api/unknown")

        self.assertEqual(response.status_code, 404)
        self.assertEqual(response.json(), {"error": "not found"})

    def test_predict_request_requires_positive_packet_count(self) -> None:
        with self.assertRaises(ValidationError):
            PredictRequest.model_validate(payload(packet_count=0))

    def test_stream_response_serializes_next_alias(self) -> None:
        response = StreamResponse(flows=[], next=5)

        self.assertEqual(response.model_dump(by_alias=True), {"flows": [], "next": 5})

    def test_endpoint_formats_missing_values(self) -> None:
        self.assertEqual(endpoint(None, None), "?:?")
        self.assertEqual(endpoint("10.0.0.1", 443), "10.0.0.1:443")

    def test_replay_stream_skips_flows_missing_measurements(self) -> None:
        frame = pd.DataFrame(
            {
                cfg.ROW_ID: [1, 2, 3, 4],
                cfg.TIME: pd.to_datetime(
                    [
                        "2026-01-01 10:00:00",
                        "2026-01-01 10:00:01",
                        "2026-01-01 10:00:02",
                        None,
                    ]
                ),
                cfg.SRC_IP: ["10.0.0.1", "10.0.0.2", "10.0.0.3", "10.0.0.4"],
                cfg.SRC_PORT: [1000, 2000, 3000, 4000],
                cfg.DST_IP: ["10.0.0.5", "10.0.0.6", "10.0.0.7", "10.0.0.8"],
                cfg.DST_PORT: [80, 443, 8080, 53],
                cfg.PROTOCOL: ["TCP", "UDP", float("nan"), "TCP"],
                cfg.BYTES_SENT: [100.0, float("nan"), 300.0, 400.0],
                cfg.BYTES_RECEIVED: [50.0, 10.0, 20.0, 30.0],
                cfg.PACKETS: [2.0, float("nan"), 4.0, 5.0],
                cfg.DURATION: [0.5, 1.0, 2.0, 3.0],
                cfg.LABEL: [0, 1, 1, 0],
                "risk": [0.1, 0.9, 0.7, 0.2],
            }
        )

        records = replay_stream(frame, threshold=0.5)

        self.assertEqual([record.id for record in records], [1, 3])
        self.assertEqual(
            [record.protocol for record in records], ["TCP", OTHER_PROTOCOL]
        )
        self.assertEqual([record.predicted for record in records], [0, 1])

    def test_benign_ranges_ignore_malicious_rows(self) -> None:
        frame = pd.DataFrame({column: [1.0, 2.0, 100.0] for column in EXPLAIN})
        frame[cfg.LABEL] = [0, 0, 1]

        ranges = benign_ranges(frame)

        low, high = ranges[cfg.DURATION]
        self.assertGreaterEqual(low, 1.0)
        self.assertLess(high, 100.0)

    def test_benign_ranges_require_benign_flows(self) -> None:
        with self.assertRaises(RuntimeError):
            benign_ranges(pd.DataFrame({cfg.LABEL: [1, 1]}))

    def test_scored_stream_sorts_by_time_and_scores(self) -> None:
        records = scored_stream(
            FakeModel(risk=0.7), enriched_replay_frame(), threshold=0.5
        )

        self.assertEqual([record.id for record in records], [1, 2])
        self.assertEqual([record.predicted for record in records], [1, 1])
        self.assertEqual(records[0].risk, 0.7)

    def test_is_loopback_accepts_only_local_hosts(self) -> None:
        self.assertTrue(is_loopback("127.0.0.1"))
        self.assertTrue(is_loopback("localhost"))
        self.assertTrue(is_loopback("::1"))
        self.assertFalse(is_loopback("0.0.0.0"))
        self.assertFalse(is_loopback("10.0.0.5"))
        self.assertFalse(is_loopback("example.com"))


if __name__ == "__main__":
    unittest.main()
