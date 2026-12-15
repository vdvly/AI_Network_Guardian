"""AI Network Guardian live demo: replays held-out flows through the trained model and scores custom flows.

Run from the repository root (after `python -m scripts.run_pipeline`):

    python -m demo.server

Serves the dashboard and JSON API with FastAPI and uvicorn.
"""

from __future__ import annotations

import argparse
import ipaddress
import json
import logging
import threading
import webbrowser
from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Annotated, Any

import joblib
import pandas as pd
import uvicorn
from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel, ConfigDict, Field, field_validator
from starlette.exceptions import HTTPException as StarletteHTTPException
from starlette.middleware.base import RequestResponseEndpoint
from starlette.responses import Response

from demo.live import SOCKET_PATH, LiveCapture
from guardian import config as cfg
from guardian.artifacts import read_timed_table
from guardian.enrichment import add_flow_features, model_frame

MODEL_PATH = cfg.MODELS / cfg.MODEL_FILE
METRICS_PATH = cfg.REPORTS / cfg.MODEL_METRICS_FILE
ROBUSTNESS_PATH = (
    cfg.REPORTS / cfg.ROBUSTNESS_FILE
)  # optional: written by pipeline stage 7
PAGE = Path(__file__).with_name("index.html")
# Protocol codes without a configured name (3-5 in the capture) are scored as missing.
OTHER_PROTOCOL = "OTHER"
PROTOCOLS = [*(cfg.PROTOCOL_CODE_MAP or {}).values(), OTHER_PROTOCOL]
# Features shown to explain a verdict, compared with the benign range seen in TRAIN.
EXPLAIN = {
    cfg.DURATION: "Duration (s)",
    cfg.PACKETS: "Packets",
    cfg.BYTES_SENT: "Bytes sent",
    cfg.BYTES_RECEIVED: "Bytes received",
    cfg.BYTES_PER_PACKET: "Bytes / packet",
    "packets_per_sec": "Packets / s",
    "out_in_byte_ratio": "Sent / received ratio",
    cfg.DST_PORT: "Destination port",
}
PRESETS: dict[str, dict[str, str | int | float]] = {
    "Normal web browsing": {
        "src_ip": "192.168.1.24",
        "dst_ip": "10.0.12.80",
        "source_port": 51544,
        "destination_port": 443,
        "protocol": "TCP",
        "duration": 2.4,
        "packet_count": 48,
        "bytes_sent": 4800,
        "bytes_received": 7600,
    },
    "DNS lookup": {
        "src_ip": "192.168.1.24",
        "dst_ip": "10.0.0.53",
        "source_port": 40211,
        "destination_port": 53,
        "protocol": "UDP",
        "duration": 0.6,
        "packet_count": 12,
        "bytes_sent": 1200,
        "bytes_received": 1900,
    },
    "Port scan probe": {
        "src_ip": "192.168.7.13",
        "dst_ip": "10.0.44.9",
        "source_port": 40000,
        "destination_port": 31337,
        "protocol": "TCP",
        "duration": 0.03,
        "packet_count": 2,
        "bytes_sent": 80,
        "bytes_received": 60,
    },
    "Data exfiltration": {
        "src_ip": "192.168.3.77",
        "dst_ip": "10.0.91.4",
        "source_port": 49822,
        "destination_port": 8443,
        "protocol": "TCP",
        "duration": 42.0,
        "packet_count": 6200,
        "bytes_sent": 850000,
        "bytes_received": 2100,
    },
    "RDP brute force": {
        "src_ip": "192.168.9.201",
        "dst_ip": "10.0.5.10",
        "source_port": 52011,
        "destination_port": 3389,
        "protocol": "TCP",
        "duration": 0.4,
        "packet_count": 4,
        "bytes_sent": 240,
        "bytes_received": 150,
    },
}


class PredictRequest(BaseModel):
    """Validate a flow submitted by the dashboard form."""

    model_config = ConfigDict(str_strip_whitespace=True)

    src_ip: str
    dst_ip: str
    protocol: str
    source_port: int = Field(ge=0, le=65535)
    destination_port: int = Field(ge=0, le=65535)
    time: datetime | None = None
    duration: float = Field(ge=0)
    packet_count: int = Field(gt=0)
    bytes_sent: int = Field(ge=0)
    bytes_received: int = Field(ge=0)

    @field_validator("protocol")
    @classmethod
    def _known_protocol(cls, value: str) -> str:
        if value not in PROTOCOLS:
            raise ValueError(f"protocol must be one of {PROTOCOLS}")
        return value

    @field_validator("src_ip", "dst_ip")
    @classmethod
    def _valid_ip(cls, value: str) -> str:
        try:
            ipaddress.ip_address(value)
        except ValueError:
            raise ValueError(f"not a valid IP address: {value}") from None
        return value


class Signal(BaseModel):
    """One measurement compared with the benign range seen in TRAIN."""

    feature: str
    value: float | None
    normal_low: float | None
    normal_high: float | None
    unusual: bool


class ScoreResponse(BaseModel):
    """Verdict and supporting measurements for one scored flow."""

    risk: float
    malicious: bool
    threshold: float
    signals: list[Signal]


class FlowRecord(BaseModel):
    """One replayed TEST flow in the dashboard's traffic feed."""

    id: int
    time: str
    src: str
    dst: str
    protocol: str
    bytes: int
    packets: int
    duration: float
    risk: float
    predicted: int
    actual: int | None  # None for live traffic: no ground truth


class StreamResponse(BaseModel):
    """A batch of held-out TEST flows and the next replay offset."""

    model_config = ConfigDict(populate_by_name=True)

    flows: list[FlowRecord]
    next_offset: int = Field(alias="next")


class SummaryResponse(BaseModel):
    """Dashboard metadata: model metrics, robustness results, presets, protocols."""

    metrics: dict[str, Any]
    robustness: dict[str, Any] | None
    presets: dict[str, dict[str, str | int | float]]
    protocols: list[str]
    stream_size: int
    test_malicious: int
    live: bool = False


@dataclass
class DemoState:
    """Model artifacts and precomputed replay data shared by every request."""

    model: Any
    threshold: float
    normal_range: dict[str, tuple[float, float]]
    stream: list[FlowRecord]
    summary: SummaryResponse
    live: LiveCapture | None = None


def num(value: float) -> float | None:
    """Round a measurement for JSON, mapping missing values to null."""
    return None if pd.isna(value) else round(float(value), 4)


def endpoint(ip: str | float | None, port: int | None) -> str:
    """Format an endpoint for the traffic feed, using '?' for missing values."""
    address = "?" if pd.isna(ip) else str(ip)
    return f"{address}:{'?' if pd.isna(port) else port}"


def benign_ranges(train: pd.DataFrame) -> dict[str, tuple[float, float]]:
    """TRAIN benign 1st-99th percentile range for every explained feature."""
    benign = train[train[cfg.LABEL] == 0]
    if benign.empty:
        raise RuntimeError("TRAIN split has no benign flows; rerun the pipeline.")
    return {
        column: (
            float(benign[column].quantile(0.01)),
            float(benign[column].quantile(0.99)),
        )
        for column in EXPLAIN
    }


def scored_stream(
    model: Any, enriched_test: pd.DataFrame, threshold: float
) -> list[FlowRecord]:
    """Score held-out TEST flows in time order and shape them for the feed."""
    if enriched_test.empty:
        raise RuntimeError("TEST split is empty; rerun the pipeline.")
    scored = enriched_test.sort_values([cfg.TIME, cfg.ROW_ID]).copy()
    scored["risk"] = model.predict_proba(model_frame(scored))[:, 1]
    stream = replay_stream(scored, threshold)
    if not stream:
        raise RuntimeError(
            "TEST split has no complete flows to replay; rerun the pipeline."
        )
    return stream


def load_state() -> DemoState:
    """Load the trained model, TRAIN benign ranges, and the TEST replay stream."""
    if not MODEL_PATH.exists() or not METRICS_PATH.exists():
        raise RuntimeError(
            "Model not found. Run `python -m scripts.run_pipeline` first."
        )
    model = joblib.load(MODEL_PATH)
    metrics = json.loads(METRICS_PATH.read_text(encoding="utf-8"))
    threshold = float(metrics["threshold"])

    train = add_flow_features(read_timed_table(cfg.TRAIN_FILE, "splitting"))
    # Held-out TEST flows (never seen in training) replayed in time order.
    test = add_flow_features(read_timed_table(cfg.TEST_FILE, "splitting"))
    stream = scored_stream(model, test, threshold)
    robustness = (
        json.loads(ROBUSTNESS_PATH.read_text(encoding="utf-8"))
        if ROBUSTNESS_PATH.exists()
        else None
    )
    summary = SummaryResponse(
        metrics=metrics,
        robustness=robustness,
        presets=PRESETS,
        protocols=PROTOCOLS,
        stream_size=len(stream),
        test_malicious=int(test[cfg.LABEL].sum()),
    )
    return DemoState(
        model=model,
        threshold=threshold,
        normal_range=benign_ranges(train),
        stream=stream,
        summary=summary,
    )


def replay_stream(scored: pd.DataFrame, threshold: float) -> list[FlowRecord]:
    """Shape scored TEST rows into feed records, skipping incomplete flows.

    Cleaning keeps invalid measurements as missing values, so a replay row can
    have NaN time, bytes, packets or duration. Those cannot be shown as
    numbers, so they are dropped explicitly instead of crashing on a cast.
    """
    required = [cfg.TIME, cfg.BYTES_SENT, cfg.BYTES_RECEIVED, cfg.PACKETS, cfg.DURATION]
    complete = scored.dropna(subset=required)
    skipped = len(scored) - len(complete)
    if skipped:
        print(f"Skipping {skipped} incomplete TEST flows in the replay stream")
    return [
        FlowRecord(
            id=int(record[cfg.ROW_ID]),
            time=record[cfg.TIME].strftime("%H:%M:%S"),
            src=endpoint(record[cfg.SRC_IP], record[cfg.SRC_PORT]),
            dst=endpoint(record[cfg.DST_IP], record[cfg.DST_PORT]),
            protocol=(
                OTHER_PROTOCOL
                if pd.isna(record[cfg.PROTOCOL])
                else record[cfg.PROTOCOL]
            ),
            bytes=int(record[cfg.BYTES_SENT] + record[cfg.BYTES_RECEIVED]),
            packets=int(record[cfg.PACKETS]),
            duration=round(float(record[cfg.DURATION]), 3),
            risk=round(float(record["risk"]), 4),
            predicted=int(record["risk"] >= threshold),
            actual=int(record[cfg.LABEL]),
        )
        for record in complete.to_dict(orient="records")
    ]


def score_flow(payload: PredictRequest, state: DemoState) -> ScoreResponse:
    """Score one flow with the exported pipeline and explain the verdict."""
    row: dict[str, Any] = {
        cfg.TIME: payload.time or pd.Timestamp.now(),
        cfg.SRC_IP: payload.src_ip,
        cfg.DST_IP: payload.dst_ip,
        cfg.SRC_PORT: payload.source_port,
        cfg.DST_PORT: payload.destination_port,
        cfg.PROTOCOL: (
            float("nan") if payload.protocol == OTHER_PROTOCOL else payload.protocol
        ),
        cfg.DURATION: payload.duration,
        cfg.PACKETS: payload.packet_count,
        cfg.BYTES_SENT: payload.bytes_sent,
        cfg.BYTES_RECEIVED: payload.bytes_received,
        cfg.BYTES_PER_PACKET: payload.bytes_sent / payload.packet_count,
    }
    enriched = add_flow_features(pd.DataFrame([row]))
    risk = float(state.model.predict_proba(model_frame(enriched))[0, 1])

    signals: list[Signal] = []
    for column, label in EXPLAIN.items():
        value = float(enriched[column].iloc[0])
        low, high = state.normal_range[column]
        signals.append(
            Signal(
                feature=label,
                value=num(value),
                normal_low=num(low),
                normal_high=num(high),
                unusual=not low <= value <= high,
            )
        )
    return ScoreResponse(
        risk=round(risk, 4),
        malicious=risk >= state.threshold,
        threshold=state.threshold,
        signals=signals,
    )


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncGenerator[None]:
    """Load the model and replay data once, when the server starts."""
    state = load_state()
    if LIVE["on"]:
        state.live = LiveCapture(state.model, state.threshold, LIVE["port"])
        state.summary.live = True
    app.state.demo = state
    metrics = state.summary.metrics
    print(
        "AI Network Guardian demo  |  "
        f"model: {metrics['selected_model']}  |  "
        f"test precision {metrics['test']['precision']:.3f}, "
        f"recall {metrics['test']['recall']:.3f}",
        flush=True,
    )
    yield


LIVE: dict[str, Any] = {"on": False, "port": 8000}  # set by main()

app = FastAPI(title="AI Network Guardian demo", lifespan=lifespan)


def get_demo_state(request: Request) -> DemoState:
    """Return the state loaded during application startup."""
    state: DemoState = request.app.state.demo
    return state


State = Annotated[DemoState, Depends(get_demo_state)]


@app.middleware("http")
async def no_store(_request: Request, call_next: RequestResponseEndpoint) -> Response:
    """Keep the browser from caching API responses and the dashboard page."""
    response = await call_next(_request)
    response.headers["Cache-Control"] = "no-store"
    return response


@app.exception_handler(RequestValidationError)
async def handle_validation_error(
    _request: Request, exc: RequestValidationError
) -> JSONResponse:
    """Return form-level validation errors in the dashboard's error shape."""
    errors = exc.errors()
    if not errors:
        return JSONResponse({"error": "invalid request"}, status_code=400)
    error = errors[0]
    location = ".".join(str(part) for part in error["loc"] if part != "body")
    message = (
        f"missing field '{location}'"
        if error["type"] == "missing"
        else f"{location}: {error['msg']}"
    )
    return JSONResponse({"error": message}, status_code=400)


@app.exception_handler(StarletteHTTPException)
async def handle_http_error(
    _request: Request, exc: StarletteHTTPException
) -> JSONResponse:
    """Return HTTP errors in the dashboard's error shape."""
    detail = "not found" if exc.status_code == 404 else str(exc.detail)
    return JSONResponse(
        {"error": detail},
        status_code=exc.status_code,
        headers=exc.headers,
    )


@app.exception_handler(Exception)
async def handle_unexpected_error(_request: Request, exc: Exception) -> JSONResponse:
    """Log unexpected failures and answer in the dashboard's error shape."""
    logging.getLogger(__name__).error("Unhandled demo error", exc_info=exc)
    return JSONResponse({"error": "internal error"}, status_code=500)


@app.get("/", include_in_schema=False)
@app.get("/index.html", include_in_schema=False)
async def index() -> FileResponse:
    """Serve the dashboard page."""
    return FileResponse(PAGE)


@app.get("/api/summary")
async def get_summary(state: State) -> SummaryResponse:
    """Return model metrics, robustness results, presets, and protocol names."""
    return state.summary


@app.get("/api/stream")
async def get_stream(state: State, offset: int = 0, n: int = 5) -> StreamResponse:
    """Return the next batch of held-out TEST flows in replay order, or of live flows."""
    if state.live:
        flows, next_offset = state.live.since(offset, max(1, min(n, 50)))
        return StreamResponse(flows=[FlowRecord(**f) for f in flows], next=next_offset)
    if not state.stream:
        raise HTTPException(status_code=503, detail="no flows available")
    offset %= len(state.stream)
    n = max(1, min(n, 50))
    flows = [state.stream[(offset + index) % len(state.stream)] for index in range(n)]
    return StreamResponse(
        flows=flows,
        next=(offset + n) % len(state.stream),
    )


@app.post("/api/predict")
def predict(payload: PredictRequest, state: State) -> ScoreResponse:
    """Score a custom flow and return the verdict with supporting measurements.

    Declared sync on purpose: FastAPI then runs the pandas/sklearn work in its
    threadpool instead of blocking the event loop. Bad input is rejected by
    ``PredictRequest``, so a failure here is a server fault and surfaces as 500.
    """
    return score_flow(payload, state)


def is_loopback(host: str) -> bool:
    """Return True when ``host`` names this machine only."""
    if host == "localhost":
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


def main() -> None:
    """Parse demo options and serve the dashboard with uvicorn."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument(
        "--live",
        action="store_true",
        help="score live packets sent by capture/guardian-capture",
    )
    parser.add_argument("--no-browser", action="store_true")
    parser.add_argument(
        "--allow-remote",
        action="store_true",
        help="Serve the unauthenticated API on a non-loopback address.",
    )
    args = parser.parse_args()
    if not is_loopback(args.host) and not args.allow_remote:
        parser.error(
            f"--host {args.host} would expose the unauthenticated demo API "
            "beyond this machine; pass --allow-remote to do it anyway"
        )

    LIVE.update(on=args.live, port=args.port)
    url = f"http://{args.host}:{args.port}/"
    print(f"Open {url}  (Ctrl+C to stop)", flush=True)
    if args.live:
        print(
            f"Then start the capture helper: sudo capture/guardian-capture {SOCKET_PATH}"
        )
    if not args.no_browser:
        timer = threading.Timer(1.0, webbrowser.open, args=(url,))
        timer.daemon = True
        timer.start()
    uvicorn.run(app, host=args.host, port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
