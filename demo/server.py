"""AI Network Guardian live demo: replays held-out flows through the trained model and scores custom flows.

Run from the repository root (after scripts/run_pipeline.py):  python demo/server.py
Uses only the standard library plus the project's existing dependencies.
"""

from __future__ import annotations

import argparse
import json
import sys
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import joblib
import pandas as pd

from src import config as cfg
from src.enrichment import add_flow_features, model_frame

MODEL_PATH = cfg.MODELS / cfg.MODEL_FILE
METRICS_PATH = cfg.REPORTS / "model_metrics.json"
ROBUSTNESS_PATH = (
    cfg.REPORTS / "robustness.json"
)  # optional: written by pipeline stage 6
PAGE = Path(__file__).with_name("index.html")
# Protocol codes without a configured name (3-5 in the capture) are scored as missing.
OTHER_PROTOCOL = "OTHER"
PROTOCOLS = [*(cfg.PROTOCOL_CODE_MAP or {}).values(), OTHER_PROTOCOL]
INPUT_FIELDS = {
    cfg.SRC_PORT: int,
    cfg.DST_PORT: int,
    cfg.DURATION: float,
    cfg.PACKETS: int,
    cfg.BYTES_SENT: int,
    cfg.BYTES_RECEIVED: int,
}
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
PRESETS = {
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


def num(v):
    return None if pd.isna(v) else round(float(v), 4)


def endpoint(ip, port) -> str:
    ip = "?" if pd.isna(ip) else ip
    return f"{ip}:{'?' if pd.isna(port) else int(port)}"


def load_state():
    if not MODEL_PATH.exists() or not METRICS_PATH.exists():
        sys.exit("Model not found. Run `python scripts/run_pipeline.py` first.")
    model = joblib.load(MODEL_PATH)
    metrics = json.loads(METRICS_PATH.read_text(encoding="utf-8"))
    threshold = metrics["threshold"]

    train = add_flow_features(
        pd.read_csv(cfg.DATA_PROCESSED / "train.csv", parse_dates=[cfg.TIME])
    )
    benign = train[train[cfg.LABEL] == 0]
    normal_range = {
        c: (float(benign[c].quantile(0.01)), float(benign[c].quantile(0.99)))
        for c in EXPLAIN
    }

    # Held-out TEST flows (never seen in training) replayed in time order.
    test = pd.read_csv(
        cfg.DATA_PROCESSED / "test.csv", parse_dates=[cfg.TIME]
    ).sort_values([cfg.TIME, "row_id"])
    test["risk"] = model.predict_proba(model_frame(add_flow_features(test)))[:, 1]
    stream = [
        {
            "id": int(r.row_id),
            "time": r.time.strftime("%H:%M:%S"),
            "src": endpoint(r.source_ip_int, r.source_port),
            "dst": endpoint(r.destination_ip_int, r.destination_port),
            "protocol": OTHER_PROTOCOL if pd.isna(r.protocol) else r.protocol,
            "bytes": int(r.bytes_sent + r.bytes_received),
            "packets": int(r.packet_count),
            "duration": round(float(r.duration), 3),
            "risk": round(float(r.risk), 4),
            "predicted": int(r.risk >= threshold),
            "actual": int(r.label),
        }
        for r in test.itertuples()
    ]
    robustness = (
        json.loads(ROBUSTNESS_PATH.read_text(encoding="utf-8"))
        if ROBUSTNESS_PATH.exists()
        else None
    )
    summary = {
        "metrics": metrics,
        "robustness": robustness,
        "presets": PRESETS,
        "protocols": PROTOCOLS,
        "stream_size": len(stream),
        "test_malicious": int(test[cfg.LABEL].sum()),
    }
    return model, threshold, normal_range, stream, summary


MODEL, THRESHOLD, NORMAL_RANGE, STREAM, SUMMARY = load_state()


def score_flow(payload: dict) -> dict:
    row = {
        cfg.TIME: pd.to_datetime(payload.get("time") or pd.Timestamp.now()),
        cfg.SRC_IP: str(payload["src_ip"]).strip(),
        cfg.DST_IP: str(payload["dst_ip"]).strip(),
        cfg.PROTOCOL: str(payload["protocol"]),
    }
    for field, cast in INPUT_FIELDS.items():
        row[field] = cast(payload[field])
    if row[cfg.PROTOCOL] not in PROTOCOLS:
        raise ValueError(f"protocol must be one of {PROTOCOLS}")
    if row[cfg.PROTOCOL] == OTHER_PROTOCOL:
        row[cfg.PROTOCOL] = float("nan")  # same as an unnamed code in test.csv
    if (
        row[cfg.PACKETS] <= 0
        or min(row[cfg.DURATION], row[cfg.BYTES_SENT], row[cfg.BYTES_RECEIVED]) < 0
    ):
        raise ValueError(
            "packets must be positive; duration and byte counts cannot be negative"
        )
    if not all(0 <= row[p] <= 65535 for p in (cfg.SRC_PORT, cfg.DST_PORT)):
        raise ValueError("ports must be between 0 and 65535")
    row[cfg.BYTES_PER_PACKET] = (
        row[cfg.BYTES_SENT] / row[cfg.PACKETS]
    )  # same definition as the raw capture

    enriched = add_flow_features(
        pd.DataFrame([row])
    )  # raises ValueError on a malformed IP address
    risk = float(MODEL.predict_proba(model_frame(enriched))[0, 1])
    signals = []
    for col, label in EXPLAIN.items():
        value, (lo, hi) = float(enriched[col].iloc[0]), NORMAL_RANGE[col]
        signals.append(
            {
                "feature": label,
                "value": num(value),
                "normal_low": num(lo),
                "normal_high": num(hi),
                "unusual": not lo <= value <= hi,
            }
        )
    return {
        "risk": round(risk, 4),
        "malicious": risk >= THRESHOLD,
        "threshold": THRESHOLD,
        "signals": signals,
    }


class Handler(BaseHTTPRequestHandler):
    def send(self, status: int, body: bytes, kind: str) -> None:
        self.send_response(status)
        self.send_header("Content-Type", kind)
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def json(self, data, status: int = 200) -> None:
        self.send(status, json.dumps(data).encode("utf-8"), "application/json")

    def do_GET(self):
        url = urlparse(self.path)
        if url.path in ("/", "/index.html"):
            self.send(200, PAGE.read_bytes(), "text/html; charset=utf-8")
        elif url.path == "/api/summary":
            self.json(SUMMARY)
        elif url.path == "/api/stream":
            q = parse_qs(url.query)
            offset = int(q.get("offset", ["0"])[0]) % len(STREAM)
            n = max(1, min(int(q.get("n", ["5"])[0]), 50))
            batch = [STREAM[(offset + i) % len(STREAM)] for i in range(n)]
            self.json({"flows": batch, "next": (offset + n) % len(STREAM)})
        else:
            self.json({"error": "not found"}, 404)

    def do_POST(self):
        if urlparse(self.path).path != "/api/predict":
            return self.json({"error": "not found"}, 404)
        try:
            payload = json.loads(
                self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}"
            )
            self.json(score_flow(payload))
        except KeyError as missing:
            self.json({"error": f"missing field {missing}"}, 400)
        except (ValueError, TypeError) as error:
            self.json({"error": str(error)}, 400)

    def log_message(self, *args):  # keep the console quiet during the demo
        pass


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--no-browser", action="store_true")
    args = parser.parse_args()
    server = ThreadingHTTPServer(("127.0.0.1", args.port), Handler)
    url = f"http://127.0.0.1:{args.port}/"
    m = SUMMARY["metrics"]
    print(
        f"AI Network Guardian demo  |  model: {m['selected_model']}  |  test F1 {m['test']['f1']:.3f}"
    )
    print(f"Open {url}  (Ctrl+C to stop)")
    if not args.no_browser:
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopped.")


if __name__ == "__main__":
    main()
