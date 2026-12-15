"""Live capture for the demo: receive packet headers from the privileged
`capture/guardian-capture` helper, group them into flows, and score each
finished flow with the trained model. This process needs no root.
"""

from __future__ import annotations

import os
import socket
import struct
import tempfile
import threading
import time
from collections import deque
from typing import Any

import pandas as pd

from guardian import config as cfg
from guardian.enrichment import add_flow_features, model_frame

PROTOCOL_NAMES = {6: "TCP", 17: "UDP", 1: "ICMP"}  # the only protocols the model knows
IDLE_SECONDS = 5  # a flow with no packets for this long is finished
MAX_FLOW_SECONDS = 30  # long flows are cut so they still show up
KEEP = 5000
SOCKET_PATH = os.path.join(
    os.environ.get("XDG_RUNTIME_DIR") or tempfile.gettempdir(), "guardian.sock"
)


class LiveCapture:
    """Background sniffer. `since(offset)` returns finished, scored flows."""

    def __init__(self, model: Any, threshold: float, ignore_port: int) -> None:
        self.model, self.threshold, self.ignore_port = model, threshold, ignore_port
        if os.path.exists(SOCKET_PATH):
            os.unlink(SOCKET_PATH)
        self.listener = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        self.listener.bind(SOCKET_PATH)
        os.chmod(SOCKET_PATH, 0o600)
        self.listener.listen(1)
        self.listener.settimeout(1)
        self.flows: dict[tuple[Any, ...], dict[str, Any]] = {}
        self.records: deque[tuple[int, dict[str, Any]]] = deque(maxlen=KEEP)
        self.seq = 0
        self.lock = threading.Lock()
        threading.Thread(target=self._run, daemon=True).start()

    def since(self, offset: int, n: int) -> tuple[list[dict[str, Any]], int]:
        """Flows with seq >= offset (at most n), and the next offset."""
        with self.lock:
            batch = [r for s, r in self.records if s >= offset][:n]
            return batch, batch[-1]["id"] + 1 if batch else self.seq

    def _run(self) -> None:
        conn: socket.socket | None = None
        buf = bytearray()  # frames are [u16 length][bytes]
        while True:
            try:
                if conn is None:
                    conn = self.listener.accept()[0]
                    conn.settimeout(1)
                    buf.clear()
                else:
                    chunk = conn.recv(65536)
                    if not chunk:  # helper exited; wait for the next one
                        conn = None
                    buf += chunk
                    while len(buf) >= 2 and len(buf) >= 2 + (
                        size := (buf[0] << 8 | buf[1])
                    ):
                        self._packet(bytes(buf[2 : 2 + size]))
                        del buf[: 2 + size]
            except TimeoutError:
                pass
            except OSError:
                conn = None
            self._expire()

    def _packet(self, data: bytes) -> None:
        if data[12:14] != b"\x08\x00" or len(data) < 34:  # IPv4 over ethernet only
            return
        ip = data[14:]
        ihl, proto = (ip[0] & 15) * 4, ip[9]
        name = PROTOCOL_NAMES.get(proto)
        if name is None:
            return
        sport = dport = 0
        if proto != 1:
            if len(ip) < ihl + 4:
                return
            sport, dport = struct.unpack("!HH", ip[ihl : ihl + 4])
        if self.ignore_port in (sport, dport):  # the dashboard's own polling
            return
        a = (socket.inet_ntoa(ip[12:16]), sport)
        b = (socket.inet_ntoa(ip[16:20]), dport)
        size, now = struct.unpack("!H", ip[2:4])[0], time.time()
        flow = self.flows.setdefault(
            (name, *sorted([a, b])),
            {"a": a, "b": b, "proto": name, "t0": now, "n": 0, "sent": 0, "recv": 0},
        )
        flow["t1"] = now
        flow["n"] += 1
        flow["sent" if a == flow["a"] else "recv"] += size

    def _expire(self) -> None:
        now = time.time()
        done = [
            k
            for k, f in self.flows.items()
            if now - f["t1"] > IDLE_SECONDS or now - f["t0"] > MAX_FLOW_SECONDS
        ]
        if done:
            self._score([self.flows.pop(k) for k in done])

    def _score(self, flows: list[dict[str, Any]]) -> None:
        frame = pd.DataFrame(
            [
                {
                    cfg.TIME: pd.Timestamp.fromtimestamp(f["t0"]),
                    cfg.SRC_IP: f["a"][0],
                    cfg.DST_IP: f["b"][0],
                    cfg.SRC_PORT: f["a"][1],
                    cfg.DST_PORT: f["b"][1],
                    cfg.PROTOCOL: f["proto"],
                    cfg.DURATION: f["t1"] - f["t0"],
                    cfg.PACKETS: f["n"],
                    cfg.BYTES_SENT: f["sent"],
                    cfg.BYTES_RECEIVED: f["recv"],
                    cfg.BYTES_PER_PACKET: f["sent"] / f["n"],
                }
                for f in flows
            ]
        )
        risks = self.model.predict_proba(model_frame(add_flow_features(frame)))[:, 1]
        with self.lock:
            for f, risk in zip(flows, risks, strict=True):
                self.records.append(
                    (
                        self.seq,
                        {
                            "id": self.seq,
                            "time": time.strftime("%H:%M:%S", time.localtime(f["t0"])),
                            "src": f"{f['a'][0]}:{f['a'][1]}",
                            "dst": f"{f['b'][0]}:{f['b'][1]}",
                            "protocol": f["proto"],
                            "bytes": f["sent"] + f["recv"],
                            "packets": f["n"],
                            "duration": round(f["t1"] - f["t0"], 3),
                            "risk": round(float(risk), 4),
                            "predicted": int(risk >= self.threshold),
                            "actual": None,  # live traffic has no ground truth
                        },
                    )
                )
                self.seq += 1
