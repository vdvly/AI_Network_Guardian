# Live packet capture

The demo dashboard can score **real traffic from your machine** instead of replaying held-out test flows.

```
network ──> capture/guardian-capture ──(Unix socket)──> demo.server ──> browser
            (root, headers only)                        (normal user: groups flows, scores them)
```

The capture helper is the only part that needs root. It sends just the first 96 bytes of each packet (the headers, never the payload), then drops to the `nobody` user. The web server runs unprivileged.

## Requirements

- Linux (uses `AF_PACKET`), `gcc`, and `sudo`
- The project environment and a trained model (`models/guardian_model.joblib`; run `python -m scripts.run_pipeline` if missing)

## Run it

**1. Build the helper (once)**

```bash
gcc -O2 -Wall -o capture/guardian-capture capture/guardian_capture.c
```

**2. Start the server (normal user)**

```bash
.venv/bin/python -m demo.server --live
```

Your browser opens at http://127.0.0.1:8000. The server prints the exact helper command and the socket path (normally `/run/user/<uid>/guardian.sock`).

**3. Start the helper (second terminal)**

```bash
sudo capture/guardian-capture /run/user/$(id -u)/guardian.sock          # all interfaces
sudo capture/guardian-capture /run/user/$(id -u)/guardian.sock wlan0    # one interface
```

The server must be running first, because the helper connects to its socket.

**4. Watch it work**

Press **Start monitoring** in the browser. Generate some traffic (browse, `ping`, `curl`) and flows appear in the feed with a risk score and a BENIGN/THREAT verdict.

## What to expect

- Only **IPv4 TCP, UDP and ICMP** are scored, the protocols the model was trained on. Everything else (IPv6, ARP, VLAN-tagged frames) is ignored.
- Packets are grouped into flows by protocol and endpoints. A flow is scored once it has been **idle for 5 s**, or after **30 s** if it keeps going, so the feed trails real time by about 5 s.
- The dashboard's own polling is excluded, so it does not score itself.
- Live traffic has **no ground truth**: accuracy, false-alarm and missed counts are hidden, and the truth column shows "–".
- The server keeps the last 5000 scored flows in memory.

## Troubleshooting

| Symptom | Fix |
|---|---|
| `connect (is the demo server running with --live?)` | Start the server first, and use the socket path it prints. |
| `socket(AF_PACKET) (run with sudo)` | Run the helper with `sudo`. |
| `unknown interface` | Check names with `ip link`. |
| Nothing appears in the feed | Wait ~5 s after traffic stops, and make sure you pressed **Start monitoring**. Loopback traffic only appears if you capture `lo` or all interfaces. |
| Helper exits when the server restarts | Restart the helper after the server. |

## Security notes

- The socket is created with mode `0600`, so only your user (and root) can feed it packets.
- The server binds to `127.0.0.1` by default. Do not use `--allow-remote` with `--live`: the API is unauthenticated and would expose your traffic metadata.
- Only capture networks you own or are authorized to monitor.

## Files

- `capture/guardian_capture.c`: privileged helper
- `demo/live.py`: receives packets, builds flows, scores them
- `demo/server.py`: the `--live` flag and `/api/stream`
