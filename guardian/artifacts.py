"""Explicit checks for artifacts passed between pipeline stages."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


def require_artifact(path: Path, producer: str) -> Path:
    """Return ``path``, or explain which stage has to run first."""
    if not path.exists():
        raise RuntimeError(f"{path.name} is missing; run the {producer} stage first")
    return path


def load_json_artifact(path: Path, producer: str) -> dict[str, Any]:
    """Read a JSON object artifact, naming its producer if it is missing or malformed."""
    text = require_artifact(path, producer).read_text(encoding="utf-8")
    try:
        payload = json.loads(text)
    except json.JSONDecodeError as error:
        raise RuntimeError(
            f"{path.name} is malformed; rerun the {producer} stage"
        ) from error
    if not isinstance(payload, dict):
        raise TypeError(f"{path.name} is malformed; rerun the {producer} stage")
    return payload
