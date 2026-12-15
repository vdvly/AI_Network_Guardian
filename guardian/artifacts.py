"""Explicit checks and read conventions for artifacts passed between stages."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd

from guardian import config as cfg

__all__ = [
    "load_json_artifact",
    "read_matrix",
    "read_timed_table",
    "require_artifact",
    "write_json_atomic",
    "write_text_atomic",
]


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


def write_text_atomic(path: Path, text: str) -> None:
    """Write text through a temporary sibling, then rename it into place.

    A crash mid-write leaves the previous artifact intact instead of a
    truncated file.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp")
    temporary.write_text(text, encoding="utf-8")
    temporary.replace(path)


def write_json_atomic(path: Path, payload: object) -> None:
    """Serialize ``payload`` as indented JSON and write it atomically."""
    write_text_atomic(path, json.dumps(payload, indent=2))


def read_timed_table(name: str, producer: str) -> pd.DataFrame:
    """Read a CSV artifact that carries flow timestamps, parsing them."""
    path = require_artifact(cfg.DATA_PROCESSED / name, producer)
    return pd.read_csv(path, parse_dates=[cfg.TIME])


def read_matrix(name: str) -> pd.DataFrame:
    """Read a row_id-indexed matrix written by enrichment."""
    path = require_artifact(cfg.DATA_PROCESSED / name, "enrichment")
    return pd.read_csv(path, index_col=cfg.ROW_ID)
