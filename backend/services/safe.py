"""Helpers for optional evidence: a failed step is reported in its own block and never stops the analysis."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Callable

import numpy as np


def safe(step: Callable[[], dict]) -> dict:
    try:
        return {"ok": True, **step()}
    except Exception as e:  # noqa: BLE001
        return {"ok": False, "error": f"{type(e).__name__}: {e}"[:200]}


def unit(v: Any) -> np.ndarray:
    v = np.nan_to_num(np.asarray(v, dtype=float))
    n = float(np.linalg.norm(v))
    return v / n if n > 0 else v


def read_json(path: Path) -> dict:
    """An unreadable file is set aside as *.bad rather than overwritten."""
    if not path.exists():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(data, dict):
            return data
    except (OSError, ValueError):
        pass
    try:
        path.replace(path.with_suffix(".bad"))
    except OSError:
        pass
    return {}


def write_json(path: Path, data: dict) -> None:
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data), encoding="utf-8")
    tmp.replace(path)
