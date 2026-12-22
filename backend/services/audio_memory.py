"""Prototype bank that keeps learning from confident audio results.

Each class has a running mean of its L2-normalised embeddings, plus the first one as an anchor. How far the
mean has moved from the anchor shows whether the calls assigned to a class are changing over time. The trained
model is only read, never updated.
"""
from __future__ import annotations

import threading
from datetime import datetime, timezone

import numpy as np

import config

from .safe import read_json, unit, write_json

FILE = config.DATA_DIR / "audio_prototypes.json"
LEARN_MIN_PROB = 0.80
MIN_STEP = 0.05        # a class with many calls can still follow a slow change
DRIFT_ALERT = 0.20
MATCH_MIN = 0.70

_lock = threading.RLock()


def _load() -> dict:
    return read_json(FILE)


def compare(vec: np.ndarray, space: str) -> dict:
    """Nearest learned prototypes, and a pseudo-label when one is close."""
    with _lock:
        bank = _load()
    rows = sorted(({"label": c["label"], "similarity": round(float(unit(c["centroid"]) @ vec), 3), "count": c["count"],
                    "drift": c["drift"]}
                   for c in bank.values() if c["space"] == space and len(c["centroid"]) == len(vec)),
                  key=lambda r: -r["similarity"])
    top = rows[0] if rows else None
    return {"nearest": rows[:3], "pseudo_label": top["label"] if top and top["similarity"] >= MATCH_MIN else None,
            "learned_classes": len(rows), "updated": False}


def learn(label: str, vec: np.ndarray, space: str) -> dict:
    """Move the class centroid towards a confident call and report how far it has drifted."""
    with _lock:
        bank = _load()
        key = f"{space}:{label}"
        c = bank.get(key)
        if c is None or len(c["centroid"]) != len(vec):
            c = {"label": label, "space": space, "anchor": vec.round(5).tolist(), "count": 0}
            centroid, moved = vec, 0.0
        else:
            old = unit(c["centroid"])
            step = max(MIN_STEP, 1 / (c["count"] + 1))
            centroid = unit((1 - step) * old + step * vec)
            moved = 1 - float(old @ centroid)
        drift = max(0.0, 1 - float(unit(c["anchor"]) @ centroid))
        c.update(centroid=centroid.round(5).tolist(), count=c["count"] + 1, last_step=round(max(0.0, moved), 4),
                 drift=round(drift, 4), updated_at=datetime.now(timezone.utc).isoformat(timespec="seconds"))
        bank[key] = c
        write_json(FILE, bank)
    return {"updated": True, "count": c["count"], "last_step": c["last_step"], "drift": c["drift"],
            "drift_alert": c["drift"] >= DRIFT_ALERT}


def clear() -> None:
    with _lock:
        FILE.unlink(missing_ok=True)
