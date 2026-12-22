"""Measure test-time augmentation on labelled files, and fit its temperature.

    python -m services.tta_eval --audio-dir ESC-50/audio --csv ESC-50/meta/esc50.csv --fold 5

The CSV needs the columns `filename` and `category` (a name from audio_labels.json). `fold` picks the rows and
`src_file` keeps clips cut from one recording together. Use only files the model was not trained on. Every reported
number comes from files that were not used to fit it: half the recordings fit, the other half measure, both ways
round, repeated with new halves. The temperature that is saved is then fitted on all files.
"""
from __future__ import annotations

import argparse
import csv
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

import config

from . import ssl_adapter, tta
from .onnx_audio import LABEL_ALIASES, onnx_audio
from .safe import read_json, write_json

TEMPERATURES = np.arange(0.5, 3.01, 0.05)
REPEATS = 5


def ece(conf: np.ndarray, right: np.ndarray, bins: int = 10) -> float:
    """Expected calibration error: the gap between stated confidence and how often it is right."""
    b = np.clip((conf * bins).astype(int), 0, bins - 1)
    return float(sum(abs(conf[b == k].mean() - right[b == k].mean()) * (b == k).mean() for k in np.unique(b)))


def measure(conf: np.ndarray, right: np.ndarray) -> dict:
    return {"mean_confidence": float(conf.mean()), "ece": ece(conf, right), "brier": float(((conf - right) ** 2).mean())}


def _nll(z: np.ndarray, y: np.ndarray, t: float) -> float:
    return -float(np.log(tta.softmax(z, t)[np.arange(len(y)), y] + 1e-12).mean())


def _confidence(z: np.ndarray, label: np.ndarray, t: float) -> np.ndarray:
    return tta.softmax(z, t)[np.arange(len(label)), label]


def evaluate(views: np.ndarray, noisy: np.ndarray, y: np.ndarray, groups: np.ndarray) -> dict:
    """views: (n, tta views, classes) logits. noisy: (n, 1 + ssl views, classes) unit rows for the adapter."""
    raw, mean = views[:, 0], views.mean(axis=1)
    named, averaged = raw.argmax(axis=1), mean.argmax(axis=1)
    right = (named == y).astype(float)
    names = [str(i) for i in range(raw.shape[1])]
    rows: dict[str, list[dict]] = {"raw": [], "raw_temperature": [], "tta": [], "tta_temperature": [], "tta_calibrated": []}
    for r in range(REPEATS):
        g = np.random.default_rng(r).permutation(np.unique(groups))
        half = np.isin(groups, g[:len(g) // 2])
        for fit, test in ((half, ~half), (~half, half)):
            t_raw, t = (min(TEMPERATURES, key=lambda t: _nll(z[fit], y[fit], t)) for z in (raw, mean))
            (W1, W2), _ = ssl_adapter.fit_space(noisy[fit, 0], noisy[fit, 1:], ssl_adapter.ORIGINAL_EPS["audio"], seed=r)
            Z = ssl_adapter._forward(noisy[:, 0], W1, W2)[2]

            def shares(train: np.ndarray, rows_: np.ndarray) -> list:
                bank = ssl_adapter.build_prototypes(Z[train], [names[j] for j in named[train]])
                return [ssl_adapter.agreement(Z[i], names[named[i]], bank) for i in rows_]

            test_i = np.flatnonzero(test)
            base = _confidence(mean[test_i], named[test_i], t)
            blended = np.array([tta.blend(c, a, tta.PROTOTYPE_WEIGHT) for c, a in zip(base, shares(fit, test_i))])
            for key, conf in (("raw", _confidence(raw[test_i], named[test_i], 1.0)),
                              ("raw_temperature", _confidence(raw[test_i], named[test_i], t_raw)),
                              ("tta", _confidence(mean[test_i], named[test_i], 1.0)),
                              ("tta_temperature", base), ("tta_calibrated", blended)):
                rows[key].append(measure(conf, right[test_i]))
    result = {k: {m: round(float(np.mean([x[m] for x in v])), 4) for m in v[0]} for k, v in rows.items()}
    return {"files": len(y), "accuracy_raw": round(float(right.mean()), 4), "accuracy_tta": round(float((averaged == y).mean()), 4),
            "tta_fixed": int(((averaged == y) & (named != y)).sum()), "tta_broke": int(((averaged != y) & (named == y)).sum()),
            "held_out": result, "temperature": round(float(min(TEMPERATURES, key=lambda t: _nll(mean, y, t))), 3)}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--audio-dir", type=Path, required=True)
    p.add_argument("--csv", type=Path, required=True)
    p.add_argument("--fold")
    p.add_argument("--dry-run", action="store_true", help="print the results without saving them")
    a = p.parse_args()
    with open(a.csv, encoding="utf-8", newline="") as f:
        items = [r for r in csv.DictReader(f) if a.fold is None or r.get("fold") == a.fold]
    names = onnx_audio.class_names()
    items = [(a.audio_dir / r["filename"], names.index(LABEL_ALIASES.get(r["category"], r["category"])),
              r.get("src_file") or r["filename"]) for r in items if LABEL_ALIASES.get(r["category"], r["category"]) in names]
    print(f"Running the model on {len(items)} files ...", flush=True)
    views = np.stack([tta.audio_logits(path) for path, _, _ in items])
    noisy = np.stack([ssl_adapter._audio_views(path, ssl_adapter.VIEWS) for path, _, _ in items])
    out = evaluate(views, noisy, np.array([y for _, y, _ in items]), np.array([g for _, _, g in items]))
    out.update(fitted=True, measured_at=datetime.now(timezone.utc).isoformat(timespec="seconds"),
               source=a.csv.name + (f", fold {a.fold}" if a.fold else ""))
    print(json.dumps(out, indent=2))
    if not a.dry_run:
        write_json(config.TTA_CALIBRATION_PATH, {**read_json(config.TTA_CALIBRATION_PATH), "audio": out})


if __name__ == "__main__":
    main()
