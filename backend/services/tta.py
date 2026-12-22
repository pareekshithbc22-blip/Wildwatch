"""Test-time augmentation (TTA): the frozen model also looks at a few slightly changed copies of each upload.

The scores of all copies are averaged, sharpened or softened by a temperature that was fitted on labelled files, and
blended with how well the observation matches its class prototype. The result is a second confidence for the class
the model named. The name, the bucket and the raw confidence stay as they are, because averaging did not make the
model right more often in our tests. `python -m services.tta_eval` measures it and writes the temperature.
"""
from __future__ import annotations

from pathlib import Path
from typing import Optional

import numpy as np

import config

from . import ssl_adapter
from .safe import read_json

SHIFTS_S = (0.0, 0.5, -0.5)      # audio: the same clip, starting a little later or earlier
# On labelled recordings a larger part for the prototypes made the confidence less reliable, and this one about the same.
PROTOTYPE_WEIGHT = 0.05
MIN_PROTOTYPES = 5               # with fewer, any class that has a prototype looks like a strong match
CROP = 0.85                      # photo: the middle 85%, and both versions mirrored


def audio_logits(path: Path) -> np.ndarray:
    """(views, classes). Row 0 is what the model normally hears."""
    from .onnx_audio import SAMPLE_RATE, load_clip, onnx_audio, spectrogram
    y = load_clip(path)
    return np.stack([onnx_audio.logits_from(spectrogram(np.roll(y, -int(s * SAMPLE_RATE)))) for s in SHIFTS_S])


def image_logits(img) -> np.ndarray:
    """(views, classes). Row 0 is the photo as the model normally sees it."""
    from PIL import ImageOps

    from .onnx_image import onnx_image
    w, h = img.size
    x, y = int(w * (1 - CROP) / 2), int(h * (1 - CROP) / 2)
    centre = img.crop((x, y, x + int(w * CROP), y + int(h * CROP)))
    return onnx_image.logits([img, ImageOps.mirror(img), centre, ImageOps.mirror(centre)])


def softmax(z: np.ndarray, temperature: float = 1.0) -> np.ndarray:
    z = np.asarray(z, dtype=float) / temperature
    e = np.exp(z - z.max(axis=-1, keepdims=True))
    return e / e.sum(axis=-1, keepdims=True)


def named(probs: np.ndarray, names: list[Optional[str]]) -> dict[str, float]:
    """Columns that stand for the same animal are added up, as the raw prediction does."""
    out: dict[str, float] = {}
    for n, p in zip(names, probs):
        if n is not None:
            out[n] = out.get(n, 0.0) + float(p)
    return out


def blend(confidence: float, agreement: Optional[float], weight: float) -> float:
    return confidence if agreement is None else (1 - weight) * confidence + weight * agreement


def calibration() -> dict:
    """The fitted numbers and measured results, or neutral values when nothing was measured."""
    try:
        return read_json(config.TTA_CALIBRATION_PATH)
    except Exception:  # noqa: BLE001
        return {}


def _one(modality: str, logits: np.ndarray, pred: dict, ssl_row: dict) -> dict:
    from .onnx_audio import onnx_audio
    from .onnx_image import onnx_image
    names = (onnx_audio if modality == "audio" else onnx_image).class_names()
    fitted = calibration().get(modality) or {}
    t = float(fitted.get("temperature", 1.0))
    mean = logits.mean(axis=0)
    plain, scaled = named(softmax(mean), names), named(softmax(mean, t), names)
    tops = [max(p, key=p.get) for p in (named(softmax(z), names) for z in logits)]
    label, best = pred["top"], max(plain, key=plain.get)
    share = ssl_row.get("prototype_agreement") if ssl_row.get("prototypes", 0) >= MIN_PROTOTYPES else None
    return {"label": label, "raw_confidence": pred["top_prob"], "tta_confidence": round(plain.get(label, 0.0), 4),
            "tta_calibrated_confidence": round(blend(scaled.get(label, 0.0), share, PROTOTYPE_WEIGHT), 4),
            "tta_label": best, "same_label": best == label, "views": len(logits),
            "view_agreement": round(tops.count(label) / len(tops), 3), "temperature": t, "fitted": bool(fitted.get("fitted")),
            "prototype_agreement": share, "prototype_weight": 0.0 if share is None else PROTOTYPE_WEIGHT}


def run(preds: dict, media: dict, ssl: dict, primary: str) -> dict:
    """`media` holds the opened photo and the path of the recording. `ssl` is the adapter's score block."""
    out: dict = {"status": "ok", "modalities": {}, "raw_confidence": None, "tta_calibrated_confidence": None}
    for m, p in preds.items():
        if p.get("backend") != "onnx-local" or not p.get("top"):
            continue
        logits = audio_logits(media["audio"]) if m == "audio" else image_logits(media["image"])
        out["modalities"][m] = _one(m, logits, p, (ssl.get("modalities") or {}).get(m) or {})
    rows = out["modalities"]
    used = [rows[m] for m in (("image", "audio") if primary == "both" else (primary,)) if m in rows]
    if not used:
        return {**out, "status": "no_model"}
    for k in ("raw_confidence", "tta_calibrated_confidence"):      # two sources that agree add up, as in open_set.fuse
        out[k] = round(1 - float(np.prod([1 - r[k] for r in used])), 4)
    return out


def status() -> dict:
    return {"enabled": config.TTA_ENABLED, "audio_views": len(SHIFTS_S), "image_views": 4,
            "changes_bucket": False, "calibration": calibration()}
