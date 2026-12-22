"""Extra evidence measured on an image around the trained model. The triage reads these measurements."""
from __future__ import annotations

from typing import Optional

import numpy as np
from PIL import Image
from scipy import ndimage

import config

from . import image_processor as ip
from .chroma_store import store
from .eco_prior import ecological_prior
from .ecology import SPECIES, co_occurrence
from .onnx_image import onnx_image
from .safe import safe, unit


def _views(img: Image.Image) -> list[Image.Image]:
    """The full frame, its centre (middle 60%), and the frame with that centre painted out."""
    w, h = img.size
    box = (int(w * 0.2), int(h * 0.2), int(w * 0.8), int(h * 0.8))
    arr = np.asarray(img).copy()
    arr[box[1]:box[3], box[0]:box[2]] = arr.reshape(-1, 3).mean(axis=0)
    return [img, img.crop(box), Image.fromarray(arr)]


def view_embeddings(img: Image.Image) -> tuple[np.ndarray, str]:
    """One L2-normalised row per view. The class scores of the trained model describe an unfamiliar animal by
    what it resembles; colour and texture are the fallback when the model cannot run."""
    views = _views(img)
    if config.USE_ONNX_IMAGE and onnx_image.available():
        try:
            z = onnx_image.logits(views)
            return np.stack([unit(v - v.mean()) for v in z]), "onnx-logits"
        except Exception:  # noqa: BLE001
            pass
    return np.stack([unit(ip.feature_vector(v)) for v in views]), "colour-texture"


def embed_frame(img: Image.Image) -> np.ndarray:
    """The embedding `enrich_image` stores: the full frame and its centre together. Needs the trained model."""
    z = onnx_image.logits(_views(img)[:2])
    return unit(unit(z[0] - z[0].mean()) + unit(z[1] - z[1].mean()))


def crop_consistency(emb: np.ndarray, space: str) -> dict:
    centre, border = float(emb[0] @ emb[1]), float(emb[0] @ emb[2])
    flags = []
    if space == "onnx-logits":  # colour and texture are too alike between crops for these cut-offs
        if border > centre + 0.15 and border > 0.5:
            flags.append("framing_bias")   # the background alone explains the result better than the subject
        if centre < 0.35:
            flags.append("occluded_or_off_centre")
    return {"centre_similarity": round(centre, 3), "border_similarity": round(border, 3),
            "consistent": not flags, "flags": flags, "method": space}


def colour_summary(img: Image.Image) -> dict:
    """Histograms that do not move when the light gets brighter, dimmer or tinted, plus an exposure flag."""
    small = np.asarray(img.resize((160, 160)), dtype=np.float32) / 255
    grey = small.mean(axis=2)
    balanced = small / (small.reshape(-1, 3).mean(axis=0) + 1e-6)      # grey-world: removes the colour cast
    lit = grey > 0.04                                                   # chromaticity is noise in black pixels
    chroma = (balanced / (balanced.sum(axis=2, keepdims=True) + 1e-6))[lit]
    hist = np.zeros((4, 4))
    if len(chroma):
        hist, _, _ = np.histogram2d(chroma[:, 0], chroma[:, 1], bins=4, range=[[0.1, 0.6], [0.1, 0.6]])
    p5, p50, p95 = (float(v) for v in np.percentile(grey, [5, 50, 95]))
    dark, bright = float((grey < 0.04).mean()), float((grey > 0.96).mean())
    exposure = "under" if p50 < 0.12 or dark > 0.5 else "over" if p50 > 0.88 or bright > 0.4 else "ok"
    contrast = p95 - p5
    return {"chroma_hist": (hist / max(1.0, hist.sum())).round(4).ravel().tolist(), "exposure": exposure,
            "contrast": round(contrast, 3), "low_contrast": contrast < 0.2, "median_brightness": round(p50, 3),
            "clipped_dark": round(dark, 3), "clipped_bright": round(bright, 3)}


def sharpness(img: Image.Image, bbox: Optional[list[float]]) -> dict:
    """Edge energy and blur. Movement smears detail along one direction and leaves it crisp across, while poor
    focus softens every direction."""
    def measure(im: Image.Image) -> dict:
        g = ndimage.gaussian_filter(np.asarray(im.convert("L").resize((384, 384)), dtype=np.float32) / 255, 1.0)
        gy, gx = np.gradient(g)
        gxy, gxx = np.gradient(gx)
        gyy = np.gradient(gy, axis=0)
        detail = {}
        for deg in range(0, 180, 15):                  # how much fine detail survives along each direction
            c, s = np.cos(np.radians(deg)), np.sin(np.radians(deg))
            detail[deg] = float((gxx * c * c + 2 * gxy * c * s + gyy * s * s).var() * 1e4)
        smear = min(detail, key=lambda d: detail[d] / (detail[(d + 90) % 180] + 1e-9))
        across = detail[(smear + 90) % 180]
        return {"sharpness": float(np.clip((ndimage.laplace(g).var() * 1e4 - 1.0) / 3.5, 0, 1)),
                "energy": float((gx * gx + gy * gy).mean()), "ratio": detail[smear] / (across + 1e-9),
                "across": across, "angle": smear}

    m = measure(img)
    # Below 0.07 there is no crisp direction left, so the blur is focus rather than movement.
    motion = float(np.clip(1 - m["ratio"] / 0.3, 0, 1)) if m["across"] > 0.07 else 0.0
    out = {"sharpness": round(m["sharpness"], 3), "edge_energy": round(m["energy"], 5), "motion_blur": round(motion, 3),
           "blur_angle_deg": m["angle"] if motion >= 0.35 else None, "subject_sharpness": None}
    if bbox:
        w, h = img.size
        x, y, bw, bh = bbox
        crop = img.crop((int(x * w), int(y * h), int((x + bw) * w), int((y + bh) * h)))
        if min(crop.size) >= 48:
            out["subject_sharpness"] = round(measure(crop)["sharpness"], 3)
    return out


def ecological_fit(pred: dict, md: dict, audio_pred: Optional[dict]) -> dict:
    """Weigh how much the image looks like each species against how well the place and time suit it."""
    label = pred.get("top")
    prior = ecological_prior(label, md)
    protos = store.nearest_prototypes(pred["embedding"], k=5) if label in SPECIES else []
    visual = next((p["similarity"] for p in protos if p["label"] == label), None)
    if visual is None:
        visual = float(pred.get("top_prob") or 0.0)
    visual = float(np.clip(visual, 0, 1))
    best = None
    for p in protos:
        q = ecological_prior(p["label"], md)
        if q["score"] is not None and p["similarity"] > 0:
            s = float(np.sqrt(p["similarity"] * q["score"]))
            if best is None or s > best["score"]:
                best = {"label": p["label"], "score": round(s, 3)}
    score = None if prior["score"] is None else round(float(np.sqrt(visual * prior["score"])), 3)
    out = {"score": score, "visual": round(visual, 3), "prior": prior,
           "better_alternative": best if best and score is not None and best["label"] != label
           and best["score"] > score else None, "audio_agreement": None}
    if audio_pred and audio_pred.get("top"):
        other = audio_pred["top"]
        out["audio_agreement"] = "same" if other == label else (co_occurrence(label, other) or "different")
    return out


def enrich_image(img: Image.Image, pred: dict, md: dict, audio_pred: Optional[dict] = None) -> tuple[dict, Optional[dict]]:
    """Returns (evidence for the record, embedding for the novelty memory)."""
    views = safe(lambda: dict(zip(("emb", "space"), view_embeddings(img))))
    novelty = None
    if views.get("ok"):
        emb, space = views["emb"], views["space"]
        crops = safe(lambda: crop_consistency(emb, space))
        novelty = {"modality": "image", "space": space, "vec": unit(emb[0] + emb[1])}
    else:
        crops = views
    return {
        "crop_consistency": crops,
        "colour": safe(lambda: colour_summary(img)),
        "sharpness": safe(lambda: sharpness(img, pred.get("bbox"))),
        "ecological_fit": safe(lambda: ecological_fit(pred, md, audio_pred)),
    }, novelty
