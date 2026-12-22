"""Extra evidence measured on a recording around the trained model. The triage reads these measurements."""
from __future__ import annotations

from pathlib import Path
from typing import Optional

import librosa
import numpy as np
from scipy import ndimage

import config

from . import audio_processor as ap
from . import audio_memory
from .eco_prior import ecological_prior
from .model_labels import is_animal
from .onnx_audio import onnx_audio
from .safe import safe, unit

N_FFT, HOP = 1024, 512
FRAME_S = HOP / ap.SR
BANDS = [("low", 0, 1000), ("mid", 1000, 3000), ("high", 3000, 6000), ("very_high", 6000, 11025)]


def audio_embedding(path: Path, y: np.ndarray) -> tuple[np.ndarray, str]:
    if config.USE_ONNX_AUDIO and onnx_audio.available():
        try:
            z = onnx_audio.logits(path)
            return unit(z - z.mean()), "onnx-logits"
        except Exception:  # noqa: BLE001
            pass
    return unit(ap.feature_vector(y)), "mfcc"


def hpss_ratio(S: np.ndarray) -> dict:
    """Split into tonal, click-like and leftover energy. Whistles and engines are tonal, croaks and rustle are
    click-like, and rain and wind have no dominant part."""
    H, P = librosa.decompose.hpss(S, margin=1.5)
    total = float((S ** 2).sum())
    if total <= 1e-10:
        return {"harmonic_share": 0.0, "percussive_share": 0.0, "residual_share": 0.0, "ratio_db": None,
                "character": "silent"}
    h, p = float((H ** 2).sum()) / total, float((P ** 2).sum()) / total
    r = max(0.0, 1 - h - p)
    ratio = 10 * np.log10((h + 1e-6) / (p + 1e-6))
    character = "tonal" if h >= max(p, r) else "percussive" if p >= r else "mixed"
    return {"harmonic_share": round(h, 3), "percussive_share": round(p, 3), "residual_share": round(r, 3),
            "ratio_db": round(float(ratio), 1), "character": character}


def cadence(S: np.ndarray, freqs: np.ndarray) -> dict:
    """Bursts of energy above the background (over 200 Hz, so wind rumble does not count)."""
    env = ndimage.uniform_filter1d((S[freqs >= 200] ** 2).sum(axis=0), 3)
    empty = {"bursts": 0, "bursts_per_s": 0.0, "mean_burst_s": None, "mean_gap_s": None, "longest_gap_s": None,
             "regularity": None, "active_share": 0.0, "pattern": "none"}
    peak = float(env.max(initial=0.0))
    if peak <= 1e-9:
        return empty
    db = 10 * np.log10(env / peak + 1e-9)
    floor = float(np.percentile(db, 10))
    if -floor < 6:                       # hardly any difference between loud and quiet: one continuous sound
        return {**empty, "active_share": 1.0, "pattern": "continuous"}
    active = ndimage.binary_closing(np.pad(db > floor * 0.5, 2), iterations=2)[2:-2]  # bridge gaps under ~0.1 s
    labels, n = ndimage.label(active)
    runs = [(s[0].start, s[0].stop) for s in ndimage.find_objects(labels)]
    runs = [r for r in runs if r[1] - r[0] >= 2]
    if not runs:
        return empty
    starts = np.array([r[0] for r in runs]) * FRAME_S
    gaps = np.array([b[0] - a[1] for a, b in zip(runs, runs[1:])]) * FRAME_S
    ioi = np.diff(starts)
    regular = float(np.clip(1 - ioi.std() / (ioi.mean() + 1e-9), 0, 1)) if len(ioi) >= 2 else None
    share = float(active.mean())
    pattern = ("continuous" if share > 0.9 else "single" if len(runs) == 1
               else "regular" if regular is not None and regular >= 0.7 else "irregular")
    return {"bursts": len(runs), "bursts_per_s": round(len(runs) / (len(env) * FRAME_S), 2),
            "mean_burst_s": round(float(np.mean([b - a for a, b in runs])) * FRAME_S, 3),
            "mean_gap_s": round(float(gaps.mean()), 3) if len(gaps) else None,
            "longest_gap_s": round(float(gaps.max()), 3) if len(gaps) else None,
            "regularity": round(regular, 3) if regular is not None else None,
            "active_share": round(share, 3), "pattern": pattern}


def band_metrics(S: np.ndarray, freqs: np.ndarray) -> dict:
    """How quickly each band changes and how spread out its energy is. Two or more bands with their own calls
    at the same moment point to overlapping callers."""
    power = S ** 2
    total = float(power.sum())
    rows, busy = [], []
    for name, lo, hi in BANDS:
        P = power[(freqs >= lo) & (freqs < hi)]
        share = float(P.sum()) / total if total > 1e-10 else 0.0
        env = P.sum(axis=0)
        flux = entropy = 0.0
        on = np.zeros(P.shape[1], dtype=bool)
        if share > 0.001:
            N = P / (env.max() + 1e-12)
            flux = float(np.maximum(np.diff(N, axis=1), 0).sum(axis=0).mean()) if N.shape[1] > 1 else 0.0
            p = P.sum(axis=1) / P.sum()
            entropy = float(-(p * np.log(p + 1e-12)).sum() / np.log(len(p)))
            if share > 0.05:
                on = env > max(4 * float(np.percentile(env, 20)), 0.05 * float(env.max()))
        busy.append(on)
        rows.append({"band": name, "lo": lo, "hi": hi, "energy_share": round(share, 3), "flux": round(flux, 3),
                     "entropy": round(entropy, 3), "active_share": round(float(on.mean()), 3)})
    together = float((np.sum(busy, axis=0) >= 2).mean())
    spectrum = power.sum(axis=1)
    q = spectrum / (spectrum.sum() + 1e-12)
    overall = float(-(q * np.log(q + 1e-12)).sum() / np.log(len(q))) if total > 1e-10 else 0.0
    return {"spectral_entropy": round(overall, 3), "bands": rows, "simultaneous_share": round(together, 3), "overlapping_calls": together >= 0.15}


def enrich_audio(path: Path, y: np.ndarray, analysis: dict, pred: dict, md: dict) -> tuple[dict, Optional[dict]]:
    """Returns (evidence for the record, embedding for the novelty memory and the prototype bank)."""
    spec = safe(lambda: {"S": np.abs(librosa.stft(y, n_fft=N_FFT, hop_length=HOP)) / N_FFT})
    freqs = librosa.fft_frequencies(sr=ap.SR, n_fft=N_FFT)
    on_spec = lambda f: safe(lambda: f(spec["S"])) if spec["ok"] else spec  # noqa: E731
    emb = safe(lambda: dict(zip(("vec", "space"), audio_embedding(path, y))))
    out = {
        "hpss": on_spec(hpss_ratio),
        "cadence": on_spec(lambda S: cadence(S, freqs)),
        "band_metrics": on_spec(lambda S: band_metrics(S, freqs)),
        "prototype_memory": safe(lambda: audio_memory.compare(emb["vec"], emb["space"])) if emb["ok"] else emb,
        "ecological_fit": safe(lambda: ecological_prior(pred.get("top"), md, analysis.get("dominant_hz"))),
    }
    novelty = {"modality": "audio", "space": emb["space"], "vec": emb["vec"]} if emb["ok"] else None
    return out, novelty


def should_learn(rec: dict, pred: dict) -> bool:
    """Only a confident, uncontested animal call may move a prototype."""
    return (rec["bucket"] == "known" and not rec["conflict"] and rec["label"] == pred.get("top")
            and is_animal(rec["label"]) and pred.get("top_prob", 0) >= audio_memory.LEARN_MIN_PROB)
