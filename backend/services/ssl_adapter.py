"""Lightweight self-supervised adapter on top of the frozen ONNX embeddings.

A small residual network (one hidden layer) learns, without any labels, to map disturbed views of an observation
back to the undisturbed one (denoising) while keeping different observations apart (contrastive). Each class the
frozen model names on its own gets a prototype, a moving average (EMA) of the embeddings, and a disturbed view must
point to the same prototypes as the original (consistency). It trains on 45 to 50% of the stored observations in
seconds on a CPU, topped up with synthetic views while there are few. After training the prototypes keep following
new observations by EMA.
Only its own file is written: the ONNX models are read, never changed.

Train it from the Settings page, with POST /api/ssl/train, or from the backend folder:

    python -m services.ssl_adapter
"""
from __future__ import annotations

import json
import threading
import time
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

import numpy as np

import config

from .model_labels import is_animal
from .safe import read_json, unit, write_json

FILE = config.SSL_ADAPTER_PATH
MEMORY = config.DATA_DIR / "ssl_memory.json"
PROTOTYPES = config.DATA_DIR / "ssl_prototypes.json"     # start from the trained ones, then follow new observations
MAX_MEMORY = 500
HIDDEN, STEPS, BATCH = 64, 600, 64
LEARNING_RATE, WEIGHT_DECAY, TEMPERATURE = 3e-3, 1e-3, 0.1
DENOISE_WEIGHT = 5.0       # mostly a denoiser: a stronger contrastive pull broke up real clusters in tests
CONSISTENCY_WEIGHT = 0.5
PROTOTYPE_TEMPERATURE = 0.1
EMA = 0.9
EMA_MIN_CONSISTENCY = 0.80 # an observation whose embedding moves more than this under small changes teaches nothing
TRAIN_SHARE = 0.5          # rounded down, so 45 to 50% from ten observations on
MIN_REAL = 64              # below this many real training observations, synthetic ones fill up to TARGET
TARGET = 256
VIEWS = 4
MAX_REAL = 200             # keeps training short: each real observation is run through its model VIEWS + 1 times
JUDGE_MIN = 20             # held-out real observations needed before the check says anything about real data
ORIGINAL_EPS = {"image": 0.40, "audio": 0.30}   # same grouping distances as novelty_memory.EPS
SPACE = "onnx-logits"
# The adapter's part in the grouping. In tests on labelled recordings a larger part grouped worse than the
# original embeddings, and this one about the same.
CLUSTER_WEIGHT = 0.25

_lock = threading.RLock()
_training = threading.Lock()
_loaded: dict = {"mtime": None, "nets": {}, "meta": {}}


# ------------------------------------------------------------------ network
def _norm(X: np.ndarray) -> np.ndarray:
    return X / (np.linalg.norm(X, axis=-1, keepdims=True) + 1e-12)


def _forward(X: np.ndarray, W1: np.ndarray, W2: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    H = np.tanh(X @ W1)
    Y = X + H @ W2
    n = np.linalg.norm(Y, axis=1, keepdims=True) + 1e-12
    return H, n, Y / n


def _soft(X: np.ndarray, protos: np.ndarray) -> np.ndarray:
    """How strongly each row points to each prototype. Rows sum to 1."""
    s = X @ protos.T / PROTOTYPE_TEMPERATURE
    e = np.exp(s - s.max(axis=1, keepdims=True))
    return e / e.sum(axis=1, keepdims=True)


def _ema(old: Optional[np.ndarray], new: np.ndarray) -> np.ndarray:
    return unit(new) if old is None else unit(EMA * old + (1 - EMA) * unit(new))


def _fit(A: np.ndarray, V: np.ndarray, seed: int = 0) -> tuple[np.ndarray, np.ndarray, list[float]]:
    """A: (n, d) clean embeddings. V: (n, k, d) disturbed views of the same rows."""
    pseudo = A.argmax(axis=1)            # the class the frozen model itself puts first
    protos: dict[int, np.ndarray] = {}
    rng = np.random.default_rng(seed)
    n, d = A.shape
    P = [rng.normal(size=(d, HIDDEN)) / np.sqrt(d), rng.normal(size=(HIDDEN, d)) * 0.01]
    M, S = [np.zeros_like(p) for p in P], [np.zeros_like(p) for p in P]
    losses = []
    for t in range(1, STEPS + 1):
        i = rng.choice(n, min(BATCH, n), replace=False)
        m = len(i)
        clean = A[i]
        noisy = V[i, rng.integers(V.shape[1], size=m)] + rng.normal(size=clean.shape) * 0.03
        (Ha, na, za), (Hb, nb, zb) = _forward(noisy, *P), _forward(clean, *P)
        s = za @ zb.T / TEMPERATURE
        rows = np.exp(s - s.max(axis=1, keepdims=True))
        cols = np.exp(s - s.max(axis=0, keepdims=True))
        rows, cols = rows / rows.sum(axis=1, keepdims=True), cols / cols.sum(axis=0, keepdims=True)
        diag = np.arange(m)
        contrastive = -0.5 * float(np.log(rows[diag, diag] + 1e-12).mean() + np.log(cols[diag, diag] + 1e-12).mean())
        denoise = float(((za - clean) ** 2).sum(axis=1).mean() + ((zb - clean) ** 2).sum(axis=1).mean())
        for c in np.unique(pseudo[i]):
            protos[c] = _ema(protos.get(c), zb[pseudo[i] == c].mean(axis=0))
        T = np.stack(list(protos.values()))
        target, guess = _soft(zb, T), _soft(za, T)      # the undisturbed row is the teacher, so it gets no gradient
        consistency = -float((target * np.log(guess + 1e-12)).sum(axis=1).mean())
        losses.append(contrastive + DENOISE_WEIGHT * denoise + CONSISTENCY_WEIGHT * consistency)
        g = ((rows - np.eye(m)) + (cols - np.eye(m))) / (2 * m * TEMPERATURE)
        ga = (g @ zb + DENOISE_WEIGHT * 2 * (za - clean) / m
              + CONSISTENCY_WEIGHT * (guess - target) @ T / (PROTOTYPE_TEMPERATURE * m))
        gb = g.T @ za + DENOISE_WEIGHT * 2 * (zb - clean) / m
        G = [WEIGHT_DECAY * p for p in P]
        for X, H, nn, z, gz in ((noisy, Ha, na, za, ga), (clean, Hb, nb, zb, gb)):
            gy = (gz - (gz * z).sum(axis=1, keepdims=True) * z) / nn      # through the normalisation
            G[1] = G[1] + H.T @ gy
            G[0] = G[0] + X.T @ ((gy @ P[1].T) * (1 - H * H))
        for j in range(2):                                                # Adam
            M[j] = 0.9 * M[j] + 0.1 * G[j]
            S[j] = 0.999 * S[j] + 0.001 * G[j] ** 2
            P[j] = P[j] - LEARNING_RATE * (M[j] / (1 - 0.9 ** t)) / (np.sqrt(S[j] / (1 - 0.999 ** t)) + 1e-8)
    return P[0], P[1], losses


# -------------------------------------------------------------------- views
def _audio_views(path: Path, k: int, seed: int = 0) -> np.ndarray:
    """The recording shifted in time, at another volume, with added noise. Row 0 is the original."""
    from .onnx_audio import load_clip, onnx_audio, spectrogram
    y = load_clip(path)
    rng = np.random.default_rng(seed)
    rms = float(np.sqrt((y ** 2).mean())) + 1e-9
    clips = [y] + [np.roll(y, int(rng.integers(len(y)))) * rng.uniform(0.5, 1.4)
                   + rng.normal(size=len(y)) * rms * rng.uniform(0.03, 0.25) for _ in range(k)]
    z = np.stack([onnx_audio.logits_from(spectrogram(c)) for c in clips])
    return _norm(z - z.mean(axis=1, keepdims=True))


def _image_views(img, k: int, seed: int = 0) -> np.ndarray:
    """The photo mirrored, cropped, brightened or blurred. Each view is embedded like the original."""
    from PIL import Image, ImageEnhance, ImageFilter, ImageOps

    from .image_enrichers import embed_frame
    rng = np.random.default_rng(seed)
    out = [embed_frame(img)]
    for i in range(k):
        w, h = img.size
        s = rng.uniform(0.82, 0.98)
        x, y = rng.uniform(0, 1 - s) * w, rng.uniform(0, 1 - s) * h
        v = img.crop((int(x), int(y), int(x + s * w), int(y + s * h)))
        v.thumbnail((768, 768), Image.BILINEAR)
        v = ImageEnhance.Brightness(ImageOps.mirror(v) if i % 2 == 0 else v).enhance(rng.uniform(0.75, 1.25))
        out.append(embed_frame(v.filter(ImageFilter.GaussianBlur(rng.uniform(0, 1.5)))))
    return np.stack(out)


def _views_for(rec: dict, modality: str, k: int) -> Optional[np.ndarray]:
    url = (rec.get("media") or {}).get(modality)
    path = config.MEDIA_DIR / Path(url).name if url and not rec.get("synth") else None
    if path is None or not path.exists():
        return None
    if modality == "audio":
        return _audio_views(path, k)
    from .image_processor import load_image
    return _image_views(load_image(path), k)


def _synthetic(n: int, d: int, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """Made-up class-score patterns (one to three classes stand out) and noisy copies of each."""
    A = rng.normal(size=(n, d)) * 0.35
    for row in A:
        c = rng.choice(d, int(rng.integers(1, 4)), replace=False)
        row[c] += rng.uniform(1.5, 6, len(c))
    A = _norm(A - A.mean(axis=1, keepdims=True))
    return A, _norm(A[:, None] + rng.normal(size=(n, VIEWS, d)) * 0.05)


# ------------------------------------------------------------------- memory
def remember(oid: str, items: list[dict]) -> None:
    """Keep the embedding of every observation with an animal, whatever its bucket."""
    if not items:
        return
    with _lock:
        mem = read_json(MEMORY)
        mem.pop(oid, None)
        mem[oid] = [{"modality": i["modality"], "space": i["space"], "vec": unit(i["vec"]).round(4).tolist()} for i in items]
        for old in list(mem)[:max(0, len(mem) - MAX_MEMORY)]:
            del mem[old]
        write_json(MEMORY, mem)


def clear() -> None:
    with _lock:
        MEMORY.unlink(missing_ok=True)
        PROTOTYPES.unlink(missing_ok=True)


# ----------------------------------------------------------------- training
def _check(net: tuple, A: np.ndarray, V: np.ndarray) -> dict:
    """Without labels: does a disturbed view still find its own observation, and how close does it stay?"""
    out = {}
    for name, f in (("original", lambda X: X), ("adapted", lambda X: _forward(X, *net)[2])):
        Z = f(A)
        W = np.stack([f(V[:, j]) for j in range(V.shape[1])], axis=1)
        sims = np.einsum("nkd,md->nkm", W, Z)
        hit = sims.argmax(axis=2) == np.arange(len(A))[:, None]
        out[name] = {"view_match": round(float(hit.mean()), 4),
                     "view_similarity": round(float(np.einsum("nkd,nd->nk", W, Z).mean()), 4)}
    return out


def _matched_eps(A: np.ndarray, Z: np.ndarray, eps: float) -> float:
    """The grouping distance that links the same share of pairs after the adapter as `eps` did before it."""
    iu = np.triu_indices(len(A), 1)
    before, after = (1 - A @ A.T)[iu], (1 - Z @ Z.T)[iu]
    return float(np.quantile(after, (before <= eps).mean()))


def fit_space(real: np.ndarray, views: np.ndarray, eps: float, seed: int = 0) -> tuple[tuple, dict]:
    """Train on half of the real rows. `real` is (n, d), `views` is (n, VIEWS, d)."""
    rng = np.random.default_rng(seed)
    n, d = real.shape
    order = rng.permutation(n)
    k = int(n * TRAIN_SHARE)
    tr, held = order[:k], order[k:]
    n_syn = TARGET - k if k < MIN_REAL else 0
    A, V = real[tr], views[tr]
    if n_syn:
        sA, sV = _synthetic(n_syn, d, rng)
        A, V = np.concatenate([A, sA]), np.concatenate([V, sV])
    W1, W2, losses = _fit(A, V, seed)
    net = (W1, W2)
    judged = len(held) >= JUDGE_MIN
    hA, hV = real[held], views[held]
    if not judged:
        sA, sV = _synthetic(128, d, rng)
        hA, hV = np.concatenate([hA, sA]), np.concatenate([hV, sV])
    check = _check(net, hA, hV)
    o, a = check["original"], check["adapted"]
    active = a["view_match"] >= o["view_match"] - 0.005 and a["view_similarity"] >= o["view_similarity"] - 0.005
    return net, {"dim": d, "real_available": n, "real_used": k, "real_held_out": len(held),
                 "train_share": round(k / n, 3),
                 "real_views": k * views.shape[1], "synthetic_used": n_syn, "synthetic_views": n_syn * VIEWS,
                 "steps": STEPS, "loss_first": round(float(np.mean(losses[:20])), 4),
                 "loss_last": round(float(np.mean(losses[-20:])), 4), "check": check,
                 "check_on": "held-out observations" if judged else "mostly synthetic views",
                 "enough_real_data": judged, "active": active,
                 # Measured on rows the network did not train on: it spreads its own training rows further apart.
                 "eps": round(_matched_eps(hA, _forward(hA, *net)[2], eps), 4)}


def _class_names(modality: str) -> list[Optional[str]]:
    from .onnx_audio import onnx_audio
    from .onnx_image import onnx_image
    return (onnx_audio if modality == "audio" else onnx_image).class_names()


def build_prototypes(Z: np.ndarray, labels: list[Optional[str]], bank: Optional[dict] = None) -> dict:
    """One pass of EMA over adapted rows. Returns {label: {"vec", "count"}}."""
    bank = {k: dict(v) for k, v in (bank or {}).items()}
    for z, label in zip(Z, labels):
        if label is None:
            continue
        old = bank.get(label)
        bank[label] = {"vec": _ema(np.asarray(old["vec"]) if old else None, z).round(5).tolist(),
                       "count": (old["count"] if old else 0) + 1}
    return bank


def agreement(z: np.ndarray, label: Optional[str], bank: dict) -> Optional[float]:
    """0 to 1: how much of the row's pull towards the prototypes goes to `label`. None when there is no prototype
    of that class, or nothing to compare it with."""
    if label not in bank or len(bank) < 2:
        return None
    names = list(bank)
    return float(_soft(np.atleast_2d(z), np.asarray([bank[k]["vec"] for k in names], dtype=float))[0][names.index(label)])


def _collect(recs: list[dict]) -> dict[str, list[np.ndarray]]:
    """Original plus views for each distinct stored observation that holds an animal."""
    from .novelty_memory import _modalities
    found: dict[str, list[np.ndarray]] = defaultdict(list)
    for r in sorted(recs, key=lambda r: r["created_at"], reverse=True):
        if r["bucket"] == "noise":
            continue
        for m in _modalities(r):
            if len(found[m]) >= MAX_REAL:
                continue
            try:
                v = _views_for(r, m, VIEWS)
            except Exception:  # noqa: BLE001  (an unreadable file, or the model cannot run)
                v = None
            # The same file uploaded twice is one observation here.
            if v is not None and not any(float(v[0] @ o[0]) > 0.9999 for o in found[m]):
                found[m].append(v)
    return found


def train(recs: list[dict]) -> dict:
    if not _training.acquire(blocking=False):
        return {**status(), "message": "Training is already running"}
    try:
        t0 = time.perf_counter()
        arrays, meta, protos = {}, {}, {}
        for m, rows in _collect(recs).items():
            if not rows:
                continue
            X = np.stack(rows)
            (W1, W2), info = fit_space(X[:, 0], X[:, 1:], ORIGINAL_EPS[m])
            names = [n if is_animal(n) else None for n in _class_names(m)]
            protos[m] = build_prototypes(_forward(X[::-1, 0], W1, W2)[2], [names[j] for j in X[::-1, 0].argmax(axis=1)])
            info["prototypes"] = len(protos[m])
            arrays[f"{m}_W1"], arrays[f"{m}_W2"] = W1.astype(np.float32), W2.astype(np.float32)
            meta[m] = info
        if not meta:
            return {**status(), "training": False, "message": "No stored photo or recording of an animal to train on yet"}
        info = {"version": 1, "trained_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                "seconds": round(time.perf_counter() - t0, 1), "spaces": meta, "prototypes": protos}
        FILE.parent.mkdir(parents=True, exist_ok=True)
        tmp = FILE.with_suffix(".tmp.npz")
        np.savez_compressed(tmp, meta=json.dumps(info), **arrays)
        with _lock:
            tmp.replace(FILE)
            PROTOTYPES.unlink(missing_ok=True)      # they belong to the previous weights
        message = f"Trained in {info['seconds']} s"
    finally:
        _training.release()
    return {**status(), "message": message}


# ---------------------------------------------------------------------- use
def _load() -> dict:
    with _lock:
        mtime = FILE.stat().st_mtime_ns if FILE.exists() else None
        if mtime != _loaded["mtime"]:
            nets, meta = {}, {}
            if mtime is not None:
                try:
                    with np.load(FILE, allow_pickle=False) as z:
                        meta = json.loads(str(z["meta"]))
                        nets = {m: (z[f"{m}_W1"].astype(float), z[f"{m}_W2"].astype(float)) for m in meta["spaces"]}
                except Exception as e:  # noqa: BLE001
                    nets, meta = {}, {"error": f"The adapter file could not be read: {type(e).__name__}"}
            _loaded.update(mtime=mtime, nets=nets, meta=meta)
        return dict(_loaded)


def transform(X: np.ndarray, modality: str, space: str) -> Optional[np.ndarray]:
    """Adapted, L2-normalised rows, or None when no adapter fits these embeddings."""
    net = _load()["nets"].get(modality)
    X = np.atleast_2d(np.asarray(X, dtype=float))
    if net is None or space != SPACE or X.shape[1] != net[0].shape[0]:
        return None
    return _forward(X, *net)[2]


def for_clusters(X: np.ndarray, modality: str, space: str) -> Optional[tuple[np.ndarray, float]]:
    """Original and adapted rows joined, with the grouping distance for them, or None to use the original alone.
    The dot product of two joined rows is the weighted mean of both similarities."""
    info = (_load()["meta"].get("spaces") or {}).get(modality)
    if not info or not info["active"]:
        return None
    Z = transform(X, modality, space)
    if Z is None:
        return None
    w = CLUSTER_WEIGHT
    return (np.concatenate([np.sqrt(1 - w) * _norm(np.asarray(X, dtype=float)), np.sqrt(w) * Z], axis=1),
            (1 - w) * ORIGINAL_EPS[modality] + w * info["eps"])


def _prototypes() -> dict:
    """{modality: {label: {"vec", "count"}}}: the running prototypes if they belong to these weights, else the trained ones."""
    meta = _load()["meta"]
    with _lock:
        live = read_json(PROTOTYPES)
    if live.get("trained_at") == meta.get("trained_at") and live.get("spaces"):
        return live["spaces"]
    return meta.get("prototypes") or {}


def observe(found: list[dict], scores: dict, labels: dict[str, Optional[str]]) -> dict:
    """Let one new observation move the prototype of the class the frozen model names. No reviewer label is used."""
    moved = []
    with _lock:
        spaces = {m: dict(b) for m, b in _prototypes().items()}
        for i in found:
            m, s = i["modality"], (scores.get("modalities") or {}).get(i["modality"])
            z = transform(i["vec"], m, i["space"])
            if z is None or not s or s["ssl_consistency_score"] < EMA_MIN_CONSISTENCY or not labels.get(m):
                continue
            spaces[m] = build_prototypes(z, [labels[m]], spaces.get(m))
            moved.append(m)
        if moved:
            write_json(PROTOTYPES, {"trained_at": _load()["meta"].get("trained_at"), "spaces": spaces})
    return {"updated": moved}


def _references(modality: str, space: str, exclude: str, known_ids: set[str]) -> np.ndarray:
    """Embeddings of what the system already knows: Known observations and the learned sound prototypes."""
    from . import audio_memory
    with _lock:
        mem = read_json(MEMORY)
    rows = [i["vec"] for oid, items in mem.items() if oid != exclude and oid in known_ids
            for i in items if i["modality"] == modality and i["space"] == space]
    if modality == "audio":
        rows += [c["centroid"] for c in read_json(audio_memory.FILE).values() if c["space"] == space]
    return np.asarray(rows, dtype=float)


def score(oid: str, found: list[dict], media: dict, known_ids: set[str],
          labels: Optional[dict[str, Optional[str]]] = None) -> dict:
    """Scores for one observation. `found` holds its embeddings, `media` the opened files to disturb and `labels`
    what the frozen model named in each."""
    out: dict = {"status": "not_trained", "ssl_consistency_score": None, "refined_novelty": None, "modalities": {}}
    state = _load()
    if not state["nets"]:
        return out
    out["status"] = "no_match"
    banks = _prototypes()
    for i in found:
        m = i["modality"]
        z = transform(i["vec"], m, i["space"])
        if z is None:
            continue
        views = (_audio_views(media["audio"], 2, seed=1) if m == "audio" else _image_views(media["image"], 2, seed=1))[1:]
        row = {"ssl_consistency_score": round(float((transform(views, m, SPACE) @ z[0]).mean()), 3),
               "original_consistency": round(float((views @ unit(i["vec"])).mean()), 3),
               "refined_novelty": None, "original_novelty": None, "references": 0,
               "used_for_clusters": state["meta"]["spaces"][m]["active"],
               "prototypes": 0, "prototype_agreement": None, "nearest_prototype": None}
        bank = {k: v for k, v in (banks.get(m) or {}).items() if len(v["vec"]) == z.shape[1]}
        if bank:
            share = agreement(z[0], (labels or {}).get(m), bank)
            row.update(prototypes=len(bank), prototype_agreement=None if share is None else round(share, 3),
                       nearest_prototype=max(bank, key=lambda k: float(z[0] @ np.asarray(bank[k]["vec"]))))
        R = _references(m, i["space"], oid, known_ids)
        if len(R) and R.shape[1] == z.shape[1]:
            row.update(references=len(R), original_novelty=round(float(1 - (_norm(R) @ unit(i["vec"])).max()), 3),
                       refined_novelty=round(float(1 - (transform(R, m, SPACE) @ z[0]).max()), 3))
        out["modalities"][m] = row
        out["status"] = "ok"
    rows = list(out["modalities"].values())
    if rows:
        out["ssl_consistency_score"] = min(r["ssl_consistency_score"] for r in rows)
        out["refined_novelty"] = min((r["refined_novelty"] for r in rows if r["refined_novelty"] is not None), default=None)
    return out


def status() -> dict:
    state = _load()
    meta = state["meta"]
    return {"trained": bool(state["nets"]), "training": _training.locked(), "file": FILE.name,
            "trained_at": meta.get("trained_at"), "seconds": meta.get("seconds"), "spaces": meta.get("spaces") or {},
            "prototypes": {m: {k: v["count"] for k, v in b.items()} for m, b in _prototypes().items()},
            "error": meta.get("error"), "onnx_models_changed": False}


if __name__ == "__main__":
    records = list(read_json(config.OBS_LOG).values()) if config.OBS_LOG.exists() else []
    print(json.dumps(train(records), indent=2))
