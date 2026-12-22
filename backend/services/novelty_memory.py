"""Memory of embeddings for unfamiliar observations, and the groups found in it (GET /clusters).

The 64-number embedding saved with each observation is mostly class prototype plus overall colour or tone, so
two unfamiliar animals look alike in it. This memory keeps the trained model's full class-score pattern instead,
which separates them. Image and audio patterns are not comparable and are grouped separately.

The existing HDBSCAN clusters (services/clustering.py) are unchanged: they need four Unknown observations. These
groups also use Ambiguous ones and start at two.
"""
from __future__ import annotations

import hashlib
import threading
from collections import Counter, defaultdict
from pathlib import Path
from typing import Optional

import numpy as np

import config

from . import ssl_adapter
from .chroma_store import store
from .clustering import cluster_meta
from .model_labels import is_animal
from .safe import read_json, safe, unit, write_json

FILE = config.DATA_DIR / "novelty_memory.json"
MAX_ENTRIES = 1000
BACKFILL_PER_CALL = 8
SMALL_SAMPLE = 6
# Largest cosine distance between neighbours of one group, chosen on labelled photos and recordings.
EPS = {("image", "onnx-logits"): 0.40, ("audio", "onnx-logits"): 0.30}
EPS_FALLBACK = 0.04    # colour, MFCC and the 64-number embedding put everything close together

_lock = threading.RLock()


def remember(oid: str, items: list[dict]) -> None:
    if not items:
        return
    with _lock:
        mem = read_json(FILE)
        mem.pop(oid, None)
        mem[oid] = [{"modality": i["modality"], "space": i["space"], "vec": unit(i["vec"]).round(4).tolist()}
                    for i in items]
        for old in list(mem)[:max(0, len(mem) - MAX_ENTRIES)]:
            del mem[old]
        write_json(FILE, mem)


def clear() -> None:
    with _lock:
        FILE.unlink(missing_ok=True)


def _unfamiliar(r: dict) -> bool:
    if r["bucket"] == "unknown":
        return True
    return r["bucket"] == "ambiguous" and r["review"]["status"] not in ("verified", "relabelled")


def _modalities(r: dict) -> list[str]:
    """The parts of an observation that may hold an animal: a clip the model hears as an engine is left out."""
    return [m for m in ("image", "audio") if m in r["predictions"] and is_animal(r["predictions"][m].get("top"))]


def _from_media(r: dict, modality: str) -> Optional[dict]:
    """Embed an observation saved before this memory existed."""
    url = r["media"].get(modality)
    if r.get("synth") or not url:
        return None
    path = config.MEDIA_DIR / Path(url).name
    if not path.exists():
        return None
    if modality == "image":
        from .image_enrichers import view_embeddings
        from .image_processor import load_image
        emb, space = view_embeddings(load_image(path))
        return {"modality": "image", "space": space, "vec": unit(emb[0] + emb[1])}
    from .audio_enrichers import audio_embedding
    from .audio_processor import load_audio
    vec, space = audio_embedding(path, load_audio(path))
    return {"modality": "audio", "space": space, "vec": vec}


def _collect() -> tuple[list[dict], int, int]:
    """Unfamiliar observations with their embeddings, how many hold no animal, and how many wait for backfill."""
    with _lock:
        mem = read_json(FILE)
    items, skipped, pending, budget = [], 0, 0, BACKFILL_PER_CALL
    for r in store.all():
        if not _unfamiliar(r):
            continue
        mods = _modalities(r)
        if not mods:
            skipped += 1
            continue
        have = {i["modality"]: i for i in mem.get(r["id"], [])}
        new = []
        for m in mods:
            if m not in have:
                if budget == 0:
                    pending += 1
                    continue
                budget -= 1
                try:
                    got = _from_media(r, m)
                except Exception:  # noqa: BLE001
                    got = None
                if got:
                    have[m] = got
                    new.append(got)
            i = have.get(m) or {"modality": m, "space": "observation", "vec": r["embedding"]}
            items.append({**i, "vec": unit(i["vec"]), "rec": r})
        if new:
            try:
                remember(r["id"], list(have.values()))
            except OSError:
                pass
    return items, skipped, pending


def group(X: np.ndarray, eps: float) -> tuple[np.ndarray, str]:
    """Label per row, -1 for no group. Average linkage suits a handful of samples; DBSCAN takes over beyond."""
    n = len(X)
    if n < 2:
        return np.full(n, -1), "none"
    D = np.clip(1 - X @ X.T, 0, 2)
    np.fill_diagonal(D, 0)
    try:
        from sklearn.cluster import DBSCAN, AgglomerativeClustering
        agglomerative = lambda: AgglomerativeClustering(  # noqa: E731
            n_clusters=None, metric="precomputed", linkage="average", distance_threshold=eps).fit_predict(D)
        if n < SMALL_SAMPLE:
            labels, method = agglomerative(), "agglomerative"
        else:
            try:
                labels, method = DBSCAN(eps=eps, min_samples=2, metric="precomputed").fit_predict(D), "dbscan"
            except Exception:  # noqa: BLE001
                labels, method = agglomerative(), "agglomerative"
    except Exception:  # noqa: BLE001  (scikit-learn missing or failing)
        labels, method = np.full(n, -1), "greedy"
        for i in range(n):
            if labels[i] == -1:
                labels[(labels == -1) & (D[i] <= eps)] = i
    sizes = Counter(labels.tolist())
    return np.array([-1 if l == -1 or sizes[l] < 2 else l for l in labels.tolist()]), method


def _describe(members: list[dict], X: np.ndarray, modality: str, method: str, meta: dict) -> dict:
    centre = unit(X.mean(axis=0))
    sims = X @ centre
    recs = [m["rec"] for m in members]
    guesses = Counter(r["predictions"][modality]["top"] for r in recs)
    guess, votes = guesses.most_common(1)[0]
    count = lambda key: [v for v, _ in Counter(r["metadata"].get(key) for r in recs).most_common(3) if v]  # noqa: E731
    hz = [r["signal"]["audio"]["dominant_hz"] for r in recs if modality == "audio" and "audio" in r["signal"]]
    elev = [r["metadata"]["elevation"] for r in recs if r["metadata"].get("elevation") is not None]
    first = min(recs, key=lambda r: (r["created_at"], r["id"]))
    return {
        "id": f"group_{modality}_" + hashlib.sha1(first["id"].encode()).hexdigest()[:8],
        "modality": modality, "size": len(recs), "method": method,
        "cohesion": round(float(sims.mean()), 3),
        "buckets": dict(Counter(r["bucket"] for r in recs)),
        "closest_guess": {"label": guess, "share": round(votes / len(recs), 2)},
        "habitats": count("habitat"), "times": count("time_of_day"),
        "elevation_range": [min(elev), max(elev)] if elev else None,
        "dominant_hz": round(float(np.median(hz)), 0) if hz else None,
        "first_seen": first["created_at"], "last_seen": max(r["created_at"] for r in recs),
        "members": [{"id": r["id"], "bucket": r["bucket"], "similarity": round(float(sims[i]), 3),
                     "created_at": r["created_at"], "image": r["media"].get("image") if modality == "image" else None,
                     "site": r["metadata"].get("site"), "habitat": r["metadata"].get("habitat"),
                     "tag": (meta.get(r.get("cluster_id") or "") or {}).get("tag")}
                    for i, r in sorted(enumerate(recs), key=lambda t: -sims[t[0]])],
    }


def _adapter_summary() -> dict:
    s = ssl_adapter.status()
    return {"trained": s["trained"], "used_for": [m for m, i in s["spaces"].items() if i["active"]]}


def clusters() -> dict:
    out = {"clusters": [], "observations": 0, "ungrouped": 0, "skipped_non_animal": 0,
           "pending": 0, "error": None, "ssl_adapter": None}
    try:
        out["ssl_adapter"] = safe(_adapter_summary)
        items, out["skipped_non_animal"], out["pending"] = _collect()
        out["observations"] = len({i["rec"]["id"] for i in items})
        meta = cluster_meta()
        spaces: dict[tuple, list[dict]] = defaultdict(list)
        for i in items:
            spaces[(i["modality"], i["space"], len(i["vec"]))].append(i)
        for (modality, space, _), members in spaces.items():
            X = np.stack([m["vec"] for m in members])
            eps, embedding = EPS.get((modality, space), EPS_FALLBACK), "original"
            try:
                adapted = ssl_adapter.for_clusters(X, modality, space)
                if adapted:
                    X, eps = adapted
                    embedding = "original + ssl"
            except Exception:  # noqa: BLE001  (group on the original embeddings)
                pass
            labels, method = group(X, eps)
            for lab in sorted(set(labels.tolist()) - {-1}):
                idx = np.flatnonzero(labels == lab)
                out["clusters"].append({**_describe([members[i] for i in idx], X[idx], modality, method, meta),
                                        "approximate": (modality, space) not in EPS, "embedding": embedding})
        out["clusters"].sort(key=lambda c: (-c["size"], c["first_seen"], c["id"]))
        numbers: Counter = Counter()
        for c in out["clusters"]:
            numbers[c["modality"]] += 1
            c["name"] = f"Unknown {'sound' if c['modality'] == 'audio' else 'image'} group {numbers[c['modality']]}"
        grouped = {m["id"] for c in out["clusters"] for m in c["members"]}
        out["ungrouped"] = out["observations"] - len(grouped)
    except Exception as e:  # noqa: BLE001
        out["error"] = f"Could not group the unfamiliar observations: {type(e).__name__}: {e}"[:200]
    return out
