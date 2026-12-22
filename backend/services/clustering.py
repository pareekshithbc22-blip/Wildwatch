"""HDBSCAN clustering of unknown-species embeddings + 2D projection for the Discovery Map."""
from __future__ import annotations

import json
from collections import Counter
from typing import Optional

import numpy as np
from sklearn.cluster import HDBSCAN
from sklearn.decomposition import PCA

import config
from .chroma_store import store
from .model_labels import display_name
from .safe import read_json

CLUSTERS_FILE = config.DATA_DIR / "clusters.json"
_proj_cache: dict = {"coords": None, "method": None}
MIN_CLUSTER_SIZE = 4
ALIKE = {"image": 0.65, "audio": 0.75}     # least cosine similarity to the centre of a cluster, chosen on labelled photos
MIN_FOR_UMAP = 10      # neighbour graphs of fewer points mean nothing, so PCA lays those out


def _load_meta() -> dict:
    if CLUSTERS_FILE.exists():
        return json.loads(CLUSTERS_FILE.read_text())
    return {"next": 1, "clusters": {}}


def _save_meta(meta: dict) -> None:
    CLUSTERS_FILE.write_text(json.dumps(meta, indent=2))


def cluster_meta() -> dict:
    return _load_meta()["clusters"]


def recluster(min_cluster_size: int = MIN_CLUSTER_SIZE) -> dict:
    """Run HDBSCAN on every 'unknown' observation; keep cluster ids stable between runs."""
    recs = [r for r in store.all() if r["bucket"] == "unknown"]
    meta = _load_meta()
    if len(recs) < min_cluster_size:
        for r in recs:
            r["cluster_id"] = None
        store.save()
        return {"clusters": 0, "noise_points": len(recs)}
    labels = _group_unknowns(recs, min_cluster_size)
    taken: set[str] = set()
    mapping: dict[int, str] = {}
    for lab in sorted(set(labels) - {-1}, key=lambda l: -np.sum(labels == l)):
        prev = Counter(r.get("cluster_id") for r, l in zip(recs, labels) if l == lab and r.get("cluster_id"))
        cid = next((c for c, _ in prev.most_common() if c not in taken), None)
        if cid is None:
            cid = f"unknown_{meta['next']}"
            meta["next"] += 1
        taken.add(cid)
        mapping[lab] = cid
    for r, l in zip(recs, labels):
        r["cluster_id"] = mapping.get(int(l))
    for cid in taken:
        members = [r for r in recs if r["cluster_id"] == cid]
        c = meta["clusters"].setdefault(cid, {"name": cid.replace("unknown_", "Unknown Cluster #"),
                                              "tag": None, "verified": False})
        c["size"] = len(members)
        c["centroid"] = np.mean([_vector(m) for m in members], axis=0).round(5).tolist()
    for cid in list(meta["clusters"]):
        if cid not in taken and not meta["clusters"][cid].get("verified"):
            meta["clusters"][cid]["size"] = 0
    _save_meta(meta)
    store.save()
    return {"clusters": len(taken), "noise_points": int(np.sum(labels == -1))}


def _vector(r: dict) -> np.ndarray:
    """The embedding, or zeros when it is damaged, so one bad record cannot empty the whole map."""
    try:
        v = np.asarray(r.get("embedding"), dtype=float)
    except (TypeError, ValueError):
        v = np.zeros(0)
    return v if v.shape == (config.EMBED_DIM,) and np.isfinite(v).all() else np.zeros(config.EMBED_DIM)


def _unit(X: np.ndarray) -> np.ndarray:
    return X / (np.linalg.norm(X, axis=-1, keepdims=True) + 1e-9)


def _alike(X: np.ndarray, min_size: int, closeness: float) -> np.ndarray:
    """HDBSCAN on class-score patterns. It finds groups by contrast, so on its own it reports none when every point is
    alike: a single group is then allowed. Members far from the centre of their group are dropped either way."""
    X = _unit(X)
    for single in (False, True):
        found = HDBSCAN(min_cluster_size=min_size, min_samples=2, metric="euclidean", allow_single_cluster=single,
                        copy=True).fit_predict(X)
        out = np.full(len(X), -1)
        for lab in set(found.tolist()) - {-1}:
            members = found == lab
            for _ in range(2):
                if members.any():
                    members = (X @ _unit(X[members].mean(axis=0)) >= closeness) & ((found == lab) | (found == -1)) & (out == -1)
            if members.sum() >= min_size:
                out[members] = lab
        if (out >= 0).any():
            return out
    return out


def _group_unknowns(recs: list[dict], min_size: int) -> np.ndarray:
    """A label per observation, -1 for none. Photos and sounds are compared separately, by the model's class scores
    that novelty_memory keeps. The saved 64-number embedding is mostly colour or tone for an unfamiliar animal and
    puts different ones together, so it is only used for observations without those scores."""
    memory = read_json(config.DATA_DIR / "novelty_memory.json")
    spaces: dict[tuple, list[tuple[int, np.ndarray]]] = {}
    for i, r in enumerate(recs):
        kept = {m["modality"]: m for m in memory.get(r["id"], []) if m["space"] == "onnx-logits"}
        m = kept.get((r.get("fusion") or {}).get("primary")) or next(iter(kept.values()), None)
        key, vec = ((m["modality"], len(m["vec"])), np.asarray(m["vec"], dtype=float)) if m else (("embedding", 0), _vector(r))
        spaces.setdefault(key, []).append((i, vec))
    labels, used = np.full(len(recs), -1), 0
    for (kind, _), items in spaces.items():
        if len(items) < min_size:
            continue
        X = np.asarray([v for _, v in items])
        found = _alike(X, min_size, ALIKE[kind]) if kind in ALIKE else \
            HDBSCAN(min_cluster_size=min_size, min_samples=2, metric="euclidean", copy=True).fit_predict(X)
        for (i, _), lab in zip(items, found):
            if lab >= 0:
                labels[i] = used + lab
        used += int(found.max()) + 1
    return labels


def assign_incremental(rec: dict) -> None:
    """Attach a new unknown to the nearest existing cluster centroid (cheap, before a full recluster)."""
    meta = _load_meta()
    best, best_sim = None, 0.0
    e = np.asarray(rec["embedding"])
    for cid, c in meta["clusters"].items():
        if not c.get("centroid") or c.get("verified"):
            continue
        cen = np.asarray(c["centroid"])
        sim = float(e @ cen / (np.linalg.norm(e) * np.linalg.norm(cen) + 1e-9))
        if sim > best_sim:
            best, best_sim = cid, sim
    rec["cluster_id"] = best if best_sim >= 0.8 else None


def tag_cluster(cid: str, name: str, verified: bool = True) -> dict:
    meta = _load_meta()
    c = meta["clusters"].setdefault(cid, {"name": cid})
    c["tag"] = name
    c["verified"] = verified
    _save_meta(meta)
    return c


def cluster_note(unknowns: int, clusters: int) -> Optional[str]:
    """Why the map shows no group yet, or None when it shows one."""
    if clusters:
        return None
    need = MIN_CLUSTER_SIZE - unknowns
    if need > 0:
        return (f"HDBSCAN needs at least {MIN_CLUSTER_SIZE} Unfamiliar / Novel observations to form a cluster. "
                f"There {'is' if unknowns == 1 else 'are'} {unknowns or 'none'} so far, so {need} more "
                f"{'is' if need == 1 else 'are'} needed.")
    return (f"HDBSCAN looked at {unknowns} Unfamiliar / Novel observations and found no {MIN_CLUSTER_SIZE} that are "
            f"alike enough to form a cluster.")


def _small_projection(X: np.ndarray) -> np.ndarray:
    """PCA for a handful of points. Copies of the same file would hide each other, so they are fanned out a little."""
    Y = np.zeros((len(X), 2))
    if len(X) > 1:
        Z = PCA(n_components=min(2, len(X) - 1), svd_solver="full").fit_transform(X)
        Y[:, :Z.shape[1]] = Z
    Y = Y / (np.abs(Y).max() + 1e-9)
    seen: Counter = Counter()
    for i, key in enumerate([tuple(np.round(y, 2)) for y in Y]):
        if seen[key]:
            angle = 2.4 * seen[key]
            Y[i] += 0.07 * np.array([np.cos(angle), np.sin(angle)])
        seen[key] += 1
    return Y


def _full_projection(X: np.ndarray) -> tuple[np.ndarray, str]:
    if len(X) < MIN_FOR_UMAP:
        return _small_projection(X), "PCA"
    try:
        import umap  # type: ignore
        Y = umap.UMAP(n_neighbors=12, min_dist=0.45, spread=1.2, metric="cosine", random_state=7).fit_transform(X)
        method = "UMAP"
    except Exception:  # noqa: BLE001  (umap-learn optional)
        from sklearn.manifold import TSNE
        Z = PCA(n_components=min(30, X.shape[1], len(X) - 1), random_state=7).fit_transform(X)
        Y = TSNE(n_components=2, perplexity=min(30, max(5, len(X) // 5)), metric="cosine", init="pca",
                 random_state=7).fit_transform(Z)
        method = "t-SNE"
    return (Y - Y.mean(axis=0)) / (Y.std(axis=0) + 1e-9), method


def _point_name(r: dict, meta: dict) -> str:
    c = meta.get(r.get("cluster_id")) or {}
    fallback = {"unknown": "Unfamiliar animal", "noise": "Background noise"}.get(r["bucket"], "Not identified")
    if r["bucket"] == "unknown":
        return c.get("tag") or r.get("label_display") or c.get("name") or fallback
    return (r.get("species") or {}).get("common") or r.get("label_display") or display_name(r.get("label")) or fallback


def projection(force: bool = False) -> dict:
    """2D layout of every embedding. New observations (e.g. from the live stream) are placed out-of-sample
    at the similarity-weighted mean of their 6 nearest already-projected neighbours, so the map updates in
    milliseconds; a full UMAP refit runs when >20% of points are new or on request."""
    recs = store.all()
    if not recs:
        return {"method": "none", "points": []}
    coords: dict[str, tuple[float, float]] = _proj_cache.get("coords") or {}
    new = [r for r in recs if r["id"] not in coords]
    outgrown = _proj_cache.get("method") == "PCA" and (new or len(coords) != len(recs))
    if force or not coords or outgrown or len(new) > 0.2 * len(recs):
        X = np.asarray([_vector(r) for r in recs])
        try:
            Y, method = _full_projection(X)
        except Exception as e:  # noqa: BLE001  (PCA always works)
            print(f"[WildWatch] UMAP and t-SNE failed, using PCA: {type(e).__name__}: {e}")
            Y, method = _small_projection(X), "PCA"
        coords = {r["id"]: (float(x), float(y)) for r, (x, y) in zip(recs, Y)}
        _proj_cache.update(coords=coords, method=method)
    elif new:
        ids = list(coords)
        ids = [i for i in ids if store.get(i)]
        base = np.asarray([_vector(store.get(i)) for i in ids])
        base_n = base / (np.linalg.norm(base, axis=1, keepdims=True) + 1e-9)
        P = np.asarray([coords[i] for i in ids])
        rng = np.random.default_rng(len(coords))
        for r in new:
            e = _vector(r)
            sims = base_n @ (e / (np.linalg.norm(e) + 1e-9))
            k = np.argsort(-sims)[:6]
            w = np.clip(sims[k], 1e-3, None) ** 4
            xy = (P[k] * w[:, None]).sum(axis=0) / w.sum() + rng.normal(0, 0.04, 2)
            coords[r["id"]] = (float(xy[0]), float(xy[1]))
        _proj_cache["coords"] = coords
    meta = cluster_meta()
    pts = []
    for r in recs:
        if r["id"] not in coords:
            continue
        x, y = coords[r["id"]]
        cid = r.get("cluster_id")
        pts.append({"id": r["id"], "x": round(x, 4), "y": round(y, 4), "bucket": r["bucket"],
                    "label": r.get("label"), "cluster_id": cid,
                    "cluster_name": (meta.get(cid, {}).get("tag") or meta.get(cid, {}).get("name")) if cid else None,
                    "name": _point_name(r, meta), "confidence": r["scores"].get("classifier"),
                    "certainty": r["scores"].get("certainty"),
                    "priority": r["priority"]["score"], "modality": r["modality"], "source": r.get("source", "")})
    return {"method": _proj_cache.get("method", "UMAP"), "points": pts}
