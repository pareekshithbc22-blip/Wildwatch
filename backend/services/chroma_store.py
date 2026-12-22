"""ChromaDB vector store (embeddings + prototypes) and a JSON observation log."""
from __future__ import annotations

import json
import threading
from typing import Any, Iterable, Optional

import chromadb
import numpy as np

import config

_lock = threading.RLock()


def _unit(v: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(v)
    return v / n if n > 0 else v


class ChromaStore:
    def __init__(self) -> None:
        self.client = chromadb.PersistentClient(path=str(config.CHROMA_DIR))
        self.obs = self.client.get_or_create_collection("observations", metadata={"hnsw:space": "cosine"})
        self.protos = self.client.get_or_create_collection("prototypes", metadata={"hnsw:space": "cosine"})
        self._log: dict[str, dict] = {}
        if config.OBS_LOG.exists():
            self._log = json.loads(config.OBS_LOG.read_text(encoding="utf-8"))

    # ------------------------------------------------------------- log (JSON)
    def _flush(self) -> None:
        tmp = config.OBS_LOG.with_suffix(".tmp")
        tmp.write_text(json.dumps(self._log), encoding="utf-8")
        tmp.replace(config.OBS_LOG)

    def all(self) -> list[dict]:
        with _lock:
            return list(self._log.values())

    def get(self, oid: str) -> Optional[dict]:
        return self._log.get(oid)

    def count(self) -> int:
        return len(self._log)

    # ------------------------------------------------------------ observations
    @staticmethod
    def _meta(rec: dict) -> dict[str, Any]:
        meta = {
            "bucket": rec["bucket"], "label": rec.get("label") or "", "cluster": rec.get("cluster_id") or "",
            "habitat": rec["metadata"].get("habitat") or "", "priority": rec["priority"]["score"],
            "modality": rec["modality"], "created_at": rec["created_at"],
        }
        return {k: v for k, v in meta.items() if v is not None}

    def add(self, rec: dict, batch: bool = False) -> None:
        with _lock:
            self._log[rec["id"]] = rec
            self.obs.upsert(ids=[rec["id"]], embeddings=[rec["embedding"]], metadatas=[self._meta(rec)])
            if not batch:
                self._flush()

    def add_many(self, recs: Iterable[dict]) -> None:
        recs = list(recs)
        with _lock:
            for r in recs:
                self._log[r["id"]] = r
            for i in range(0, len(recs), 200):
                chunk = recs[i:i + 200]
                self.obs.upsert(ids=[r["id"] for r in chunk], embeddings=[r["embedding"] for r in chunk],
                                metadatas=[self._meta(r) for r in chunk])
            self._flush()

    def remove(self, ids: Iterable[str]) -> int:
        ids = [i for i in ids if i in self._log]
        if not ids:
            return 0
        with _lock:
            for i in range(0, len(ids), 300):
                self.obs.delete(ids=ids[i:i + 300])
            for i in ids:
                self._log.pop(i, None)
            self._flush()
        return len(ids)

    def update(self, rec: dict) -> None:
        self.add(rec)

    def save(self) -> None:
        with _lock:
            ids = list(self._log)
            for i in range(0, len(ids), 300):
                chunk = [self._log[x] for x in ids[i:i + 300]]
                self.obs.update(ids=[r["id"] for r in chunk], metadatas=[self._meta(r) for r in chunk])
            self._flush()

    def neighbours(self, embedding: list[float], k: int = 6, exclude: Optional[str] = None) -> list[dict]:
        n = self.obs.count()
        if n == 0:
            return []
        res = self.obs.query(query_embeddings=[embedding], n_results=min(n, k + 1))
        out = []
        for oid, dist in zip(res["ids"][0], res["distances"][0]):
            if oid == exclude or oid not in self._log:
                continue
            r = self._log[oid]
            out.append({"id": oid, "similarity": round(1 - float(dist), 4), "bucket": r["bucket"],
                        "label": r.get("label"), "cluster_id": r.get("cluster_id")})
        return out[:k]

    # ---------------------------------------------------------------- prototypes
    def prototype_count(self) -> int:
        return self.protos.count()

    def upsert_prototype(self, label: str, vec: np.ndarray, count: int, custom: bool = False,
                         display: str = "") -> None:
        self.protos.upsert(ids=[label], embeddings=[_unit(vec).tolist()],
                           metadatas=[{"count": int(count), "custom": custom, "display": display or label}])

    def nearest_prototypes(self, embedding: list[float], k: int = 3) -> list[dict]:
        n = self.protos.count()
        if n == 0:
            return []
        res = self.protos.query(query_embeddings=[embedding], n_results=min(n, k))
        return [{"label": pid, "similarity": round(1 - float(d), 4), "custom": bool(m.get("custom")),
                 "display": m.get("display", pid)}
                for pid, d, m in zip(res["ids"][0], res["distances"][0], res["metadatas"][0])]

    def update_prototype(self, label: str, embedding: list[float], display: str = "") -> None:
        """Incremental class-mean update (Nearest Class Mean) after an ecologist verifies a record."""
        got = self.protos.get(ids=[label], include=["embeddings", "metadatas"])
        e = np.asarray(embedding, dtype=float)
        if got["ids"]:
            old = np.asarray(got["embeddings"][0], dtype=float)
            meta = got["metadatas"][0]
            c = int(meta.get("count", 1))
            self.upsert_prototype(label, (old * c + e) / (c + 1), c + 1, bool(meta.get("custom")),
                                  meta.get("display", display))
        else:
            self.upsert_prototype(label, e, 1, custom=True, display=display or label)

    def list_prototypes(self) -> list[dict]:
        got = self.protos.get(include=["metadatas"])
        return [{"label": i, **m} for i, m in zip(got["ids"], got["metadatas"])]

    def embeddings(self, ids: list[str]) -> np.ndarray:
        return np.asarray([self._log[i]["embedding"] for i in ids], dtype=float)

    def reset(self) -> None:
        with _lock:
            self.client.delete_collection("observations")
            self.client.delete_collection("prototypes")
            self.obs = self.client.get_or_create_collection("observations", metadata={"hnsw:space": "cosine"})
            self.protos = self.client.get_or_create_collection("prototypes", metadata={"hnsw:space": "cosine"})
            self._log = {}
            self._flush()


store = ChromaStore()
