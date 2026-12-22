"""Compact row used by the Priority Queue, exports and live events."""
from __future__ import annotations

from typing import Optional

from models import ObservationSummary

from .atlas import card_of
from .clustering import cluster_meta
from .forests import nearest_region
from .taxonomy import family_of


def summarise(r: dict, meta: Optional[dict] = None) -> dict:
    meta = meta if meta is not None else cluster_meta()
    s = r.get("species") or {}
    cid = r.get("cluster_id")
    md = r["metadata"]
    label_name = s.get("common") if s else (r.get("label_display") or None)
    return ObservationSummary(
        id=r["id"], created_at=r["created_at"], modality=r["modality"], bucket=r["bucket"], label=r.get("label"),
        label_name=label_name, iucn=s.get("iucn") if s and not s.get("is_noise") else None,
        priority=r["priority"]["score"], novelty=r["priority"]["novelty"], risk=r["priority"]["risk"],
        anomaly=r["priority"]["anomaly"], certainty=r["scores"]["certainty"], conflict=r["conflict"],
        cluster_id=cid, cluster_name=(meta.get(cid, {}).get("tag") or meta.get(cid, {}).get("name")) if cid else None,
        site=md.get("site"), habitat=md.get("habitat"), elevation=md.get("elevation"), lat=md.get("lat"),
        lon=md.get("lon"), time_of_day=md.get("time_of_day"), review_status=r["review"]["status"],
        verdict=(r.get("brief") or {}).get("verdict"), flags=r["plausibility"].get("flags", []),
        source=r.get("source", ""), atlas_key=card_of(r, meta),
        region=(nearest_region(md.get("lat"), md.get("lon")) or {}).get("name"),
        family=family_of(r.get("label")) if r["bucket"] in ("known", "ambiguous") else None,
    ).model_dump()
