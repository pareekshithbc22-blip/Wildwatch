"""End-to-end analysis of one observation: signal QC -> Edge Impulse -> fusion -> open-set routing
-> ecological plausibility -> priority -> local ecological brief -> ChromaDB."""
from __future__ import annotations

import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

from . import audio_processor as ap
from . import image_processor as ip
from . import audio_enrichers, audio_memory, image_enrichers, modality, novelty_memory, ssl_adapter, triage, tta
from . import settings as settings_mod
from .forests import nearest_region
from .taxonomy import taxonomy_for
from .reasoner import ecological_brief
from .chroma_store import store
from .clustering import assign_incremental, recluster
from .ecology import plausibility, priority, species_dict
from .edge_impulse import edge_impulse
from .model_labels import is_animal
from .open_set import fuse
from .safe import safe

import config


def apply_field_context(signal: dict, metadata: dict) -> list[str]:
    """Use the reported capture source and weather as priors on signal reliability (covariate shift):
    rain / wind lower trust in audio, fog and IR night capture lower trust in images. Returns notes."""
    notes: list[str] = []
    weather = (metadata.get("weather") or "").lower()
    sensor = (metadata.get("sensor") or "").lower()
    a, im = signal.get("audio"), signal.get("image")
    def scale(sig: dict, f: float):
        sig["quality_raw"] = sig.get("quality_raw", sig["quality"])
        sig["quality"] = round(sig["quality"] * f, 3)
    if a and weather in ("rain", "heavy wind"):
        scale(a, 0.8)
        notes.append(f"Field context: {weather} reported, so acoustic evidence is down-weighted")
    if im and weather.startswith("fog"):
        scale(im, 0.85)
        notes.append("Field context: fog / mist reported, so visual evidence is down-weighted")
    if im and "night" in sensor and not im.get("night"):
        im["night"] = True
        scale(im, 0.9)
        notes.append("Field context: night / IR camera trap, so the frame is treated as IR")
    if a and "drone" in sensor:
        scale(a, 0.7)
        notes.append("Field context: drone capture, so rotor noise lowers acoustic trust")
    return notes


def _measure(preds: dict, metadata: dict, image: Optional[tuple], audio: Optional[tuple]) -> tuple[dict, list[dict]]:
    """Sidecar measurements for the triage, and the embeddings for the memories. Never raises."""
    found: list[dict] = []
    enrichment: dict = {}

    def step(make) -> dict:
        block, novelty = make()
        if novelty:
            found.append(novelty)
        return block

    if image:
        enrichment["image"] = safe(lambda: step(
            lambda: image_enrichers.enrich_image(image[0], preds["image"], metadata, preds.get("audio"))))
    if audio:
        enrichment["audio"] = safe(lambda: step(
            lambda: audio_enrichers.enrich_audio(*audio, preds["audio"], metadata)))
    return enrichment, found


def _remember(rec: dict, preds: dict, found: list[dict]) -> None:
    """Update the memories once the bucket is known. Never raises."""
    animals = [i for i in found if is_animal((preds.get(i["modality"]) or {}).get("top"))]
    if rec["bucket"] != "noise":
        safe(lambda: ssl_adapter.remember(rec["id"], animals) or {})
        safe(lambda: ssl_adapter.observe(animals, rec["ssl"], {m: p["top"] for m, p in preds.items()}))
    if rec["bucket"] in ("unknown", "ambiguous"):
        safe(lambda: novelty_memory.remember(rec["id"], found) or {})
    sound = next((i for i in found if i["modality"] == "audio"), None)
    if sound and audio_enrichers.should_learn(rec, preds["audio"]):
        bank = rec["enrichment"]["audio"].get("prototype_memory")
        learned = safe(lambda: audio_memory.learn(rec["label"], sound["vec"], sound["space"]))
        if isinstance(bank, dict):
            bank.update(learned)


def _open(path: Optional[Path], load, other: Optional[Path], errors: dict, name: str):
    """The decoded file. With a second file to fall back on, an unreadable one is set aside instead of failing both."""
    if not path:
        return None
    try:
        return load(path)
    except Exception as e:  # noqa: BLE001
        if not other:
            raise
        errors[name] = f"The file could not be decoded ({type(e).__name__})"
        return None


def analyse(image_path: Optional[Path], audio_path: Optional[Path], metadata: dict,
            source: str = "upload", persist: bool = True, overrides: Optional[dict] = None,
            heatmap: bool = True, extra: Optional[dict] = None, use_tta: Optional[bool] = None) -> dict:
    if not image_path and not audio_path:
        raise ValueError("Provide an image, an audio file, or both")
    oid = "obs_" + uuid.uuid4().hex[:10]
    settings = settings_mod.load()
    signal: dict = {}
    preds: dict = {}
    heatmap_url = None
    unreadable: dict = {}
    y = _open(audio_path, ap.load_audio, image_path, unreadable, "audio")
    img = _open(image_path, ip.load_image, audio_path if y is not None else None, unreadable, "image")
    audio_path = audio_path if y is not None else None
    image_path = image_path if img is not None else None
    if audio_path:
        a = ap.analyse(y)
        signal["audio"] = a
        preds["audio"] = edge_impulse.classify_audio(audio_path, y, a, (overrides or {}).get("audio"))
    if image_path:
        q = ip.quality(img)
        sal = ip.saliency(img)
        signal["image"] = q
        preds["image"] = edge_impulse.classify_image(image_path, img, q, sal, (overrides or {}).get("image"))
        if heatmap:
            hm = config.MEDIA_DIR / f"{oid}_heatmap.png"
            hm.write_bytes(ip.heatmap_png(sal, (min(img.width, 640), int(min(img.width, 640) * img.height / img.width))))
            heatmap_url = f"/media/{hm.name}"

    ctx_notes = apply_field_context(signal, metadata)
    enrichment, found = _measure(preds, metadata, (img,) if image_path else None, (audio_path, y, a) if audio_path else None)
    blank = image_path is not None and safe(lambda: {"blank": triage.is_blank(enrichment)}).get("blank", False)
    fused = fuse(preds, signal, modality.ecological_weights(preds, signal, metadata), blank)
    routed = triage.classify(fused, signal, settings, preds, enrichment)
    routed["reasons"].extend(ctx_notes)
    md = {k: metadata.get(k) for k in ("lat", "lon", "elevation", "habitat", "time_of_day", "site", "notes", "sensor", "weather")}
    plaus = plausibility(routed["label"], md.get("elevation"), md.get("habitat"), md.get("time_of_day")) \
        if routed["bucket"] == "known" else {"score": None, "flags": [], "checks": []}
    if routed["bucket"] == "known" and plaus["score"] is not None and plaus["score"] < 0.5:
        routed["reasons"].append("Ecologically implausible for this location — flagged")

    rec = {
        "id": oid,
        "created_at": metadata.get("created_at") or datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "source": source,
        "modality": "both" if image_path and audio_path else ("image" if image_path else "audio"),
        "media": {
            "image": f"/media/{image_path.name}" if image_path else None,
            "audio": f"/media/{audio_path.name}" if audio_path else None,
            "heatmap": heatmap_url,
        },
        "metadata": md,
        "signal": signal,
        "predictions": {m: {k: v for k, v in p.items() if k != "embedding"} for m, p in preds.items()},
        "fusion": {k: v for k, v in fused.items() if k != "embedding"},
        "conflict": bool(fused["conflict"]),
        "bucket": routed["bucket"],
        "label": routed["label"],
        "species": species_dict(routed["label"]),
        "label_display": routed.get("label_display"),
        "reasons": routed["reasons"],
        "cautions": routed["cautions"],
        "scores": routed["scores"],
        "nearest_prototypes": routed["nearest_prototypes"],
        "plausibility": plaus,
        "embedding": fused["embedding"],
        "cluster_id": None,
        "annotation": metadata.get("annotation"),
        "review": {"status": "pending" if routed["bucket"] in ("unknown", "ambiguous") else "auto",
                   "by": None, "note": None},
    }
    if extra:
        rec.update(extra)
    if unreadable:
        rec["unreadable"] = unreadable
    rec["enrichment"] = enrichment
    rec["ssl"] = safe(lambda: ssl_adapter.score(
        oid, [i for i in found if is_animal(preds[i["modality"]]["top"])] if rec["bucket"] != "noise" else [],
        {"image": img if image_path else None, "audio": audio_path}, {r["id"] for r in store.all() if r["bucket"] == "known"},
        {m: p["top"] for m, p in preds.items()}))
    rec["ssl_consistency_score"] = rec["ssl"].get("ssl_consistency_score")
    rec["raw_confidence"] = fused["prob"]
    rec["tta_calibrated_confidence"] = None
    if config.TTA_ENABLED if use_tta is None else use_tta:
        rec["tta"] = safe(lambda: tta.run(preds, {"image": img if image_path else None, "audio": audio_path}, rec["ssl"],
                                          fused["primary"]))
        rec["tta_calibrated_confidence"] = rec["tta"].get("tta_calibrated_confidence")
    if persist:
        _remember(rec, preds, found)
    if rec["bucket"] == "unknown":
        assign_incremental(rec)
    pr = priority(rec["bucket"], routed["scores"]["novelty"], rec["label"], plaus["score"], rec["conflict"])
    rec["priority"] = pr
    rec["brief"] = ecological_brief(rec)
    rec["region"] = nearest_region(md.get("lat"), md.get("lon"))
    rec["taxonomy"] = taxonomy_for(rec)
    modality.attach(rec)
    rec["triage"] = triage.explain(rec, settings)
    if persist:
        rec["neighbours"] = store.neighbours(rec["embedding"], k=5)
        store.add(rec)
        if rec["bucket"] == "unknown":
            recluster()
            rec = store.get(oid) or rec
    return rec
