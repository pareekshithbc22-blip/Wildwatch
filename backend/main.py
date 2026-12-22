"""WildWatch API — multimodal biodiversity & unknown-species recognition.

Run:  uvicorn main:app --reload --port 8000
"""
from __future__ import annotations

import csv
import io
import json
import shutil
import uuid
from collections import Counter, defaultdict
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Optional

import numpy as np
import soundfile as sf
from fastapi import FastAPI, File, Form, HTTPException, Query, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.concurrency import run_in_threadpool
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles

import config
from models import ClusterTagRequest, ObservationMetadata, ReviewRequest, SettingsUpdate
from services import atlas, audio_memory, evidence_report, modality, novelty_memory, species_media, spectrogram_archive, ssl_adapter, triage
from services import tta as tta_service
from services import audio_processor as ap
from services import image_processor as ip
from services import settings as settings_mod
from services.forests import REGIONS, nearest_region
from services.taxonomy import taxonomy_for, tree as taxonomy_tree
from services.reasoner import ecological_brief
from services.chroma_store import store
from services.clustering import cluster_meta, cluster_note, MIN_CLUSTER_SIZE, projection, recluster, tag_cluster
from services.ecology import HABITATS, IUCN_LABEL, SPECIES, plausibility, priority, species_dict
from services.edge_impulse import edge_impulse
from services.model_labels import is_animal
from services.onnx_audio import CLIP_SECONDS
from services.pipeline import analyse
from services.samples import case_files, ensure_samples, public_cases
from services.seed import ensure_seed
from services.summary import summarise
from services.ingest import SAMPLE_CSV, profile_csv
from services.evaluation import evaluate
from services.external_lookup import lookup
from services.ghost_router import router as ghost_router

AUDIO_EXT = {".wav", ".mp3", ".flac", ".ogg", ".m4a"}
IMAGE_EXT = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
VIDEO_EXT = {".mp4", ".mov", ".m4v", ".webm", ".avi"}
MAX_UPLOAD = 200 * 1024 * 1024

FRONTEND_DIST = Path(__file__).resolve().parent.parent / "frontend" / "dist"


@asynccontextmanager
async def lifespan(_: FastAPI):
    ensure_samples()
    ensure_seed()
    spectrogram_archive.import_saved(store.all())     # runs once, for observations older than the archive
    yield


app = FastAPI(title="WildWatch API", version="1.0.0", lifespan=lifespan)
app.add_middleware(CORSMiddleware, allow_origins=config.CORS_ORIGINS + ["*"], allow_credentials=False,
                   allow_methods=["*"], allow_headers=["*"])
app.mount("/media", StaticFiles(directory=config.MEDIA_DIR), name="media")
app.mount("/samples", StaticFiles(directory=config.SAMPLES_DIR), name="samples")
app.include_router(ghost_router)


# ----------------------------------------------------------------- helpers
def _summary(r: dict, meta: Optional[dict] = None) -> dict:
    return summarise(r, meta)


def _get(oid: str) -> dict:
    r = store.get(oid)
    if not r:
        raise HTTPException(404, f"Observation {oid} not found")
    return r


async def _save_upload(up: UploadFile, allowed: set[str], prefix: str = "up_") -> Path:
    ext = Path(up.filename or "").suffix.lower()
    if ext not in allowed:
        raise HTTPException(400, f"Unsupported file type '{ext}'. Allowed: {', '.join(sorted(allowed))}")
    dest = config.MEDIA_DIR / f"{prefix}{uuid.uuid4().hex[:12]}{ext}"
    size = 0
    with open(dest, "wb") as f:
        while chunk := await up.read(1 << 20):
            size += len(chunk)
            if size > MAX_UPLOAD:
                f.close()
                dest.unlink(missing_ok=True)
                raise HTTPException(413, "File larger than 200 MB")
            f.write(chunk)
    return dest


def _seed_audio(r: dict) -> np.ndarray:
    syn = r.get("synth", {})
    lab = syn.get("audio_label") or syn.get("label")
    s = SPECIES.get(lab)
    if lab == "unknown":
        y = ap.synthesize("unknown", tuple(syn.get("band", (2600, 3400))), 4.0, syn.get("seed", 0))
    else:
        kind = ap.kind_for_species(lab)
        if syn.get("audio_label") and s and s.taxon == "Bird":
            kind = "alarm"
        y = ap.synthesize(kind, s.audio_band if s and s.audio_band != (0, 0) else (2000, 5000), 4.0,
                          syn.get("seed", 0), noise_level=0.5 if syn.get("degraded") else 0.04)
    return y


def _seed_image(r: dict):
    syn = r.get("synth", {})
    lab = syn.get("label")
    s = SPECIES.get(lab)
    subject = None
    if s and not s.is_noise:
        subject = "bird" if s.taxon == "Bird" else ("cat" if lab in ("indian_leopard", "bengal_tiger") else "quadruped")
    night = r["metadata"].get("time_of_day") == "night"
    stamp = f"{(r['metadata'].get('site') or 'CAM').upper()[:14]}  {r['created_at'][:19].replace('T', ' ')}"
    return ip.synth_frame(subject, s.color if s else (120, 100, 80), syn.get("seed", 0) % 1000, night,
                          4.5 if syn.get("degraded") else 0.0, stamp)


def _audio_array(r: dict) -> Optional[np.ndarray]:
    if r["modality"] == "image":
        return None
    if r.get("synth"):
        return _seed_audio(r)
    return ap.load_audio(config.MEDIA_DIR / Path(r["media"]["audio"]).name)


# ------------------------------------------------------------------ system
@app.get("/api/health")
def health():
    return {"ok": True, "observations": store.count()}


@app.get("/api/system")
def system():
    recs = store.all()
    return {
        "chroma": {"path": str(config.CHROMA_DIR), "observation_vectors": store.obs.count(),
                   "prototype_vectors": store.prototype_count(), "embedding_dim": config.EMBED_DIM,
                   "custom_prototypes": sum(1 for p in store.list_prototypes() if p.get("custom")),
                   "log_records": len(recs)},
        "edge_impulse": edge_impulse.status(),
        "ssl_adapter": ssl_adapter.status(),
        "tta": tta_service.status(),
        "reasoner": {"mode": "local", "inputs": "species metadata + ChromaDB prototypes"},
        "settings": settings_mod.load(),
        "defaults": config.DEFAULT_SETTINGS,
        "clusters": len([c for c in cluster_meta().values() if c.get("size", 0) > 0 or c.get("verified")]),
    }


@app.put("/api/settings")
def update_settings(body: SettingsUpdate):
    s = settings_mod.save(body.model_dump(exclude={"reroute"}))
    changed = reroute_all() if body.reroute else 0
    return {"settings": s, "rerouted": changed}


def reroute_all() -> int:
    """Re-apply the open-set thresholds to every stored observation (no model calls needed)."""
    s = settings_mod.load()
    changed = 0
    for r in store.all():
        if r["review"]["status"] in ("verified", "relabelled"):
            continue
        fused = {**r["fusion"], "embedding": r["embedding"]}
        routed = triage.classify(fused, r["signal"], s, r["predictions"], r.get("enrichment"))
        if routed["bucket"] != r["bucket"] or routed["label"] != r.get("label"):
            changed += 1
            r["bucket"], r["label"] = routed["bucket"], routed["label"]
            r["label_display"] = routed.get("label_display")
            r["species"] = species_dict(routed["label"])
            r["reasons"], r["cautions"] = routed["reasons"], routed["cautions"]
            md = r["metadata"]
            r["plausibility"] = plausibility(r["label"], md.get("elevation"), md.get("habitat"), md.get("time_of_day")) \
                if r["bucket"] == "known" else {"score": None, "flags": [], "checks": []}
            r["review"]["status"] = "pending" if r["bucket"] in ("unknown", "ambiguous") else "auto"
            if r["bucket"] != "unknown":
                r["cluster_id"] = None
            r["brief"] = ecological_brief(r)
        r["scores"] = routed["scores"]
        r["priority"] = priority(r["bucket"], routed["scores"]["novelty"], r.get("label"),
                                 r["plausibility"].get("score"), r["conflict"])
        r["triage"] = triage.explain(r, s)
    store.save()
    recluster()
    return changed


@app.get("/api/species")
def list_species():
    return {"species": [species_dict(s) | {"audio_band": list(SPECIES[s].audio_band)} for s in SPECIES],
            "habitats": HABITATS, "iucn": IUCN_LABEL}


# ---------------------------------------------------------------- analysis
@app.get("/api/samples")
def samples():
    return {"cases": public_cases()}


@app.post("/api/samples/{case_id}/analyze")
def analyze_sample(case_id: str, persist: bool = True):
    files = case_files(case_id)
    if not files:
        raise HTTPException(404, "Unknown sample case")
    img, aud, md = files
    img2 = aud2 = None
    if img:
        img2 = config.MEDIA_DIR / f"sample_{uuid.uuid4().hex[:8]}{img.suffix}"
        shutil.copy(img, img2)
    if aud:
        aud2 = config.MEDIA_DIR / f"sample_{uuid.uuid4().hex[:8]}{aud.suffix}"
        shutil.copy(aud, aud2)
    rec = analyse(img2, aud2, md, source=f"sample:{case_id}", persist=persist)
    if not persist:
        rec.pop("embedding", None)
    return rec


@app.post("/api/analyze")
async def analyze_upload(
    image: Optional[UploadFile] = File(None), audio: Optional[UploadFile] = File(None),
    video: Optional[UploadFile] = File(None),
    lat: Optional[float] = Form(None), lon: Optional[float] = Form(None), elevation: Optional[float] = Form(None),
    habitat: Optional[str] = Form(None), time_of_day: Optional[str] = Form(None), site: Optional[str] = Form(None),
    notes: Optional[str] = Form(None), annotation: Optional[str] = Form(None), source: Optional[str] = Form(None),
    sensor: Optional[str] = Form(None), weather: Optional[str] = Form(None),
    tta: Optional[bool] = Form(None, description="Test-time augmentation: true or false for this upload, unset: as "
                                                "TTA_ENABLED in .env (on by default)"),
    external_lookup: Optional[bool] = Form(None, description="true: always check the live web sources, "
                                           "false: never, unset: only when the result is uncertain"),
):
    if image is None and audio is None and video is None:
        raise HTTPException(400, "Upload an image, an audio file, a video, or an image + audio pair")
    md = ObservationMetadata(lat=lat, lon=lon, elevation=elevation, habitat=habitat or None,
                             time_of_day=time_of_day or None, site=site or None, notes=notes or None,
                             sensor=sensor or None, weather=weather or None)
    img_path = await _save_upload(image, IMAGE_EXT) if image else None
    aud_path = await _save_upload(audio, AUDIO_EXT) if audio else None
    extra = None
    try:
        if video is not None:
            vid_path = await _save_upload(video, VIDEO_EXT, prefix="vid_")
            from services.video import extract
            v = extract(vid_path)
            img_path = img_path or v["key_frame"]
            aud_path = aud_path or v["audio"]
            extra = {"video": v["info"]}
        meta = md.model_dump()
        if annotation:
            meta["annotation"] = annotation
        rec = analyse(img_path, aud_path, meta, source=source if source in ("upload", "ingest") else "upload",
                      extra=extra, use_tta=tta)
    except HTTPException:
        raise
    except Exception as e:  # noqa: BLE001
        raise HTTPException(422, f"Could not analyse the files: {e}") from e
    archived = await run_in_threadpool(spectrogram_archive.record, rec)
    if external_lookup is not False:
        await _attach_lookup(rec, force=bool(external_lookup))
    return {**rec, "spectrogram_archive": archived}


async def _attach_lookup(rec: dict, force: bool) -> None:
    """Add live web evidence to a stored observation. The analysis stands whatever happens here."""
    try:
        found = await run_in_threadpool(lookup, rec, force)
        if found:
            rec["external_lookup"] = found
            store.update(rec)
    except Exception as e:  # noqa: BLE001
        print(f"[WildWatch] Live web lookup skipped: {type(e).__name__}")


@app.post("/api/observations/{oid}/lookup")
async def lookup_observation(oid: str):
    """Check the live web sources for a stored observation, whatever its bucket."""
    await _attach_lookup(_get(oid), force=True)
    return get_observation(oid)


# ------------------------------------------------------------ observations
@app.get("/api/observations")
def list_observations(bucket: Optional[str] = None, q: Optional[str] = None,
                      sort: str = "priority", order: str = "desc", limit: int = Query(1000, le=5000),
                      review: Optional[str] = None, iucn: Optional[str] = None):
    meta = cluster_meta()
    rows = [_summary(r, meta) for r in store.all()]
    if bucket:
        rows = [r for r in rows if r["bucket"] in bucket.split(",")]
    if review:
        rows = [r for r in rows if r["review_status"] == review]
    if iucn:
        rows = [r for r in rows if r["iucn"] in iucn.split(",")]
    if q:
        ql = q.lower()
        rows = [r for r in rows if ql in " ".join(str(v) for v in (r["id"], r["label_name"], r["site"],
                                                                     r["habitat"], r["cluster_name"])).lower()]
    key = sort if rows and sort in rows[0] else "priority"
    rows.sort(key=lambda r: (r[key] is None, r[key]), reverse=(order == "desc"))
    return {"total": len(rows), "items": rows[:limit]}


@app.get("/api/forests")
def forests():
    return {"regions": REGIONS}


@app.get("/api/taxonomy")
def taxonomy():
    return taxonomy_tree(atlas.cards(store.all()))


@app.get("/api/atlas")
def species_atlas():
    """One card per animal or noise class, with its count, history and picture."""
    cards = atlas.cards(store.all())
    return {"total": sum(c["count"] for c in cards), "cards": [{k: v for k, v in c.items() if k != "records"} for c in cards]}


@app.get("/api/species-media/{file}")
def species_photo(file: str):
    p = species_media.path_of(file)
    if not p:
        raise HTTPException(404, "No such photo")
    return FileResponse(p, headers={"Cache-Control": "public, max-age=604800"})


@app.get("/api/observations/{oid}")
def get_observation(oid: str):
    r = dict(_get(oid))
    r.pop("embedding", None)
    if "neighbours" not in r or r.get("synth"):
        r["neighbours"] = store.neighbours(_get(oid)["embedding"], k=5, exclude=oid)
    r["region"] = nearest_region(r["metadata"].get("lat"), r["metadata"].get("lon"))
    r["taxonomy"] = taxonomy_for(r)
    cid = r.get("cluster_id")
    if cid:
        r["cluster"] = {"id": cid, **{k: v for k, v in cluster_meta().get(cid, {}).items() if k != "centroid"}}
    modality.attach(r)
    r["triage"] = triage.explain(r, settings_mod.load())
    return r


@app.get("/api/observations/{oid}/evidence")
def observation_evidence(oid: str, format: str = Query("json", pattern="^(json|md)$")):
    """Field report for the Export Evidence button."""
    report = evidence_report.build(get_observation(oid))
    head = {"Content-Disposition": f"attachment; filename=wildwatch_{oid}.{format}"}
    if format == "md":
        return Response(evidence_report.markdown(report), media_type="text/markdown; charset=utf-8", headers=head)
    return JSONResponse(report, headers=head)


@app.get("/api/observations/{oid}/media/{kind}")
def observation_media(oid: str, kind: str):
    r = _get(oid)
    if not r.get("synth"):
        url = r["media"].get(kind)
        if not url:
            raise HTTPException(404, "No such media")
        return FileResponse(config.MEDIA_DIR / Path(url).name)
    cache = config.MEDIA_DIR / f"{oid}_{kind}.{'wav' if kind == 'audio' else ('png' if kind == 'heatmap' else 'jpg')}"
    if not cache.exists():
        if kind == "audio" and r["modality"] != "image":
            cache.write_bytes(ap.to_wav_bytes(_seed_audio(r)))
        elif kind in ("image", "heatmap") and r["modality"] != "audio":
            img = _seed_image(r)
            img_path = config.MEDIA_DIR / f"{oid}_image.jpg"
            img_path.write_bytes(ip.to_jpeg_bytes(img))
            hm = ip.heatmap_png(ip.saliency(img), (640, int(640 * img.height / img.width)))
            (config.MEDIA_DIR / f"{oid}_heatmap.png").write_bytes(hm)
        else:
            raise HTTPException(404, "No such media for this observation")
    return FileResponse(cache)


@app.get("/api/observations/{oid}/spectrogram")
def observation_spectrogram(oid: str):
    r = _get(oid)
    cache = config.MEDIA_DIR / f"{oid}_mel.json"
    if cache.exists():
        return Response(cache.read_text(), media_type="application/json")
    y = _audio_array(r)
    if y is None:
        raise HTTPException(404, "This observation has no audio")
    data = ap.mel_spectrogram(y)
    data["analysis"] = r["signal"].get("audio")
    payload = json.dumps(data)
    cache.write_text(payload)
    return Response(payload, media_type="application/json")


@app.get("/api/observations/{oid}/surface")
def observation_surface(oid: str):
    """Downsampled amplitude matrix for the 3D spectrogram. A recording that cannot be read gives ok: false."""
    r = _get(oid)
    if r["modality"] == "image":
        raise HTTPException(404, "This observation has no audio")
    cache = config.MEDIA_DIR / f"{oid}_surface.json"
    try:
        if cache.exists():
            return JSONResponse(json.loads(cache.read_text()))
        source = _seed_audio(r) if r.get("synth") else config.MEDIA_DIR / Path(r["media"]["audio"]).name
        data = {"ok": True, **ap.surface(source)}
        if (r["predictions"].get("audio") or {}).get("backend") == "onnx-local":
            data["classified_s"] = min(CLIP_SECONDS, data["duration_s"])
        cache.write_text(json.dumps(data))
        return data
    except Exception as e:  # noqa: BLE001
        return {"ok": False, "error": f"The recording could not be read ({type(e).__name__})"}


# ----------------------------------------------------- spectrogram archive
@app.get("/api/spectrogram-archive")
def spectrogram_entries():
    """Saved entries for the Spectrogram tab, newest first. Reading never changes them."""
    return spectrogram_archive.entries()


@app.get("/api/spectrogram-archive/{oid}")
def spectrogram_entry(oid: str):
    try:
        found = spectrogram_archive.get(oid)
    except Exception as e:  # noqa: BLE001
        raise HTTPException(500, f"This entry could not be read ({type(e).__name__})") from e
    if not found:
        raise HTTPException(404, f"There is no archive entry for {oid}")
    return found


@app.get("/api/ssl/status")
def ssl_status():
    return ssl_adapter.status()


@app.get("/api/tta/status")
def tta_status():
    return tta_service.status()


@app.post("/api/ssl/train")
def ssl_train():
    """Train the self-supervised adapter on the stored observations. Takes seconds on a CPU."""
    try:
        return ssl_adapter.train(store.all())
    except Exception as e:  # noqa: BLE001
        raise HTTPException(500, f"Training failed, and the previous adapter is still in use: {type(e).__name__}") from e


@app.post("/api/observations/{oid}/review")
def review_observation(oid: str, body: ReviewRequest):
    r = _get(oid)
    r["review"] = {"status": "verified", "by": body.reviewer, "note": body.note}
    if body.action == "confirm":
        if r.get("label"):
            store.update_prototype(r["label"], r["embedding"])
    elif body.action == "relabel":
        if not body.label or body.label not in SPECIES:
            raise HTTPException(400, "relabel needs a valid species id")
        r.update(bucket="noise" if SPECIES[body.label].is_noise else "known", label=body.label,
                 species=species_dict(body.label), cluster_id=None)
        r["review"]["status"] = "relabelled"
        store.update_prototype(body.label, r["embedding"])
    elif body.action == "mark_unknown":
        r.update(bucket="unknown", label=None, species=None, label_display=None)
    elif body.action == "mark_noise":
        if not r.get("label") or is_animal(r["label"]):
            r.update(label="noise_wind", label_display=None)
        r.update(bucket="noise", cluster_id=None)
        r["species"] = species_dict(r["label"])
    elif body.action == "new_taxon":
        if not body.name:
            raise HTTPException(400, "new_taxon needs a name")
        pid = "custom_" + "".join(ch if ch.isalnum() else "_" for ch in body.name.lower())[:40]
        store.update_prototype(pid, r["embedding"], display=body.name)
        r.update(bucket="known", label=pid, species=None, label_display=body.name)
        r["review"]["status"] = "relabelled"
    md = r["metadata"]
    r["plausibility"] = plausibility(r.get("label"), md.get("elevation"), md.get("habitat"), md.get("time_of_day")) \
        if r["bucket"] == "known" else {"score": None, "flags": [], "checks": []}
    r["priority"] = priority(r["bucket"], r["scores"]["novelty"], r.get("label"), r["plausibility"].get("score"),
                             r["conflict"])
    if r["review"]["status"] in ("verified", "relabelled"):
        r["priority"]["score"] = round(r["priority"]["score"] * 0.35, 3)  # reviewed items drop down the queue
    store.update(r)
    if body.action in ("mark_unknown", "relabel", "mark_noise", "new_taxon"):
        recluster()
    return get_observation(oid)


# --------------------------------------------------------------- discovery
@app.get("/api/discovery")
def discovery(refit: bool = False):
    proj = projection(force=refit)
    meta = cluster_meta()
    recs = store.all()
    clusters = []
    by_cluster = defaultdict(list)
    for r in recs:
        if r.get("cluster_id"):
            by_cluster[r["cluster_id"]].append(r)
    for cid, members in by_cluster.items():
        m = meta.get(cid, {})
        habitats = Counter(x["metadata"].get("habitat") for x in members).most_common(2)
        sites = Counter(x["metadata"].get("site") for x in members).most_common(2)
        elev = [x["metadata"].get("elevation") for x in members if x["metadata"].get("elevation") is not None]
        clusters.append({
            "id": cid, "name": m.get("tag") or m.get("name", cid), "tag": m.get("tag"), "verified": m.get("verified", False),
            "size": len(members), "mean_novelty": round(float(np.mean([x["scores"]["novelty"] for x in members])), 3),
            "habitats": [h for h, _ in habitats if h], "sites": [s for s, _ in sites if s],
            "elevation_range": [min(elev), max(elev)] if elev else None,
            "dominant_hz": round(float(np.median([x["signal"].get("audio", {}).get("dominant_hz", 0) for x in members])), 0),
            "members": [x["id"] for x in sorted(members, key=lambda x: -x["priority"]["score"])],
        })
    clusters.sort(key=lambda c: -c["size"])
    unclustered = sum(1 for r in recs if r["bucket"] == "unknown" and not r.get("cluster_id"))
    return {"method": proj["method"], "points": proj["points"], "clusters": clusters,
            "unclustered_unknowns": unclustered, "buckets": dict(Counter(r["bucket"] for r in recs)),
            "hdbscan": {"min_cluster_size": MIN_CLUSTER_SIZE, "candidates": (n := sum(r["bucket"] == "unknown" for r in recs)),
                        "note": cluster_note(n, len(clusters))},
            "known_groups": atlas.known_groups(recs)}


@app.get("/clusters")
@app.get("/api/clusters")
def unknown_clusters():
    """Groups of look-alike or sound-alike Ambiguous and Unknown observations."""
    return novelty_memory.clusters()


@app.post("/api/clusters/recluster")
def run_recluster():
    out = recluster()
    projection(force=True)
    return out


@app.post("/api/clusters/{cid}/tag")
def tag(cid: str, body: ClusterTagRequest):
    members = [r for r in store.all() if r.get("cluster_id") == cid]
    if not members:
        raise HTTPException(404, "Cluster has no members")
    c = tag_cluster(cid, body.name)
    pid = "custom_" + "".join(ch if ch.isalnum() else "_" for ch in body.name.lower())[:40]
    for r in members:
        store.update_prototype(pid, r["embedding"], display=body.name)
        r["review"] = {"status": "verified", "by": body.reviewer, "note": body.note or f"Tagged as {body.name}"}
        r["label_display"] = body.name
        r["priority"]["score"] = round(r["priority"]["score"] * 0.6, 3)
    store.save()
    return {"cluster": {"id": cid, **{k: v for k, v in c.items() if k != "centroid"}}, "updated": len(members),
            "prototype": pid}


# ------------------------------------------------------------ export/audit
@app.get("/api/export")
def export(format: str = "csv", bucket: Optional[str] = None):
    rows = list_observations(bucket=bucket, limit=5000)["items"]
    if format == "json":
        return JSONResponse(rows, headers={"Content-Disposition": "attachment; filename=wildwatch_observations.json"})
    buf = io.StringIO()
    fields = [k for k in rows[0].keys()] if rows else ["id"]
    w = csv.DictWriter(buf, fieldnames=fields)
    w.writeheader()
    for r in rows:
        w.writerow({**r, "flags": "; ".join(r["flags"])})
    return StreamingResponse(iter([buf.getvalue()]), media_type="text/csv",
                             headers={"Content-Disposition": "attachment; filename=wildwatch_observations.csv"})


@app.get("/api/audit")
def audit():
    recs = store.all()
    n = len(recs) or 1
    buckets = Counter(r["bucket"] for r in recs)
    by_mod = defaultdict(Counter)
    for r in recs:
        by_mod[r["modality"]][r["bucket"]] += 1
    audio_recs = [r for r in recs if "audio" in r["signal"]]
    noise_audio = [r for r in audio_recs if r["bucket"] == "noise"]
    noise_types = Counter((r.get("species") or {}).get("common", "Other") for r in recs if r["bucket"] == "noise")
    both = [r for r in recs if r["modality"] == "both"]
    agree = [r for r in both if not r["conflict"]]
    conflicts = [r for r in both if r["conflict"]]
    rel = Counter(((r.get("brief") or {}).get("conflict_resolution") or {}).get("type", "Unresolved") for r in conflicts)
    known = [r for r in recs if r["bucket"] == "known"]
    alerts = sorted([r for r in known if r["plausibility"].get("score") is not None and r["plausibility"]["score"] < 0.75],
                    key=lambda r: r["plausibility"]["score"])
    hab = defaultdict(Counter)
    for r in recs:
        hab[r["metadata"].get("habitat") or "Unspecified"][r["bucket"]] += 1
    weekly = defaultdict(Counter)
    for r in recs:
        wk = r["created_at"][:10]
        weekly[wk][r["bucket"]] += 1
    days = sorted(weekly)
    iucn = Counter((r.get("species") or {}).get("iucn") for r in known)
    amb_reasons = Counter()
    for r in recs:
        if r["bucket"] == "ambiguous":
            for reason in r.get("reasons", []):
                if "conflict" in reason.lower():
                    amb_reasons["Cross-modal conflict"] += 1
                elif "quality" in reason.lower():
                    amb_reasons["Low signal quality"] += 1
                elif "night" in reason.lower():
                    amb_reasons["Night-vision frame"] += 1
                elif "blur" in reason.lower():
                    amb_reasons["Blur"] += 1
                elif "overlapping" in reason.lower():
                    amb_reasons["Overlapping calls"] += 1
                elif "certainty" in reason.lower():
                    amb_reasons["Below certainty threshold"] += 1
    certs = [r["scores"]["certainty"] for r in recs]
    hist, edges = np.histogram(certs, bins=20, range=(0, 1))
    cert_by_bucket = {b: np.histogram([r["scores"]["certainty"] for r in recs if r["bucket"] == b],
                                      bins=20, range=(0, 1))[0].tolist() for b in ("known", "unknown", "noise", "ambiguous")}
    return {
        "total": len(recs),
        "buckets": {b: buckets.get(b, 0) for b in ("known", "unknown", "noise", "ambiguous")},
        "by_modality": {m: {b: c.get(b, 0) for b in ("known", "unknown", "noise", "ambiguous")} for m, c in by_mod.items()},
        "noise_filter_rate": round(len(noise_audio) / max(1, len(audio_recs)), 3),
        "noise_types": dict(noise_types),
        "cross_modal": {"paired": len(both), "agree": len(agree), "conflict": len(conflicts),
                        "agreement_rate": round(len(agree) / max(1, len(both)), 3), "resolutions": dict(rel)},
        "plausibility_alerts": [{"id": r["id"], "species": r["species"]["common"], "score": r["plausibility"]["score"],
                                 "flags": r["plausibility"]["flags"], "site": r["metadata"].get("site"),
                                 "elevation": r["metadata"].get("elevation")} for r in alerts[:12]],
        "habitats": [{"habitat": h, **{b: c.get(b, 0) for b in ("known", "unknown", "noise", "ambiguous")}}
                     for h, c in sorted(hab.items(), key=lambda kv: -sum(kv[1].values()))],
        "timeline": [{"date": d, **{b: weekly[d].get(b, 0) for b in ("known", "unknown", "noise", "ambiguous")}} for d in days],
        "iucn": {k: v for k, v in iucn.items() if k},
        "ambiguity_reasons": dict(amb_reasons),
        "certainty_hist": {"edges": edges.round(2).tolist(), "all": hist.tolist(), **cert_by_bucket},
        "review": dict(Counter(r["review"]["status"] for r in recs)),
        "auto_resolved_rate": round((buckets.get("known", 0) + buckets.get("noise", 0)) / n, 3),
    }


# ------------------------------------------------------------ ingest & evaluation
@app.post("/api/ingest/profile")
async def ingest_profile(file: UploadFile = File(...)):
    """Clean a tabular field dataset (CSV) and return the data-quality report + cleaned rows."""
    raw = await file.read()
    if len(raw) > 10 * 1024 * 1024:
        raise HTTPException(413, "CSV larger than 10 MB")
    try:
        return profile_csv(raw)
    except Exception as e:  # noqa: BLE001
        raise HTTPException(422, f"Could not read the table: {e}") from e


@app.get("/api/ingest/sample.csv")
def ingest_sample():
    return StreamingResponse(iter([SAMPLE_CSV]), media_type="text/csv",
                             headers={"Content-Disposition": "attachment; filename=wildwatch_messy_field_sheet.csv"})


@app.get("/api/evaluation")
def evaluation():
    return evaluate(store.all())


@app.post("/api/reset")
def reset(confirm: bool = False):
    if not confirm:
        raise HTTPException(400, "Pass ?confirm=true to wipe and re-seed the database")
    store.reset()
    from services.clustering import _proj_cache
    _proj_cache.update(coords=None, method=None)
    for f in config.MEDIA_DIR.glob("*"):
        f.unlink(missing_ok=True)
    (config.DATA_DIR / "clusters.json").unlink(missing_ok=True)
    novelty_memory.clear()
    audio_memory.clear()
    ssl_adapter.clear()
    spectrogram_archive.clear()
    ensure_seed()
    return {"ok": True, "observations": store.count()}


# ------------------------------------------------- frontend static / SPA
if (FRONTEND_DIST / "assets").exists():
    app.mount("/assets", StaticFiles(directory=FRONTEND_DIST / "assets"), name="frontend_assets")


@app.get("/{full_path:path}", include_in_schema=False)
async def serve_spa(full_path: str):
    if full_path.startswith("api/"):
        raise HTTPException(404, "Not found")
    candidate = FRONTEND_DIST / full_path
    if full_path and candidate.is_file():
        return FileResponse(candidate)
    index_file = FRONTEND_DIST / "index.html"
    if index_file.is_file():
        return FileResponse(index_file)
    return JSONResponse({"detail": "Frontend build not found"}, status_code=404)