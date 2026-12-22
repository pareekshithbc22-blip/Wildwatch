"""Realistic seed data so the Discovery Map, Priority Queue and Audit look rich on first start.
Every seed record goes through the same fusion -> open-set routing -> plausibility -> priority ->
brief path as a live upload; only the model outputs and signal statistics are simulated."""
from __future__ import annotations

from datetime import datetime, timedelta, timezone

import numpy as np

import config

from . import settings as settings_mod
from .reasoner import ecological_brief
from .chroma_store import store
from .clustering import recluster
from .ecology import SPECIES, plausibility, priority, species_dict
from .edge_impulse import IMAGE_LABELS, AUDIO_LABELS, PROTOTYPES, EdgeImpulseClient, _embed
from .open_set import fuse, route
from .samples import UNKNOWN_SEEDS

SITES = [
    {"site": "Mukurthi NP", "lat": 11.27, "lon": 76.51, "elev": (2150, 2550), "hab": ["Montane grassland", "Shola forest"]},
    {"site": "Avalanche", "lat": 11.30, "lon": 76.58, "elev": (2000, 2250), "hab": ["Shola forest", "Montane grassland"]},
    {"site": "Doddabetta", "lat": 11.40, "lon": 76.73, "elev": (2350, 2620), "hab": ["Shola forest", "Montane grassland"]},
    {"site": "Naduvattam", "lat": 11.47, "lon": 76.55, "elev": (1850, 2100), "hab": ["Tea / plantation", "Shola forest"]},
    {"site": "Kodanad", "lat": 11.47, "lon": 76.92, "elev": (1550, 1900), "hab": ["Tea / plantation", "Evergreen forest"]},
    {"site": "Mudumalai", "lat": 11.57, "lon": 76.55, "elev": (880, 1150), "hab": ["Moist deciduous forest", "Dry deciduous forest"]},
    {"site": "Gudalur", "lat": 11.50, "lon": 76.49, "elev": (950, 1200), "hab": ["Evergreen forest", "Tea / plantation"]},
]

KNOWN_WEIGHTS = {
    "nilgiri_tahr": 10, "indian_leopard": 7, "bengal_tiger": 3, "gaur": 9, "sambar": 11, "nilgiri_langur": 8,
    "dhole": 3, "asian_elephant": 4, "nilgiri_laughingthrush": 12, "nilgiri_flycatcher": 11,
    "malabar_whistling_thrush": 9, "red_whiskered_bulbul": 12, "indian_peafowl": 4,
}
UNKNOWN_BANDS = {"unknown_1": (2600, 3400), "unknown_2": (6500, 8500), "unknown_3": (180, 420)}


def _pick_site(rng, sid):
    s = SPECIES.get(sid)
    options = SITES
    if s and not s.is_noise:
        ok = [x for x in SITES if x["elev"][0] <= s.elev[1] and x["elev"][1] >= s.elev[0]
              and set(x["hab"]) & set(s.habitats)]
        options = ok or SITES
    site = options[rng.integers(len(options))]
    hab_opts = [h for h in site["hab"] if not s or s.is_noise or h in s.habitats] or site["hab"]
    tod_opts = s.active if s and not s.is_noise else ["dawn", "day", "dusk", "night"]
    return {
        "lat": round(site["lat"] + rng.normal(0, 0.015), 5), "lon": round(site["lon"] + rng.normal(0, 0.015), 5),
        "elevation": int(rng.uniform(*site["elev"])), "habitat": hab_opts[rng.integers(len(hab_opts))],
        "time_of_day": tod_opts[rng.integers(len(tod_opts))], "site": site["site"],
    }


def _audio_signal(rng, quality: float, sid: str | None, band=None) -> dict:
    s = SPECIES.get(sid) if sid else None
    lo, hi = band or (s.audio_band if s and s.audio_band != (0, 0) else (200, 4000))
    snr = float(np.clip(quality * 22 + rng.normal(0, 1.5), -2, 30))
    bands = []
    for b in [("mammal_low", "Large mammal / low-frequency calls", 40, 1200, "bio"),
              ("avian", "Avian song", 1200, 8000, "bio"),
              ("insect_amphibian", "Insect / amphibian chorus", 3500, 11000, "bio"),
              ("wind", "Wind rumble", 0, 200, "noise")]:
        overlap = max(0, min(hi, b[3]) - max(lo, b[2])) / max(1, hi - lo)
        act = overlap * quality * 0.5 + rng.uniform(0, 0.03)
        if s and s.is_noise:
            act = rng.uniform(0, 0.04) if b[4] == "bio" else (0.4 if sid == "noise_wind" else 0.05)
        bands.append({"id": b[0], "label": b[1], "lo": b[2], "hi": b[3], "kind": b[4],
                      "activity": round(act, 3), "energy_share": round(overlap * 0.6 + rng.uniform(0, 0.1), 3)})
    return {"snr_db": round(snr, 2), "quality": round(quality, 3), "dominant_hz": round(float(np.sqrt(lo * hi)), 1),
            "bands": bands, "bio_activity": round(max(b["activity"] for b in bands if b["kind"] == "bio"), 3),
            "flatness": round(rng.uniform(0.3, 0.5) if s and s.is_noise else rng.uniform(0.01, 0.12), 4),
            "modulation": round(rng.uniform(0.2, 0.8) if s and s.is_noise else rng.uniform(1.2, 3), 3),
            "noise_guess": sid if s and s.is_noise else None, "duration_s": 4.0}


def _image_signal(rng, quality: float, night: bool) -> dict:
    issues = []
    if quality < 0.4:
        issues.append("Motion blur / out of focus")
    if night:
        issues.append("Night-vision (IR, monochrome) frame")
    return {"quality": round(quality, 3), "night": night, "issues": issues,
            "sharpness": round(min(1, quality + 0.1), 3), "brightness": round(rng.uniform(0.2, 0.6), 3),
            "blur_variance": round(quality * 6, 2), "saturation": 0.02 if night else round(rng.uniform(0.1, 0.3), 3),
            "width": 960, "height": 640}


_JIT = np.random.default_rng(7)


def _jitter(e: list[float], scale: float = 0.05) -> list[float]:
    """Within-class variation (individuals, call variants, pose) so seed classes are not single points."""
    v = np.asarray(e) + _JIT.normal(0, scale, len(e))
    return (v / np.linalg.norm(v)).round(5).tolist()


def _pred(modality: str, label: str, prob: float, runner=None, unknown_seed=None, bbox=None,
          backend: str = "seed") -> dict:
    labels = IMAGE_LABELS if modality == "image" else AUDIO_LABELS
    probs = EdgeImpulseClient._spread(label, prob, labels, runner)
    ranked = sorted(probs.items(), key=lambda kv: -kv[1])[:5]
    p = {"modality": modality, "backend": backend, "error": None, "top": label, "top_prob": round(prob, 4),
         "ranked": [{"label": l, "prob": round(v, 4)} for l, v in ranked],
         "embedding": _jitter(_embed(probs, None, None, unknown_seed)), "latency_ms": 0}
    if modality == "image":
        p["bbox"] = bbox
        p["attention"] = "saliency-proxy"
    return p


def assemble(oid: str, preds: dict, signal: dict, md: dict, synth: dict, created_iso: str, settings: dict,
             source: str) -> dict:
    """Route simulated model outputs through the real engine and build a full observation record.
    Media for these records is synthesised on demand from `synth` (see main.observation_media)."""
    fused = fuse(preds, signal)
    routed = route(fused, signal, settings)
    plaus = plausibility(routed["label"], md.get("elevation"), md.get("habitat"), md.get("time_of_day")) \
        if routed["bucket"] == "known" else {"score": None, "flags": [], "checks": []}
    modality = "both" if len(preds) == 2 else next(iter(preds))
    rec = {
        "id": oid, "created_at": created_iso, "source": source, "modality": modality,
        "media": {"image": f"/api/observations/{oid}/media/image" if "image" in preds else None,
                  "audio": f"/api/observations/{oid}/media/audio" if "audio" in preds else None,
                  "heatmap": f"/api/observations/{oid}/media/heatmap" if "image" in preds else None},
        "synth": synth, "metadata": md, "signal": signal,
        "predictions": {m: {k: v for k, v in p.items() if k != "embedding"} for m, p in preds.items()},
        "fusion": {k: v for k, v in fused.items() if k != "embedding"}, "conflict": bool(fused["conflict"]),
        "bucket": routed["bucket"], "label": routed["label"], "label_display": routed.get("label_display"),
        "species": species_dict(routed["label"]),
        "reasons": routed["reasons"], "scores": routed["scores"],
        "nearest_prototypes": routed["nearest_prototypes"], "plausibility": plaus,
        "embedding": fused["embedding"], "cluster_id": None,
        "review": {"status": "pending" if routed["bucket"] in ("unknown", "ambiguous") else "auto",
                   "by": None, "note": None},
    }
    rec["priority"] = priority(rec["bucket"], routed["scores"]["novelty"], rec["label"], plaus["score"],
                               rec["conflict"])
    rec["brief"] = ecological_brief(rec)
    rec["brief"].pop("request", None)
    return rec


def seed_prototypes() -> None:
    if store.prototype_count() == 0:
        for lab, v in PROTOTYPES.items():
            store.upsert_prototype(lab, v, count=50, custom=False, display=SPECIES[lab].common)


def seed_observations(n_known=150, rng_seed=42) -> int:
    rng = np.random.default_rng(rng_seed)
    settings = settings_mod.load()
    now = datetime.now(timezone.utc)
    recs = []

    def build(i, preds, signal, md, synth, kind_hint):
        created = now - timedelta(days=float(rng.uniform(0, 45)), hours=float(rng.uniform(0, 24)))
        recs.append(assemble(f"seed_{i:04d}", preds, signal, md, synth, created.isoformat(timespec="seconds"),
                             settings, "seed"))

    i = 0
    labels = list(KNOWN_WEIGHTS)
    w = np.array([KNOWN_WEIGHTS[l] for l in labels], dtype=float)
    w /= w.sum()
    # --- known species
    for _ in range(n_known):
        sid = labels[rng.choice(len(labels), p=w)]
        s = SPECIES[sid]
        md = _pick_site(rng, sid)
        mod = rng.choice(["audio", "image", "both"], p=[0.45, 0.3, 0.25]) if s.taxon == "Mammal" \
            else rng.choice(["audio", "both"], p=[0.85, 0.15])
        preds, signal = {}, {}
        q = float(rng.uniform(0.6, 0.95))
        if mod in ("audio", "both"):
            preds["audio"] = _pred("audio", sid, float(rng.uniform(0.74, 0.97)))
            signal["audio"] = _audio_signal(rng, q, sid)
        if mod in ("image", "both"):
            night = md["time_of_day"] == "night"
            preds["image"] = _pred("image", sid, float(rng.uniform(0.76, 0.97)),
                                   bbox=[round(float(rng.uniform(0.15, 0.45)), 3), round(float(rng.uniform(0.25, 0.45)), 3),
                                         round(float(rng.uniform(0.25, 0.4)), 3), round(float(rng.uniform(0.25, 0.4)), 3)])
            signal["image"] = _image_signal(rng, q if not night else max(0.45, q - 0.2), night)
        build(i, preds, signal, md, {"label": sid, "seed": int(rng.integers(1e6))}, "known"); i += 1
    # --- implausible known (range anomalies)
    for sid, elev in [("greater_flamingo", 2210), ("western_reef_heron", 2380), ("greater_flamingo", 1960),
                      ("asian_elephant", 2560), ("indian_peafowl", 2450)]:
        md = _pick_site(rng, None)
        md.update(elevation=elev, habitat="Shola forest", time_of_day="day")
        preds = {"audio": _pred("audio", sid, float(rng.uniform(0.82, 0.93)))}
        signal = {"audio": _audio_signal(rng, 0.8, sid)}
        build(i, preds, signal, md, {"label": sid, "seed": int(rng.integers(1e6))}, "known"); i += 1
    # --- unknown clusters
    for cid, n in (("unknown_1", 14), ("unknown_2", 11), ("unknown_3", 8)):
        for _ in range(n):
            md = _pick_site(rng, None)
            if cid == "unknown_1":
                md.update(habitat="Shola forest", time_of_day=str(rng.choice(["dusk", "night"])))
            seed = UNKNOWN_SEEDS[cid]
            decoy = labels[rng.integers(len(labels))]
            preds = {"audio": _pred("audio", decoy, float(rng.uniform(0.18, 0.34)),
                                    runner=[labels[rng.integers(len(labels))], 0.12], unknown_seed=seed)}
            signal = {"audio": _audio_signal(rng, float(rng.uniform(0.6, 0.9)), None, UNKNOWN_BANDS[cid])}
            build(i, preds, signal, md, {"label": "unknown", "band": list(UNKNOWN_BANDS[cid]),
                                         "seed": int(rng.integers(1e6))}, "unknown"); i += 1
    for _ in range(7):  # scattered singletons
        md = _pick_site(rng, None)
        band = (int(rng.uniform(300, 3000)), int(rng.uniform(3500, 9000)))
        preds = {"audio": _pred("audio", labels[rng.integers(len(labels))], float(rng.uniform(0.2, 0.35)),
                                unknown_seed=int(rng.integers(1e6)))}
        signal = {"audio": _audio_signal(rng, float(rng.uniform(0.55, 0.85)), None, band)}
        build(i, preds, signal, md, {"label": "unknown", "band": list(band), "seed": int(rng.integers(1e6))},
              "unknown"); i += 1
    # --- noise
    for sid, n in (("noise_rain", 18), ("noise_wind", 14), ("noise_chainsaw", 4), ("empty_frame", 16)):
        for _ in range(n):
            md = _pick_site(rng, None)
            mod = "image" if sid == "empty_frame" else "audio"
            preds = {mod: _pred(mod, sid, float(rng.uniform(0.7, 0.95)))}
            signal = {mod: _image_signal(rng, float(rng.uniform(0.5, 0.9)), md["time_of_day"] == "night")
                      if mod == "image" else _audio_signal(rng, float(rng.uniform(0.05, 0.25)), sid)}
            build(i, preds, signal, md, {"label": sid, "seed": int(rng.integers(1e6))}, "noise"); i += 1
    # --- ambiguous: low quality and cross-modal conflicts
    for _ in range(18):
        sid = labels[rng.integers(len(labels))]
        md = _pick_site(rng, sid)
        md["time_of_day"] = "night" if rng.random() < 0.6 else md["time_of_day"]
        mod = str(rng.choice(["image", "audio"]))
        preds = {mod: _pred(mod, sid, float(rng.uniform(0.4, 0.65)),
                            bbox=[0.3, 0.4, 0.35, 0.3] if mod == "image" else None)}
        q = float(rng.uniform(0.12, 0.36))
        signal = {mod: _image_signal(rng, q, md["time_of_day"] == "night") if mod == "image"
                  else _audio_signal(rng, q, sid)}
        build(i, preds, signal, md, {"label": sid, "seed": int(rng.integers(1e6)), "degraded": True},
              "ambiguous"); i += 1
    for pred_pair in [("indian_leopard", "red_whiskered_bulbul"), ("indian_leopard", "nilgiri_laughingthrush"),
                      ("bengal_tiger", "malabar_whistling_thrush"), ("gaur", "indian_peafowl"),
                      ("nilgiri_tahr", "nilgiri_flycatcher"), ("dhole", "red_whiskered_bulbul"),
                      ("indian_leopard", "nilgiri_langur"), ("sambar", "nilgiri_laughingthrush")]:
        md = _pick_site(rng, pred_pair[0])
        preds = {"image": _pred("image", pred_pair[0], float(rng.uniform(0.7, 0.9)), bbox=[0.3, 0.38, 0.4, 0.34]),
                 "audio": _pred("audio", pred_pair[1], float(rng.uniform(0.65, 0.88)))}
        signal = {"image": _image_signal(rng, 0.8, False), "audio": _audio_signal(rng, 0.75, pred_pair[1])}
        build(i, preds, signal, md, {"label": pred_pair[0], "audio_label": pred_pair[1],
                                     "seed": int(rng.integers(1e6))}, "ambiguous"); i += 1
    # --- hard, realistic cases (so evaluation is not trivially perfect):
    # weak known calls, unknowns that resemble a known class, faint noise
    for _ in range(14):
        sid = labels[rng.choice(len(labels), p=w)]
        md = _pick_site(rng, sid)
        preds = {"audio": _pred("audio", sid, float(rng.uniform(0.5, 0.72)),
                                runner=[labels[rng.integers(len(labels))], float(rng.uniform(0.15, 0.3))])}
        signal = {"audio": _audio_signal(rng, float(rng.uniform(0.42, 0.62)), sid)}
        build(i, preds, signal, md, {"label": sid, "seed": int(rng.integers(1e6)), "hard": True}, "known"); i += 1
    for _ in range(6):
        md = _pick_site(rng, None)
        decoy = labels[rng.integers(len(labels))]
        band = (int(rng.uniform(800, 2500)), int(rng.uniform(3000, 6000)))
        preds = {"audio": _pred("audio", decoy, float(rng.uniform(0.6, 0.82)), unknown_seed=int(rng.integers(1e6)))}
        signal = {"audio": _audio_signal(rng, float(rng.uniform(0.6, 0.85)), None, band)}
        build(i, preds, signal, md, {"label": "unknown", "band": list(band), "seed": int(rng.integers(1e6)), "hard": True},
              "unknown"); i += 1
    for sid in ("noise_wind", "noise_rain", "noise_wind", "noise_chainsaw"):
        md = _pick_site(rng, None)
        preds = {"audio": _pred("audio", sid, float(rng.uniform(0.4, 0.55)),
                                runner=[labels[rng.integers(len(labels))], float(rng.uniform(0.25, 0.35))])}
        signal = {"audio": _audio_signal(rng, float(rng.uniform(0.2, 0.45)), sid)}
        build(i, preds, signal, md, {"label": sid, "seed": int(rng.integers(1e6)), "hard": True}, "noise"); i += 1
    store.add_many(recs)
    # Pre-assign seeded unknown clusters, then let HDBSCAN confirm / refine them
    recluster()
    return len(recs)


SEED_VERSION = "3"


def ensure_seed() -> None:
    """Prepare the store on startup.

    WildWatch starts empty: only the species catalogue's reference prototypes are loaded, so
    recognition works, and no demo observations are created. Demo records left by earlier
    versions (source == "seed") are removed; anything you analysed yourself is kept.
    `seed_observations()` is still available for building a demo dataset by hand.
    """
    seed_prototypes()
    demo = [r["id"] for r in store.all() if r.get("source") == "seed"]
    if demo:
        n = store.remove(demo)
        (config.DATA_DIR / "clusters.json").unlink(missing_ok=True)
        try:
            from .clustering import recluster
            recluster()
        except Exception:  # noqa: BLE001
            pass
        print(f"[WildWatch] Removed {n} pre-seeded demo observations; starting from your own data")
    (config.DATA_DIR / "seed_version.txt").write_text(SEED_VERSION)
