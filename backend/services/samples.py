"""One-click demo cases. Media is synthesised once into data/samples/ and registered by SHA-256
so the mock Edge Impulse adapter returns a realistic, stable model output for each file.
With USE_LIVE_MODELS=true the registry is ignored and your real models score the same files."""
from __future__ import annotations

import json

import soundfile as sf

import config
from . import audio_processor as ap
from . import image_processor as ip
from .ecology import SPECIES
from .edge_impulse import REGISTRY_FILE, sha256_file

UNKNOWN_SEEDS = {"unknown_1": 777, "unknown_2": 888, "unknown_3": 999}

CASES = [
    {
        "id": "known", "title": "Known species", "subtitle": "Nilgiri Tahr · camera trap + audio",
        "image": {"file": "known_tahr.jpg", "subject": "quadruped", "color": SPECIES["nilgiri_tahr"].color,
                  "seed": 3, "stamp": "CAM-12 MUKURTHI  2026-11-14 06:42:10  9°C",
                  "pred": {"label": "nilgiri_tahr", "prob": 0.91, "runner_up": ["sambar", 0.05],
                           "bbox": [0.34, 0.33, 0.36, 0.46]}},
        "audio": {"file": "known_tahr.wav", "kind": "mammal", "band": SPECIES["nilgiri_tahr"].audio_band, "seed": 3,
                  "pred": {"label": "nilgiri_tahr", "prob": 0.84, "runner_up": ["sambar", 0.08]}},
        "metadata": {"lat": 11.2731, "lon": 76.5106, "elevation": 2310, "habitat": "Montane grassland",
                     "time_of_day": "dawn", "site": "Mukurthi NP · grid C4"},
    },
    {
        "id": "unknown", "title": "Unknown species", "subtitle": "Unfamiliar shola frog call + photo",
        "image": {"file": "unknown_frog.jpg", "subject": "frog", "color": (150, 110, 70), "seed": 5,
                  "stamp": "HANDHELD  2026-11-20 19:12:41  14°C",
                  "pred": {"label": "malabar_whistling_thrush", "prob": 0.27, "runner_up": ["nilgiri_flycatcher", 0.19],
                           "bbox": [0.38, 0.33, 0.25, 0.22], "unknown_seed": UNKNOWN_SEEDS["unknown_1"]}},
        "audio": {"file": "unknown_trill.wav", "kind": "unknown", "band": (2600, 3400), "seed": 5,
                  "pred": {"label": "nilgiri_flycatcher", "prob": 0.24, "runner_up": ["red_whiskered_bulbul", 0.2],
                           "unknown_seed": UNKNOWN_SEEDS["unknown_1"]}},
        "metadata": {"lat": 11.3012, "lon": 76.5843, "elevation": 2140, "habitat": "Shola forest",
                     "time_of_day": "dusk", "site": "Avalanche shola · stream transect"},
    },
    {
        "id": "noise", "title": "Environmental noise", "subtitle": "Monsoon rain · empty frame",
        "image": {"file": "noise_empty.jpg", "subject": None, "seed": 8,
                  "stamp": "CAM-03 DODDABETTA  2026-11-09 14:03:55  13°C",
                  "pred": {"label": "empty_frame", "prob": 0.88}},
        "audio": {"file": "noise_rain.wav", "kind": "rain", "seed": 8,
                  "pred": {"label": "noise_rain", "prob": 0.86, "runner_up": ["noise_wind", 0.09]}},
        "metadata": {"lat": 11.4019, "lon": 76.7356, "elevation": 2520, "habitat": "Shola forest",
                     "time_of_day": "day", "site": "Doddabetta · ridge"},
    },
    {
        "id": "conflict", "title": "Cross-modal conflict", "subtitle": "Leopard image · bird alarm audio",
        "image": {"file": "conflict_leopard.jpg", "subject": "cat", "color": SPECIES["indian_leopard"].color,
                  "seed": 11, "stamp": "CAM-21 NADUVATTAM  2026-11-17 18:21:07  11°C",
                  "pred": {"label": "indian_leopard", "prob": 0.87, "runner_up": ["bengal_tiger", 0.06],
                           "bbox": [0.3, 0.42, 0.48, 0.32]}},
        "audio": {"file": "conflict_alarm.wav", "kind": "alarm", "band": (2200, 5200), "seed": 11,
                  "pred": {"label": "red_whiskered_bulbul", "prob": 0.79,
                           "runner_up": ["malabar_whistling_thrush", 0.1]}},
        "metadata": {"lat": 11.4702, "lon": 76.5521, "elevation": 1980, "habitat": "Tea / plantation",
                     "time_of_day": "dusk", "site": "Naduvattam · estate edge"},
    },
    {
        "id": "night", "title": "Night / blurry", "subtitle": "IR frame with motion blur",
        "image": {"file": "night_blur.jpg", "subject": "cat", "color": SPECIES["indian_leopard"].color, "seed": 13,
                  "night": True, "blur": 4.5, "stamp": "CAM-07 KODANAD  2026-11-03 02:14:52  7°C  IR",
                  "pred": {"label": "indian_leopard", "prob": 0.52, "runner_up": ["dhole", 0.21],
                           "bbox": [0.28, 0.45, 0.45, 0.3]}},
        "metadata": {"lat": 11.4721, "lon": 76.9177, "elevation": 1720, "habitat": "Tea / plantation",
                     "time_of_day": "night", "site": "Kodanad · corridor"},
    },
    {
        "id": "implausible", "title": "Implausible detection", "subtitle": "Coastal bird at 2,200 m",
        "audio": {"file": "implausible_flamingo.wav", "kind": "bird", "band": SPECIES["greater_flamingo"].audio_band,
                  "seed": 17, "pred": {"label": "greater_flamingo", "prob": 0.88,
                                       "runner_up": ["indian_peafowl", 0.06]}},
        "metadata": {"lat": 11.3889, "lon": 76.6971, "elevation": 2240, "habitat": "Shola forest",
                     "time_of_day": "day", "site": "Ooty · Kalhatty slopes"},
    },
]


def ensure_samples() -> None:
    registry = json.loads(REGISTRY_FILE.read_text()) if REGISTRY_FILE.exists() else {}
    changed = False
    for case in CASES:
        if "image" in case:
            spec = case["image"]
            path = config.SAMPLES_DIR / spec["file"]
            if not path.exists():
                img = ip.synth_frame(spec["subject"], spec.get("color", (120, 100, 80)), spec["seed"],
                                     spec.get("night", False), spec.get("blur", 0.0), spec["stamp"])
                path.write_bytes(ip.to_jpeg_bytes(img))
            h = sha256_file(path)
            if h not in registry:
                registry[h] = {"image": spec["pred"]}
                changed = True
        if "audio" in case:
            spec = case["audio"]
            path = config.SAMPLES_DIR / spec["file"]
            if not path.exists():
                y = ap.synthesize(spec["kind"], tuple(spec.get("band", (2000, 5000))), 5.0, spec["seed"],
                                  noise_level=0.03)
                if case["id"] == "conflict":  # alarm calls over a quiet background
                    y = y * 0.9
                sf.write(path, y, ap.SR, subtype="PCM_16")
            h = sha256_file(path)
            if h not in registry:
                registry[h] = {"audio": spec["pred"]}
                changed = True
    if changed or not REGISTRY_FILE.exists():
        REGISTRY_FILE.write_text(json.dumps(registry, indent=2))


def public_cases() -> list[dict]:
    out = []
    for c in CASES:
        out.append({
            "id": c["id"], "title": c["title"], "subtitle": c["subtitle"], "metadata": c["metadata"],
            "image": f"/samples/{c['image']['file']}" if "image" in c else None,
            "audio": f"/samples/{c['audio']['file']}" if "audio" in c else None,
        })
    return out


def case_files(cid: str):
    c = next((c for c in CASES if c["id"] == cid), None)
    if not c:
        return None
    img = config.SAMPLES_DIR / c["image"]["file"] if "image" in c else None
    aud = config.SAMPLES_DIR / c["audio"]["file"] if "audio" in c else None
    return img, aud, dict(c["metadata"])
