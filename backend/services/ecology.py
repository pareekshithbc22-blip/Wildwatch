"""Ecological knowledge base for the Nilgiri Biosphere Reserve.

Ranges and IUCN categories are seed reference values for the demo. Verify them
against the IUCN Red List and regional checklists before using them in the field.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

IUCN_RISK = {"CR": 1.0, "EN": 0.85, "VU": 0.65, "NT": 0.45, "LC": 0.2, "DD": 0.6, "NE": 0.5}
IUCN_LABEL = {
    "CR": "Critically Endangered", "EN": "Endangered", "VU": "Vulnerable",
    "NT": "Near Threatened", "LC": "Least Concern", "DD": "Data Deficient", "NE": "Not Evaluated",
}

HABITATS = [
    "Shola forest", "Montane grassland", "Tea / plantation", "Evergreen forest",
    "Moist deciduous forest", "Dry deciduous forest", "Wetland / reservoir", "Scrub / arid", "Urban edge", "Coastal",
]


@dataclass
class Species:
    id: str
    common: str
    scientific: str
    taxon: str              # Mammal, Bird, Amphibian, Noise
    iucn: str
    elev: tuple[int, int]   # metres
    habitats: list[str]
    active: list[str]       # dawn, day, dusk, night
    audio_band: tuple[int, int] = (0, 0)   # Hz, typical call band (for the demo synthesiser)
    color: tuple[int, int, int] = (120, 100, 80)
    endemic: bool = False
    predators: list[str] = field(default_factory=list)
    is_noise: bool = False


SPECIES: dict[str, Species] = {s.id: s for s in [
    Species("nilgiri_tahr", "Nilgiri Tahr", "Nilgiritragus hylocrius", "Mammal", "EN", (1200, 2700),
            ["Montane grassland", "Shola forest"], ["dawn", "day", "dusk"], (300, 1200), (118, 92, 62), True,
            ["indian_leopard", "bengal_tiger", "dhole"]),
    Species("indian_leopard", "Indian Leopard", "Panthera pardus fusca", "Mammal", "VU", (0, 2700),
            HABITATS[:7] + ["Urban edge"], ["dusk", "night", "dawn"], (80, 600), (196, 150, 70)),
    Species("bengal_tiger", "Bengal Tiger", "Panthera tigris tigris", "Mammal", "EN", (0, 2400),
            ["Evergreen forest", "Moist deciduous forest", "Dry deciduous forest", "Shola forest", "Montane grassland"],
            ["dusk", "night", "dawn"], (60, 500), (210, 120, 40)),
    Species("gaur", "Gaur", "Bos gaurus", "Mammal", "VU", (0, 2200),
            ["Shola forest", "Evergreen forest", "Moist deciduous forest", "Tea / plantation", "Montane grassland"],
            ["dawn", "day", "dusk", "night"], (100, 700), (60, 45, 40), False, ["bengal_tiger"]),
    Species("sambar", "Sambar Deer", "Rusa unicolor", "Mammal", "VU", (0, 2600),
            ["Shola forest", "Montane grassland", "Evergreen forest", "Moist deciduous forest"],
            ["dusk", "night", "dawn"], (600, 1800), (105, 85, 65), False, ["indian_leopard", "bengal_tiger", "dhole"]),
    Species("nilgiri_langur", "Nilgiri Langur", "Semnopithecus johnii", "Mammal", "VU", (300, 2000),
            ["Shola forest", "Evergreen forest"], ["day"], (200, 1500), (40, 35, 30), True, ["indian_leopard"]),
    Species("dhole", "Dhole", "Cuon alpinus", "Mammal", "EN", (0, 2500),
            ["Moist deciduous forest", "Dry deciduous forest", "Shola forest", "Montane grassland"],
            ["dawn", "day", "dusk"], (500, 2500), (170, 80, 40)),
    Species("asian_elephant", "Asian Elephant", "Elephas maximus", "Mammal", "EN", (0, 1900),
            ["Moist deciduous forest", "Dry deciduous forest", "Evergreen forest", "Tea / plantation"],
            ["dawn", "day", "dusk", "night"], (20, 400), (110, 110, 110)),
    Species("nilgiri_laughingthrush", "Nilgiri Laughingthrush", "Montecincla cachinnans", "Bird", "EN",
            (1200, 2600), ["Shola forest", "Tea / plantation"], ["dawn", "day"], (1500, 4500), (130, 90, 60), True),
    Species("nilgiri_flycatcher", "Nilgiri Flycatcher", "Eumyias albicaudatus", "Bird", "NT", (700, 2600),
            ["Shola forest", "Evergreen forest", "Tea / plantation"], ["dawn", "day"], (3000, 7000), (60, 90, 140), True),
    Species("malabar_whistling_thrush", "Malabar Whistling Thrush", "Myophonus horsfieldii", "Bird", "LC",
            (0, 2200), ["Evergreen forest", "Shola forest", "Moist deciduous forest"], ["dawn", "dusk"],
            (1200, 4000), (30, 40, 90), True),
    Species("red_whiskered_bulbul", "Red-whiskered Bulbul", "Pycnonotus jocosus", "Bird", "LC", (0, 2400),
            ["Tea / plantation", "Urban edge", "Shola forest", "Moist deciduous forest"], ["dawn", "day"],
            (2000, 5000), (90, 70, 60)),
    Species("indian_peafowl", "Indian Peafowl", "Pavo cristatus", "Bird", "LC", (0, 1800),
            ["Dry deciduous forest", "Moist deciduous forest", "Tea / plantation", "Urban edge"], ["dawn", "dusk"],
            (500, 1500), (30, 90, 130)),
    Species("greater_flamingo", "Greater Flamingo", "Phoenicopterus roseus", "Bird", "LC", (0, 400),
            ["Coastal", "Wetland / reservoir"], ["day"], (700, 2500), (235, 150, 160)),
    Species("western_reef_heron", "Western Reef Heron", "Egretta gularis", "Bird", "LC", (0, 150),
            ["Coastal"], ["day", "dawn", "dusk"], (500, 2000), (90, 95, 110)),
    # Non-biological classes the models are trained on
    Species("noise_rain", "Rain", "—", "Noise", "NE", (0, 9000), HABITATS, ["dawn", "day", "dusk", "night"],
            is_noise=True),
    Species("noise_wind", "Wind", "—", "Noise", "NE", (0, 9000), HABITATS, ["dawn", "day", "dusk", "night"],
            is_noise=True),
    Species("noise_chainsaw", "Chainsaw / engine", "—", "Noise", "NE", (0, 9000), HABITATS,
            ["dawn", "day", "dusk", "night"], is_noise=True),
    Species("empty_frame", "Empty frame", "—", "Noise", "NE", (0, 9000), HABITATS,
            ["dawn", "day", "dusk", "night"], is_noise=True),
]}

KNOWN_BIO = [s.id for s in SPECIES.values() if not s.is_noise]
NOISE_IDS = [s.id for s in SPECIES.values() if s.is_noise]
AUDIO_LABELS = [s for s in SPECIES if s != "empty_frame"]
IMAGE_LABELS = [s for s in SPECIES if s not in {"noise_rain", "noise_wind", "noise_chainsaw"}]


def species(sid: Optional[str]) -> Optional[Species]:
    return SPECIES.get(sid) if sid else None


def species_dict(sid: Optional[str]) -> Optional[dict]:
    s = species(sid)
    if not s:
        return None
    return {
        "id": s.id, "common": s.common, "scientific": s.scientific, "taxon": s.taxon,
        "iucn": s.iucn, "iucn_label": IUCN_LABEL[s.iucn], "elev_range": list(s.elev),
        "habitats": s.habitats, "active": s.active, "endemic": s.endemic, "is_noise": s.is_noise,
    }


def plausibility(sid: Optional[str], elevation: Optional[float], habitat: Optional[str],
                 time_of_day: Optional[str]) -> dict:
    """Rule-based plausibility check against range, habitat and activity period."""
    s = species(sid)
    if s is None or s.is_noise:
        return {"score": None, "flags": [], "checks": []}
    score, flags, checks = 1.0, [], []
    if elevation is not None:
        lo, hi = s.elev
        if lo <= elevation <= hi:
            checks.append({"check": "Elevation", "ok": True, "detail": f"{elevation:.0f} m within {lo}–{hi} m"})
        else:
            gap = (lo - elevation) if elevation < lo else (elevation - hi)
            penalty = min(0.75, 0.25 + gap / 2000)
            score -= penalty
            msg = f"{elevation:.0f} m is outside the known {lo}–{hi} m range by {gap:.0f} m"
            flags.append(msg)
            checks.append({"check": "Elevation", "ok": False, "detail": msg})
    if habitat:
        if habitat in s.habitats:
            checks.append({"check": "Habitat", "ok": True, "detail": f"{habitat} is a documented habitat"})
        else:
            score -= 0.3
            msg = f"{habitat} is not a documented habitat for {s.common}"
            flags.append(msg)
            checks.append({"check": "Habitat", "ok": False, "detail": msg})
    if time_of_day:
        if time_of_day in s.active:
            checks.append({"check": "Activity", "ok": True, "detail": f"Active at {time_of_day}"})
        else:
            score -= 0.12
            msg = f"{s.common} is rarely active at {time_of_day}"
            flags.append(msg)
            checks.append({"check": "Activity", "ok": False, "detail": msg})
    return {"score": round(max(0.0, score), 3), "flags": flags, "checks": checks}


def co_occurrence(a: Optional[str], b: Optional[str]) -> Optional[str]:
    """Return a relationship name if two species plausibly appear together."""
    sa, sb = species(a), species(b)
    if not sa or not sb:
        return None
    if a in sb.predators or b in sa.predators:
        return "predator-prey"
    if sa.taxon == "Mammal" and sb.taxon == "Bird" and sa.id in {"indian_leopard", "bengal_tiger", "dhole"}:
        return "predator-alarm"  # birds and langurs give alarm calls when a large predator passes
    if sb.taxon == "Mammal" and sa.taxon == "Bird" and sb.id in {"indian_leopard", "bengal_tiger", "dhole"}:
        return "predator-alarm"
    if set(sa.habitats) & set(sb.habitats):
        return "sympatric"
    return None


def priority(bucket: str, novelty: float, sid: Optional[str], plaus_score: Optional[float],
             conflict: bool) -> dict:
    """Scientific priority = novelty + IUCN conservation risk + ecological anomaly."""
    s = species(sid)
    risk = IUCN_RISK.get(s.iucn, 0.5) if s and not s.is_noise else (0.45 if bucket == "unknown" else 0.0)
    anomaly = 0.0
    if plaus_score is not None:
        anomaly = 1.0 - plaus_score
    if conflict:
        anomaly = max(anomaly, 0.5)
    if bucket == "noise":
        novelty, risk, anomaly = 0.0, 0.0, 0.0
    total = 0.45 * novelty + 0.35 * risk + 0.20 * anomaly
    if bucket == "unknown":
        total += 0.10
    return {
        "score": round(min(1.0, total), 3),
        "novelty": round(novelty, 3),
        "risk": round(risk, 3),
        "anomaly": round(anomaly, 3),
    }
