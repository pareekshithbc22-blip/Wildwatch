"""Soft ecological priors: how well a place and time fit a species, from 0 to 1.

`ecology.plausibility` is the rule-based check behind the Ecological plausibility card and stays as it is.
This module adds GPS range and call band, and also covers the broad groups the trained models name
(frogs, crickets, crows...). Ranges are rough boxes for flagging outliers, not distribution maps.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional

from .ecology import HABITATS, SPECIES

# species id -> (min lat, max lat, min lon, max lon), approximate native range
RANGE_BOX: dict[str, tuple[float, float, float, float]] = {
    "nilgiri_tahr": (8.0, 12.0, 76.0, 78.0),
    "indian_leopard": (6.0, 35.0, 66.0, 98.0),
    "bengal_tiger": (8.0, 30.5, 73.0, 97.5),
    "gaur": (8.0, 28.5, 73.0, 109.0),
    "sambar": (-5.0, 32.0, 70.0, 122.0),
    "nilgiri_langur": (8.0, 12.6, 75.5, 78.0),
    "dhole": (-8.5, 50.0, 73.0, 120.0),
    "asian_elephant": (-6.0, 31.0, 74.0, 119.0),
    "nilgiri_laughingthrush": (11.0, 12.3, 75.7, 77.2),
    "nilgiri_flycatcher": (8.0, 13.8, 75.0, 78.5),
    "malabar_whistling_thrush": (8.0, 25.0, 72.5, 85.0),
    "red_whiskered_bulbul": (8.0, 33.0, 72.0, 122.0),
    "indian_peafowl": (6.0, 35.5, 67.0, 92.5),
    "greater_flamingo": (-35.0, 52.0, -18.0, 93.0),
    "western_reef_heron": (-5.0, 32.0, -18.0, 82.0),
}


@dataclass(frozen=True)
class Group:
    name: str
    habitats: tuple[str, ...]
    active: tuple[str, ...]
    band: tuple[int, int]


_FARM = ("Urban edge", "Tea / plantation", "Montane grassland", "Scrub / arid")
_ALL = tuple(HABITATS)
GROUPS: dict[str, Group] = {
    "Frog": Group("Frogs", ("Shola forest", "Evergreen forest", "Moist deciduous forest", "Wetland / reservoir",
                            "Tea / plantation"), ("dusk", "night", "dawn"), (200, 6000)),
    "crickets": Group("Crickets", _ALL, ("dusk", "night"), (2000, 9000)),
    "insects": Group("Insects", _ALL, ("day", "dusk", "night"), (1000, 11000)),
    "chirping_birds": Group("Songbirds", _ALL, ("dawn", "day", "dusk"), (1000, 9000)),
    "Crow": Group("Crows", ("Urban edge", "Tea / plantation", "Dry deciduous forest", "Moist deciduous forest",
                            "Coastal", "Scrub / arid", "Wetland / reservoir"), ("dawn", "day", "dusk"), (400, 3500)),
    "hen": Group("Domestic fowl", _FARM, ("dawn", "day"), (300, 4500)),
    "rooster": Group("Domestic fowl", _FARM, ("dawn", "day"), (300, 4500)),
    "Cow": Group("Cattle", _FARM, ("dawn", "day", "dusk"), (80, 1800)),
    "Sheep": Group("Sheep", _FARM, ("dawn", "day", "dusk"), (200, 3000)),
    "Pig": Group("Pigs", _FARM, ("dawn", "day", "dusk"), (100, 5000)),
    "Dog": Group("Dogs", _FARM, ("dawn", "day", "dusk", "night"), (250, 4000)),
    "Cat": Group("Cats", _FARM, ("dawn", "day", "dusk", "night"), (300, 4000)),
}


def _km_outside(lat: float, lon: float, box: tuple[float, float, float, float]) -> float:
    dlat = max(box[0] - lat, 0.0, lat - box[1])
    dlon = max(box[2] - lon, 0.0, lon - box[3])
    return math.hypot(dlat * 111.0, dlon * 111.0 * math.cos(math.radians(lat)))


def ecological_prior(label: Optional[str], md: dict, dominant_hz: Optional[float] = None) -> dict:
    """Score the metadata against what is known about `label`. Factors without metadata are left out."""
    s = SPECIES.get(label or "")
    if s is not None and s.is_noise:
        return {"score": None, "basis": None, "checks": [], "note": "Not an animal class"}
    g = GROUPS.get(label or "")
    if s is None and g is None:
        return {"score": None, "basis": None, "checks": [], "note": "No range or habitat reference for this class"}
    name = s.common if s else g.name
    habitats, active = (s.habitats, s.active) if s else (g.habitats, g.active)
    band = s.audio_band if s else g.band
    checks: list[dict] = []

    def add(check: str, score: float, detail: str) -> None:
        checks.append({"check": check, "score": round(score, 3), "ok": score >= 0.6, "detail": detail})

    lat, lon, elev = md.get("lat"), md.get("lon"), md.get("elevation")
    if lat is not None and lon is not None and label in RANGE_BOX:
        km = _km_outside(lat, lon, RANGE_BOX[label])
        add("Location", max(0.05, math.exp(-km / 300)),
            "Inside the approximate range" if km == 0 else f"About {km:,.0f} km outside the approximate range")
    if elev is not None and s:
        lo, hi = s.elev
        gap = max(lo - elev, 0, elev - hi)
        add("Elevation", max(0.05, math.exp(-gap / 400)),
            f"{elev:.0f} m within {lo}–{hi} m" if gap == 0 else f"{elev:.0f} m is {gap:.0f} m outside {lo}–{hi} m")
    if md.get("habitat"):
        ok = md["habitat"] in habitats
        add("Habitat", 1.0 if ok else 0.35, f"{md['habitat']} is {'' if ok else 'not '}a usual habitat for {name}")
    if md.get("time_of_day"):
        ok = md["time_of_day"] in active
        add("Activity", 1.0 if ok else 0.5, f"{name}: {'usually' if ok else 'rarely'} active at {md['time_of_day']}")
    if dominant_hz and band[1] > 0:
        ok = band[0] * 0.7 <= dominant_hz <= band[1] * 1.4
        add("Call band", 1.0 if ok else 0.5,
            f"Dominant {dominant_hz:.0f} Hz is {'inside' if ok else 'outside'} the usual {band[0]}–{band[1]} Hz")
    if not checks:
        return {"score": None, "basis": "species" if s else "group", "checks": [], "note": "No field metadata given"}
    score = math.exp(sum(math.log(c["score"]) for c in checks) / len(checks))
    return {"score": round(score, 3), "basis": "species" if s else "group", "checks": checks}
