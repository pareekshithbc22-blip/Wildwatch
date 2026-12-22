"""One Species Atlas card per animal, however often it is identified.

Observations are never merged or deleted: each keeps its own record, and `card_of` decides which card it counts
towards. The key is worked out when it is read, so records saved before this existed are grouped the same way.
"""
from __future__ import annotations

from collections import Counter
from pathlib import Path
from typing import Optional

import config

from .clustering import cluster_meta
from .ecology import SPECIES, species_dict
from .model_labels import _SCIENTIFIC, NON_ANIMAL_SOUNDS, display_name, scientific_name
from .onnx_audio import LABEL_ALIASES
from .onnx_image import CANON_MAP
from .species_media import reference
from .taxonomy import lineage

BUCKETS = ("known", "ambiguous", "unknown", "noise")
UNGROUPED, UNNAMED, OTHER_NOISE = "novel:ungrouped", "ambiguous:unnamed", "noise:other"
_FIXED_NAMES = {UNGROUPED: "Unfamiliar animal", UNNAMED: "Unclear sound", OTHER_NOISE: "Background noise"}
_GROUP = {"Mammalia": "Mammal", "Aves": "Bird"}
_OWN_CARD = {"Pig"}     # shares Sus scrofa with the wild boar, but a farm animal is not a boar sighting


def _norm(text: str) -> str:
    return " ".join(text.replace("_", " ").casefold().split())


def _binomial(text: str) -> str:
    return " ".join(_norm(text).split()[:2])


_CLASSES = {_norm(k): v for k, v in {**{k: k for k in _SCIENTIFIC}, **LABEL_ALIASES, **CANON_MAP}.items() if v}
_CLASSES.update({_norm(s.common): s.id for s in SPECIES.values()})
_CATALOGUE = {_binomial(s.scientific): s.id for s in SPECIES.values() if not s.is_noise}


def taxon_key(label: str, display: Optional[str] = None) -> str:
    """The same key for every spelling of one animal: "Lion", "custom_lion" and "Panthera leo" are one card."""
    if label in SPECIES:
        return label
    name = _norm((display or "") if label.startswith("custom_") and display else label.removeprefix("custom_"))
    label = _CLASSES.get(name, label)
    if label in SPECIES:
        return label
    sci = scientific_name(label, display)
    if sci and " " in sci and label not in _OWN_CARD:
        return _CATALOGUE.get(_binomial(sci)) or f"sp:{_norm(sci)}"
    return f"taxon:{_norm(_CLASSES.get(name, name))}"


def card_of(r: dict, meta: dict) -> str:
    """The card an observation belongs to. Every bucket has one, also when no species was named."""
    label, bucket = r.get("label"), r["bucket"]
    if bucket == "noise":
        return label if label in NON_ANIMAL_SOUNDS or label in SPECIES else OTHER_NOISE
    if bucket == "unknown":
        cid = r.get("cluster_id")
        named = (meta.get(cid) or {}).get("tag") or r.get("label_display")      # a reviewer named the group
        return taxon_key("custom_" + _norm(named), named) if named else f"novel:{cid}" if cid else UNGROUPED
    if not label or label in NON_ANIMAL_SOUNDS or (label in SPECIES and SPECIES[label].is_noise):
        return UNNAMED
    return taxon_key(label, r.get("label_display"))


def _label_and_name(key: str, recs: list[dict], meta: dict) -> tuple[Optional[str], str]:
    """The label that stands for the card, and the name to show."""
    if key in SPECIES:
        return key, SPECIES[key].common
    if key in _FIXED_NAMES:
        return None, _FIXED_NAMES[key]
    if key.startswith("novel:"):
        return None, (meta.get(key[6:]) or {}).get("name") or "Unfamiliar group"
    names: Counter = Counter()
    for r in recs:
        shown = (meta.get(r.get("cluster_id")) or {}).get("tag") or r.get("label_display")
        label = r.get("label") or "custom_" + _norm(shown or "")
        if label.startswith("custom_"):
            known = _CLASSES.get(_norm(shown or label.removeprefix("custom_")))
            names[(known, display_name(known)) if known else (label, shown or display_name(label))] += 1
        else:
            names[(label, display_name(label))] += 1
    return names.most_common(1)[0][0]


def _shows_subject(r: dict) -> bool:
    """False when the result came from the sound, because the frame may then show something else or nothing."""
    return r["modality"] == "image" or (r.get("fusion") or {}).get("primary") in ("image", "both")


def _upload(recs: list[dict]) -> Optional[dict]:
    """The newest picture people uploaded for this card, preferring results that were accepted as Known."""
    for r in sorted(recs, key=lambda r: (_shows_subject(r), r["bucket"] == "known", r["created_at"]), reverse=True):
        url = r["media"].get("image")
        if not url or r.get("synth") or not (config.MEDIA_DIR / Path(url).name).exists():
            continue
        if not _shows_subject(r) and r["bucket"] != "noise":
            return None
        return {"kind": "sample" if str(r.get("source", "")).startswith("sample:") else "video" if r.get("video") else "upload",
                "url": url, "observation_id": r["id"]}
    return None


def _grouped(recs: list[dict], meta: dict) -> dict[str, list[dict]]:
    groups: dict[str, list[dict]] = {}
    for r in recs:
        groups.setdefault(card_of(r, meta), []).append(r)
    return groups


def known_groups(recs: list[dict]) -> list[dict]:
    """Known observations per animal, for the Discovery Map."""
    meta = cluster_meta()
    groups = _grouped([r for r in recs if r["bucket"] == "known"], meta)
    return sorted(({"label": k, "name": _label_and_name(k, m, meta)[1], "size": len(m)} for k, m in groups.items()),
                  key=lambda g: (-g["size"], g["name"]))


def cards(recs: list[dict]) -> list[dict]:
    """Atlas cards for the observations, most detections first. `records` is for use inside the backend."""
    meta = cluster_meta()
    out = []
    for key, members in _grouped(recs, meta).items():
        label, name = _label_and_name(key, members, meta)
        buckets = Counter(r["bucket"] for r in members)
        noise = buckets["noise"] == len(members)
        sci = None if noise else scientific_name(label, name)
        lin = None if noise else lineage(label, name)
        listed = species_dict(key)
        dates = [r["created_at"] for r in members]
        upload = _upload(members)
        ref, pending = (None, False) if noise else reference(key, sci, wanted=upload is None)
        out.append({
            "key": key, "label": label, "name": name, "scientific": sci, "listed": listed is not None,
            "group": "Noise" if noise else listed["taxon"] if listed else _GROUP.get((lin or {}).get("class"), "Other"),
            "class": (lin or {}).get("class"), "is_noise": noise, "count": len(members), "buckets": {b: buckets[b] for b in BUCKETS if buckets[b]},
            "first_seen": min(dates), "last_seen": max(dates), "observation_ids": [r["id"] for r in members],
            "sites": len({r["metadata"]["site"] for r in members if r["metadata"].get("site")}),
            "elevations": [r["metadata"]["elevation"] for r in members if r["metadata"].get("elevation") is not None][-60:],
            "picture": {"upload": upload, "reference": ref, "pending": pending}, "records": members,
        })
    return sorted(out, key=lambda c: (-c["count"], c["name"]))
