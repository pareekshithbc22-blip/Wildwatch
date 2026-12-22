"""Biological taxonomy for every species WildWatch recognises, plus family traits.

Classification follows standard references (IUCN Red List / IOC World Bird List / MSW3).
For unknown detections, `taxonomy_for` estimates the closest family from the nearest
known prototypes and the acoustic profile, so reviewers can see where a novel
organism probably sits in the tree of life.
"""
from __future__ import annotations

from typing import Optional

from .ecology import IUCN_LABEL, SPECIES, species
from .lineages import FAMILY_COMMON, LINEAGES
from .model_labels import scientific_name

UNDETERMINED = "Unknown / Undetermined"
RANKS = ["kingdom", "phylum", "class", "order", "family", "genus", "species"]

# id -> (class, order, family, genus)
_TREE: dict[str, tuple[str, str, str, str]] = {
    "nilgiri_tahr": ("Mammalia", "Artiodactyla", "Bovidae", "Nilgiritragus"),
    "gaur": ("Mammalia", "Artiodactyla", "Bovidae", "Bos"),
    "sambar": ("Mammalia", "Artiodactyla", "Cervidae", "Rusa"),
    "indian_leopard": ("Mammalia", "Carnivora", "Felidae", "Panthera"),
    "bengal_tiger": ("Mammalia", "Carnivora", "Felidae", "Panthera"),
    "dhole": ("Mammalia", "Carnivora", "Canidae", "Cuon"),
    "nilgiri_langur": ("Mammalia", "Primates", "Cercopithecidae", "Semnopithecus"),
    "asian_elephant": ("Mammalia", "Proboscidea", "Elephantidae", "Elephas"),
    "nilgiri_laughingthrush": ("Aves", "Passeriformes", "Leiothrichidae", "Montecincla"),
    "nilgiri_flycatcher": ("Aves", "Passeriformes", "Muscicapidae", "Eumyias"),
    "malabar_whistling_thrush": ("Aves", "Passeriformes", "Muscicapidae", "Myophonus"),
    "red_whiskered_bulbul": ("Aves", "Passeriformes", "Pycnonotidae", "Pycnonotus"),
    "indian_peafowl": ("Aves", "Galliformes", "Phasianidae", "Pavo"),
    "greater_flamingo": ("Aves", "Phoenicopteriformes", "Phoenicopteridae", "Phoenicopterus"),
    "western_reef_heron": ("Aves", "Pelecaniformes", "Ardeidae", "Egretta"),
}

CLASS_COMMON = {"Mammalia": "Mammals", "Aves": "Birds", "Amphibia": "Amphibians", "Reptilia": "Reptiles",
                "Actinopterygii": "Ray-finned fishes", "Elasmobranchii": "Sharks and rays", "Insecta": "Insects",
                "Malacostraca": "Crabs, lobsters and relatives", "Bivalvia": "Bivalves", "Cephalopoda": "Squid and octopuses",
                "Asteroidea": "Starfish", "Scyphozoa": "Jellyfish"}

# Families, including reference families used only for novel-organism predictions.
FAMILIES: dict[str, dict] = {
    "Felidae": {"common": "Cats", "class": "Mammalia", "order": "Carnivora", "diet": "Carnivore (hypercarnivore)",
                "traits": "Stalk-and-ambush predators with retractable claws; mostly solitary and territorial."},
    "Canidae": {"common": "Dogs and wild dogs", "class": "Mammalia", "order": "Carnivora", "diet": "Carnivore",
                "traits": "Cursorial pack hunters; dholes coordinate long chases and whistle to keep contact."},
    "Bovidae": {"common": "Wild cattle, goats and antelopes", "class": "Mammalia", "order": "Artiodactyla",
                "diet": "Herbivore (grazer / browser)",
                "traits": "Ruminants with permanent unbranched horns; key prey base for large carnivores."},
    "Cervidae": {"common": "Deer", "class": "Mammalia", "order": "Artiodactyla", "diet": "Herbivore (browser)",
                 "traits": "Ruminants whose males shed and regrow antlers yearly; alarm 'bell' calls warn of predators."},
    "Cercopithecidae": {"common": "Old World monkeys", "class": "Mammalia", "order": "Primates",
                        "diet": "Folivore / frugivore",
                        "traits": "Arboreal troop-living primates; langurs digest leaves with a multi-chambered stomach."},
    "Elephantidae": {"common": "Elephants", "class": "Mammalia", "order": "Proboscidea", "diet": "Herbivore (megaherbivore)",
                     "traits": "Ecosystem engineers that open forest paths and disperse seeds; low-frequency rumbles carry kilometres."},
    "Leiothrichidae": {"common": "Laughingthrushes", "class": "Aves", "order": "Passeriformes",
                       "diet": "Insectivore / frugivore",
                       "traits": "Noisy, social understorey birds; the sky-island Montecincla genus is endemic to the Western Ghats."},
    "Muscicapidae": {"common": "Old World flycatchers and chats", "class": "Aves", "order": "Passeriformes",
                     "diet": "Insectivore",
                     "traits": "Small perch-and-sally insect hunters with rich song; many are montane forest specialists."},
    "Pycnonotidae": {"common": "Bulbuls", "class": "Aves", "order": "Passeriformes", "diet": "Frugivore / insectivore",
                     "traits": "Adaptable songbirds of edges and plantations; important seed dispersers."},
    "Phasianidae": {"common": "Pheasants, peafowl and junglefowl", "class": "Aves", "order": "Galliformes",
                    "diet": "Omnivore", "traits": "Ground-dwelling birds with loud dawn and dusk calls; strong sexual dimorphism."},
    "Phoenicopteridae": {"common": "Flamingos", "class": "Aves", "order": "Phoenicopteriformes",
                         "diet": "Filter feeder", "traits": "Colonial wetland birds that filter algae and crustaceans."},
    "Ardeidae": {"common": "Herons and egrets", "class": "Aves", "order": "Pelecaniformes", "diet": "Piscivore",
                 "traits": "Long-legged wading birds that hunt fish and crabs in shallow water."},
    # reference families (no trained class yet)
    "Rhacophoridae": {"common": "Bush and shrub frogs", "class": "Amphibia", "order": "Anura", "diet": "Insectivore",
                      "traits": "Mostly arboreal frogs; Western Ghats Raorchestes call at night with high trills "
                                "and many species are still undescribed.", "reference": True},
    "Ranidae": {"common": "True frogs", "class": "Amphibia", "order": "Anura", "diet": "Insectivore",
                "traits": "Stream and wetland frogs with strong hind legs and pulsed advertisement calls.", "reference": True},
}


def lineage(sid: Optional[str], display: Optional[str] = None) -> Optional[dict]:
    """Full lineage of a reference species, or as far down as a trained class is certain. None when nothing is known."""
    s = species(sid)
    if s and sid in _TREE:
        cls, order, fam, genus = _TREE[sid]
        return {"kingdom": "Animalia", "phylum": "Chordata", "class": cls, "order": order, "family": fam,
                "genus": genus, "species": s.scientific, "scientific": s.scientific, "common": s.common}
    sci = scientific_name(sid, display)
    if not sci or sci not in LINEAGES:
        return None
    phylum, cls, order, fam, genus = LINEAGES[sci]
    text = (display or sid).removeprefix("custom_").replace("_", " ")
    return {"kingdom": "Animalia", "phylum": phylum, "class": cls, "order": order, "family": fam, "genus": genus,
            "species": sci if " " in sci else None, "scientific": sci, "common": text[:1].upper() + text[1:]}


def family_of(sid: Optional[str]) -> Optional[str]:
    return (lineage(sid) or {}).get("family")


def family_info(name: Optional[str], cls: Optional[str] = None, order: Optional[str] = None) -> Optional[dict]:
    if name in FAMILIES:
        return FAMILIES[name]
    if not name:
        return None
    return {"common": FAMILY_COMMON.get(name, name), "class": cls, "order": order, "diet": None, "traits": None}


def _predict_family(rec: dict) -> Optional[dict]:
    """Closest family for a novel detection, from prototype neighbours and the acoustic profile."""
    votes: dict[str, float] = {}
    basis = []
    for n in rec.get("nearest_prototypes") or []:
        fam = family_of(n.get("label"))
        if fam in FAMILIES:
            votes[fam] = votes.get(fam, 0.0) + max(0.0, float(n.get("similarity") or 0))
    a = (rec.get("signal") or {}).get("audio") or {}
    md = rec.get("metadata") or {}
    hz = a.get("dominant_hz") or 0
    if rec.get("modality") == "audio" and 1800 <= hz <= 6500 and md.get("time_of_day") in ("night", "dusk"):
        votes["Rhacophoridae"] = votes.get("Rhacophoridae", 0.0) + 1.2
        basis.append(f"night-time high trill at {hz / 1000:.1f} kHz fits a bush-frog call")
    if not votes:
        return None
    total = sum(votes.values()) or 1.0
    ranked = sorted(votes.items(), key=lambda kv: kv[1], reverse=True)
    fam, v = ranked[0]
    if not basis:
        basis.append("closest known prototypes in the embedding space belong to this family")
    f = FAMILIES[fam]
    return {"family": fam, "common": f["common"], "order": f["order"], "class": f["class"],
            "confidence": round(v / total, 2), "basis": "; ".join(basis),
            "alternatives": [{"family": k, "share": round(x / total, 2)} for k, x in ranked[1:3]]}


def _model_guess(rec: dict) -> Optional[dict]:
    """Lineage of the model's best guess down to family, when that guess is outside the reference species.

    The prototypes only cover the reference species, so they would put an unfamiliar frog next to a mammal."""
    fusion = rec.get("fusion") or {}
    if fusion.get("label") in SPECIES:
        return None
    lin = lineage(fusion.get("label"))
    return lin and {**lin, "genus": None, "species": None, "scientific": None, "common": None}


def closest_parent(rec: dict) -> tuple[Optional[dict], Optional[dict]]:
    """(lineage, prediction) for an organism without a lineage of its own: the closest group it can be put under."""
    guess = _model_guess(rec)
    if guess:
        fam = guess["family"]
        prob = float((rec.get("fusion") or {}).get("prob") or 0)
        return guess, None if not fam else {
            "family": fam, "common": family_info(fam)["common"], "order": guess["order"], "class": guess["class"],
            "confidence": round(prob, 2), "basis": "family of the model's best guess, which was too weak to accept",
            "alternatives": []}
    pred = _predict_family(rec)
    if not pred:
        return None, None
    return {"kingdom": "Animalia", "phylum": "Chordata", "class": pred["class"], "order": pred["order"],
            "family": pred["family"], "genus": None, "species": None, "scientific": None, "common": None}, pred


def taxonomy_for(rec: dict) -> Optional[dict]:
    """Taxonomy block for the result card."""
    b = rec.get("bucket")
    if b == "noise":
        return None
    lin = lineage(rec.get("label"), rec.get("label_display")) if b in ("known", "ambiguous") else None
    pred = None
    if not lin:
        lin, pred = closest_parent(rec)
    elif b == "ambiguous":
        pred = _predict_family(rec)
    out = {"status": {"known": "known", "ambiguous": "ambiguous"}.get(b, "novel"), "lineage": lin,
           "family_info": family_info(lin["family"], lin["class"], lin["order"]) if lin else None}
    return out if b == "known" and not pred else {**out, "predicted": pred}


def _node(lin: Optional[dict]) -> tuple:
    return tuple((lin or {}).get(k) for k in ("class", "order", "family"))


def tree(cards: list[dict]) -> dict:
    """Class → Order → Family → Genus → Species tree holding every detection of an animal.

    `cards` are the atlas cards. A detection without an exact place goes under the closest group that is known, in an
    "Unknown / Undetermined" family, order or class. Noise is not an organism, so it is counted but not placed."""
    rows: list[dict] = []
    by_label = {c["key"]: c for c in cards}

    def add(card: Optional[dict], lin: Optional[dict], recs: list[dict], sid: Optional[str] = None, estimated: bool = False) -> None:
        s = SPECIES.get(sid) if sid else None
        n = {b: sum(1 for r in recs if r["bucket"] == b) for b in ("known", "ambiguous", "unknown")}
        cls, order, fam = _node(lin)
        lin = lin or {}
        anonymous = card is not None and card["label"] is None
        rows.append({
            "id": s.id if s else f"{card['key']}@{cls}/{order}/{fam}", "key": s.id if s else card["key"],
            "common": s.common if s else UNDETERMINED if anonymous else card["name"],
            "scientific": lin.get("scientific"), "class": cls, "order": order, "family": fam, "genus": lin.get("genus"),
            "iucn": s.iucn if s else None, "iucn_label": IUCN_LABEL[s.iucn] if s else None, "endemic": bool(s and s.endemic),
            "detections": n["known"], "ambiguous": n["ambiguous"], "novel": n["unknown"],
            "unconfirmed": bool(recs) and (not n["known"] or not fam or estimated), "estimated": estimated,
            "observation_ids": [r["id"] for r in sorted(recs, key=lambda r: r["created_at"], reverse=True)],
            "elev_range": list(s.elev) if s else [], "habitats": s.habitats if s else [], "active": s.active if s else [],
            "picture": card["picture"] if card else None,
            "novel_ids": [r["id"] for r in recs if r["bucket"] == "unknown"]})

    for sid in _TREE:
        card = by_label.get(sid)
        add(card, lineage(sid), card["records"] if card else [], sid)
    for card in cards:
        if card["is_noise"] or card["key"] in _TREE:
            continue
        recs = [r for r in card["records"] if r["bucket"] != "noise"]
        lin = lineage(card["label"], card["name"]) if card["label"] else None
        if lin:
            add(card, lin, recs)
            continue
        places: dict[tuple, tuple[Optional[dict], list[dict]]] = {}
        for r in recs:      # nothing says these are one animal, so each goes to its own closest group
            near = closest_parent(r)[0]
            places.setdefault(_node(near), (near, []))[1].append(r)
        if card["label"] and places:     # a reviewer named it, so it stays together where most of it belongs
            near = max(places.values(), key=lambda p: len(p[1]))[0]
            places = {_node(near): (near, recs)}
        for near, members in places.values():
            add(card, near, members, estimated=True)

    nodes: dict[tuple, list[dict]] = {(f["class"], f["order"], name): [] for name, f in FAMILIES.items()}
    for row in rows:
        nodes.setdefault((row["class"], row["order"], row["family"]), []).append(row)
    fams = []
    for (cls, order, fam), members in nodes.items():
        if not members:
            continue
        lo = min((m["elev_range"][0] for m in members if m["elev_range"]), default=None)
        hi = max((m["elev_range"][1] for m in members if m["elev_range"]), default=None)
        hab = list(dict.fromkeys(h for m in members for h in m["habitats"]))
        act = {a for m in members for a in m["active"]}
        novel_ids = [i for m in members for i in m["novel_ids"]]
        info = family_info(fam) or {"common": "Family not confirmed" if order else "Order and family not confirmed" if cls
                                    else "No closer group could be estimated", "diet": None, "traits": None}
        fams.append({**info, "id": f"{cls}/{order}/{fam}", "family": fam or UNDETERMINED, "class": cls or UNDETERMINED,
                     "order": order or UNDETERMINED, "determined": fam is not None,
                     "class_common": CLASS_COMMON.get(cls, cls or "Not placed"), "species": [m["id"] for m in members],
                     "detections": sum(m["detections"] for m in members), "ambiguous_detections": sum(m["ambiguous"] for m in members),
                     "novel_detections": sum(m["novel"] for m in members), "novel_ids": novel_ids[:50],
                     "elev_range": [lo, hi] if lo is not None else None, "habitats": hab,
                     "active": [a for a in ("dawn", "day", "dusk", "night") if a in act]})
    fams.sort(key=lambda f: (f["class"] == UNDETERMINED, not f["determined"]))
    return {"species": rows, "families": fams, "placed": sum(len(m["observation_ids"]) for m in rows),
            "noise": sum(c["buckets"].get("noise", 0) for c in cards),
            "unplaced_unknowns": sum(m["novel"] for m in rows if m["class"] is None)}
