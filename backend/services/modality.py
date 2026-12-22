"""How image and audio are combined: what was missing, whether they agree, and which one leads when they do not."""
from __future__ import annotations

from .eco_prior import ecological_prior
from .ecology import co_occurrence
from .model_labels import display_name, is_animal, same_group

STATUSES = ("audio_only", "image_only", "multimodal_agree", "multimodal_conflict")


def ecological_weights(preds: dict, signal: dict, md: dict) -> dict[str, float]:
    """0.5 to 1.0 per modality: how well the place and time suit what each model named. Only used when both named
    an animal that has a reference, since a missing reference says nothing about plausibility."""
    if not (preds.get("image") and preds.get("audio")):
        return {}
    try:
        hz = (signal.get("audio") or {}).get("dominant_hz")
        fit = {"image": ecological_prior(preds["image"]["top"], md)["score"],
               "audio": ecological_prior(preds["audio"]["top"], md, hz)["score"]}
    except Exception:  # noqa: BLE001
        return {}
    if any(v is None for v in fit.values()):
        return {}
    return {m: round(0.5 + 0.5 * v, 3) for m, v in fit.items()}


def resolve(rec: dict) -> dict:
    """{"modality_status", "conflict_resolution"} worked out from a finished record, so old records get them too."""
    preds, fusion = rec["predictions"], rec["fusion"]
    got = [m for m in ("image", "audio") if preds.get(m)]
    factors = ecological_weights(preds, rec["signal"], rec["metadata"])
    blank = {"image"} if fusion.get("blank_image") else set()
    candidates = []
    for m in got:
        p, q = preds[m], (rec["signal"].get(m) or {}).get("quality") or 0.0
        candidates.append({"modality": m, "label": p["top"], "name": display_name(p["top"]), "confidence": p["top_prob"],
                           "signal_quality": q, "is_animal": m not in blank and is_animal(p["top"]),
                           "ecological_weight": factors.get(m),
                           "weight": round(p["top_prob"] * (0.5 + q) * factors.get(m, 1.0), 3)})
    out = {"method": "", "explanation": "", "received": got, "used": fusion.get("primary"), "leading": None,
           "relationship": None, "ecological_weighting_applied": False, "candidates": candidates}

    def done(status: str, method: str, text: str, **more) -> dict:
        return {"modality_status": status, "conflict_resolution": {**out, "method": method, "explanation": text, **more}}

    if len(got) == 1:
        m, other = got[0], "audio" if got[0] == "image" else "image"
        thing = "recording" if other == "audio" else "photo"
        why = f"The {thing} could not be read" if (rec.get("unreadable") or {}).get(other) else f"No {thing} was supplied"
        return done(f"{m}_only", "missing_modality",
                    f"{why}, so the result rests on the {m} model "
                    f"alone. Nothing cross-checks it, and the certainty is not raised to make up for that.",
                    leading=preds[m]["top"])
    img, aud = candidates
    if not img["is_animal"] and not aud["is_animal"]:
        return done("multimodal_agree", "background_only", "Neither the photo nor the recording holds an animal.")
    if img["is_animal"] != aud["is_animal"]:
        lead, idle = (img, aud) if img["is_animal"] else (aud, img)
        silent = ((((rec.get("enrichment") or {}).get("audio") or {}).get("hpss")) or {}).get("character") == "silent"
        seen = ("the frame is empty" if idle["modality"] == "image" else "the recording is silent" if silent
                else f"the recording holds only {idle['name'].lower()}")
        return done(f"{lead['modality']}_only", "background_only",
                    f"Both files were supplied, but {seen}. That neither supports nor contradicts the "
                    f"{lead['modality']} result, so {lead['name']} rests on the {lead['modality']} model alone.",
                    leading=lead["label"])
    if img["label"] == aud["label"]:
        return done("multimodal_agree", "agreement", f"The photo and the recording both point to {img['name']}, so their "
                    f"confidence is combined.", leading=img["label"])
    if same_group(img["label"], aud["label"]):
        return done("multimodal_agree", "group_agreement",
                    f"The audio model only names a broad group ({aud['name']}), and {img['name']} belongs to it. The photo "
                    f"decides the species, and its confidence is not raised.", leading=img["label"])
    lead = next((c for c in candidates if c["modality"] == fusion.get("primary")), max(candidates, key=lambda c: c["weight"]))
    other = aud if lead is img else img
    rel = co_occurrence(img["label"], aud["label"])
    how = (f"{lead['name']} leads with weight {lead['weight']:.2f} against {other['weight']:.2f} for {other['name']} "
           f"(confidence x signal quality{' x ecological fit' if factors else ''}).")
    if factors:
        how += (f" Ecological fit for this place and time: {lead['name']} {lead['ecological_weight']:.2f}, "
                f"{other['name']} {other['ecological_weight']:.2f}.")
    else:
        how += " Ecological fit was not used, because at least one of the two has no range or habitat reference or no field data."
    if rel in ("predator-prey", "predator-alarm"):
        how += " These two are known to occur together (an alarm call near a predator), so both may be right."
    if rec["conflict"]:
        held = "a reviewer decided" if rec["review"]["status"] in ("verified", "relabelled") else "the observation is held for review"
        text = f"Both models are confident but name different animals, so {held}. {how}"
    else:
        text = f"The two models name different animals, but at least one is unsure, so the weaker one is set aside. {how}"
    return done("multimodal_conflict", "held_for_review" if rec["conflict"] else "weighted", text, leading=lead["label"],
                relationship=rel, ecological_weighting_applied=bool(factors))


def attach(rec: dict) -> None:
    try:
        rec.update(resolve(rec))
    except Exception as e:  # noqa: BLE001
        both = rec["modality"] == "both"
        rec["modality_status"] = ("multimodal_conflict" if rec["conflict"] else "multimodal_agree") if both \
            else f"{rec['modality']}_only"
        rec["conflict_resolution"] = {"method": "unavailable", "explanation": f"Could not be worked out: {type(e).__name__}",
                                      "received": [], "used": None, "leading": None, "relationship": None,
                                      "ecological_weighting_applied": False, "candidates": []}
