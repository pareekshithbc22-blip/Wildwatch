"""Explicit 4-way triage: Known, Ambiguous, Unfamiliar / Novel, Environmental Noise.

`open_set.route` decides from model confidence, prototype similarity (NCM) and signal quality. This step then
weighs what that cannot see: how much of the audio model's belief sits on non-animal sounds, and the measured
sidecar metrics (HPSS, spectral entropy, cadence, blur, occlusion). A Known result is never demoted for a poor
sidecar reading: it gets a caution instead. If anything here fails, the routed bucket stands.
"""
from __future__ import annotations

from typing import Optional

from .ecology import species
from .model_labels import display_name, is_animal, non_animal_share
from .open_set import route

NAMES = {"known": "Known", "ambiguous": "Ambiguous", "unknown": "Unfamiliar / Novel", "noise": "Environmental Noise"}

NOISE_SHARE = 0.70          # the audio model is sure this is not an animal
NOISE_SHARE_MIN = 0.35      # it is undecided, so the acoustic measurements settle it
MIN_ANIMAL_CANDIDATE = 0.10
STEADY_ENTROPY = 0.75       # 1.0 is energy spread evenly over all frequencies, as in rain
RESIDUAL_SHARE = 0.50
MOTION_BLUR = 0.50
SUBJECT_SHARPNESS = 0.15
BLANK_CONTRAST, BLANK_EDGES = 0.06, 1e-5


def _block(enrichment: Optional[dict], modality: str, name: str) -> dict:
    b = ((enrichment or {}).get(modality) or {}).get(name) or {}
    return b if b.get("ok") else {}


def noise_signs(enrichment: Optional[dict], signal: dict, settings: dict) -> list[str]:
    """What in the sound itself looks like background rather than a call. Two signs count as noise-like."""
    cad, bm, hp = (_block(enrichment, "audio", k) for k in ("cadence", "band_metrics", "hpss"))
    a = signal.get("audio") or {}
    signs = []
    if cad.get("pattern") == "continuous":
        signs.append("one continuous sound with no separate calls")
    if (bm.get("spectral_entropy") or 0) >= STEADY_ENTROPY:
        signs.append(f"energy spread over all frequencies (entropy {bm['spectral_entropy']:.2f})")
    if (hp.get("residual_share") or 0) >= RESIDUAL_SHARE:
        signs.append(f"mostly neither tonal nor click-like ({hp['residual_share']:.0%} residual)")
    if a.get("snr_db") is not None and a["snr_db"] < settings["min_snr_db"]:
        signs.append(f"barely above the noise floor (SNR {a['snr_db']:.1f} dB)")
    return signs


def image_problems(enrichment: Optional[dict]) -> list[str]:
    crop, sharp, col = (_block(enrichment, "image", k) for k in ("crop_consistency", "sharpness", "colour"))
    out = []
    if "occluded_or_off_centre" in crop.get("flags", []):
        out.append("the subject is occluded or off centre")
    if "framing_bias" in crop.get("flags", []):
        out.append("the background explains the result better than the subject")
    if (sharp.get("motion_blur") or 0) >= MOTION_BLUR:
        out.append(f"motion blur {sharp['motion_blur']:.2f}")
    if sharp.get("subject_sharpness") is not None and sharp["subject_sharpness"] < SUBJECT_SHARPNESS:
        out.append(f"the subject is out of focus (sharpness {sharp['subject_sharpness']:.2f})")
    if col.get("exposure") in ("under", "over"):
        out.append(f"the frame is {col['exposure']}-exposed")
    return out


def is_blank(enrichment: Optional[dict]) -> bool:
    """A frame with nothing in it. The image model has no class for that and would name an animal anyway."""
    col, sharp = _block(enrichment, "image", "colour"), _block(enrichment, "image", "sharpness")
    return bool(col and sharp) and col["contrast"] < BLANK_CONTRAST and sharp["edge_energy"] < BLANK_EDGES


def _to_noise(r: dict, label: Optional[str], reason: str) -> None:
    if is_animal(label):
        label = None
    r.update(bucket="noise", label=label, label_display=None if species(label) else display_name(label) or "Background noise",
             reasons=[reason])


def _refine(r: dict, fused: dict, signal: dict, settings: dict, preds: dict, enrichment: Optional[dict]) -> dict:
    primary, top = fused["primary"], fused["label"]
    custom = str(r["label"] or "").startswith("custom_")      # a reviewer's own prototype matched
    if fused.get("blank_image") and primary == "image":
        _to_noise(r, "empty_frame", "The frame is blank: it has almost no contrast and no edges")
    elif primary == "audio" and _block(enrichment, "audio", "hpss").get("character") == "silent":
        _to_noise(r, "silence", "The recording is silent")      # the audio model has no class for that either
    elif primary == "audio" and preds.get("audio") and not custom:
        share = non_animal_share(preds["audio"])
        signs = noise_signs(enrichment, signal, settings)
        undecided = share >= NOISE_SHARE_MIN and r["bucket"] != "known"
        if r["bucket"] == "noise":
            _to_noise(r, r["label"], r["reasons"][0])
        elif not is_animal(top) and share >= NOISE_SHARE:
            _to_noise(r, top, f"The audio model hears a non-animal sound: {display_name(top)} "
                              f"({share:.0%} of its confidence is on non-animal classes)")
            r["scores"]["certainty"] = round(share, 4)
        elif not is_animal(top) or undecided:
            if len(signs) >= 2:
                _to_noise(r, top, f"The audio model is undecided ({share:.0%} on non-animal classes) and the sound "
                                  f"is noise-like: {'; '.join(signs)}")
            else:
                animal = next((x for x in preds["audio"].get("ranked", [])
                               if is_animal(x["label"]) and x["prob"] >= MIN_ANIMAL_CANDIDATE), None)
                label = animal["label"] if animal else None
                rival = (f"{display_name(top)} ({fused['prob']:.0%})" if not is_animal(top)
                         else f"non-animal sounds ({share:.0%})")
                r.update(bucket="ambiguous", label=label, label_display=None if species(label) else display_name(label),
                         reasons=[f"The audio model cannot separate {rival} from "
                                  f"{display_name(label) + ' (' + format(animal['prob'], '.0%') + ')' if animal else 'an animal call'}",
                                  "The sound itself is not clearly background noise"])
        elif r["bucket"] == "unknown" and len(signs) >= 3:
            _to_noise(r, None, f"No class fits and the sound is noise-like: {'; '.join(signs)}")
    elif primary == "image" and r["bucket"] == "unknown":
        problems = image_problems(enrichment)
        if problems:
            r.update(bucket="ambiguous", label=top, label_display=None if species(top) else display_name(top),
                     reasons=[f"Low confidence ({fused['prob']:.0%}) may come from the photo rather than a new species: "
                              + "; ".join(problems)])
    if r["bucket"] == "known":
        r["cautions"] = _cautions(fused, signal, settings, enrichment)
    return r


def _cautions(fused: dict, signal: dict, settings: dict, enrichment: Optional[dict]) -> list[str]:
    out = []
    if fused["primary"] in ("image", "both"):
        out += [f"Photo: {p}" for p in image_problems(enrichment)]
    if fused["primary"] in ("audio", "both"):
        out += [f"Sound: {s}" for s in noise_signs(enrichment, signal, settings)]
        if _block(enrichment, "audio", "band_metrics").get("overlapping_calls"):
            out.append("Sound: more than one band is active at once, so other animals may be calling too")
    return out


def classify(fused: dict, signal: dict, settings: dict, preds: dict, enrichment: Optional[dict] = None) -> dict:
    """`open_set.route` followed by the sidecar rules. Same return shape as `route`, plus `cautions`."""
    routed = {**route(fused, signal, settings), "cautions": []}
    try:
        return _refine({**routed, "scores": dict(routed["scores"])}, fused, signal, settings, preds, enrichment)
    except Exception as e:  # noqa: BLE001
        print(f"[WildWatch] Triage refinement skipped: {type(e).__name__}: {e}")
        return routed


# ------------------------------------------------------------- explanation
def _evidence(rec: dict, settings: dict) -> list[dict]:
    rows: list[dict] = []
    s, enr = rec["scores"], rec.get("enrichment")

    def add(check: str, value: str, reading: str, good: Optional[bool] = None) -> None:
        rows.append({"check": check, "value": value, "reading": reading, "ok": good})

    known = settings["known_threshold"]
    add("Model confidence", f"{s['classifier']:.0%}", "high" if s["classifier"] >= known else
        "moderate" if s["classifier"] >= 0.45 else "low", s["classifier"] >= known)
    add("Prototype similarity (NCM)", f"{s['nearest_similarity']:.2f}",
        f"{'above' if s['nearest_similarity'] >= settings['novelty_threshold'] else 'below'} the novelty threshold "
        f"{settings['novelty_threshold']:.2f}", s["nearest_similarity"] >= settings["novelty_threshold"])
    add("Signal quality", f"{s['signal_quality']:.2f}", "usable" if s["signal_quality"] >= settings["min_signal_quality"]
        else "poor", s["signal_quality"] >= settings["min_signal_quality"])
    if rec["predictions"].get("audio"):
        share = non_animal_share(rec["predictions"]["audio"])
        add("Non-animal share", f"{share:.0%}", "of the audio model's confidence", share < NOISE_SHARE_MIN)
        hp, bm, cad = (_block(enr, "audio", k) for k in ("hpss", "band_metrics", "cadence"))
        if hp:
            add("HPSS", f"{hp['harmonic_share']:.0%} tonal / {hp['percussive_share']:.0%} click-like",
                f"{hp['character']} sound", hp["residual_share"] < RESIDUAL_SHARE)
        if bm.get("spectral_entropy") is not None:
            e = bm["spectral_entropy"]
            add("Spectral entropy", f"{e:.2f}", "spread like noise" if e >= STEADY_ENTROPY else "concentrated in some bands",
                e < STEADY_ENTROPY)
        if cad:
            add("Cadence", f"{cad['bursts']} bursts", f"{cad['pattern']} pattern", cad["pattern"] != "continuous")
    if rec["predictions"].get("image"):
        sh, cr = _block(enr, "image", "sharpness"), _block(enr, "image", "crop_consistency")
        if sh:
            blur = sh["motion_blur"]
            add("Blur", f"sharpness {sh['sharpness']:.2f}, motion {blur:.2f}",
                "motion blur" if blur >= MOTION_BLUR else "soft" if sh["sharpness"] < 0.35 else "sharp",
                blur < MOTION_BLUR and sh["sharpness"] >= 0.35)
        if cr:
            add("Occlusion", f"centre match {cr['centre_similarity']:.2f}",
                "; ".join(f.replace("_", " ") for f in cr["flags"]) or "subject is clear", cr["consistent"])
    return rows


_SUMMARY = {
    "known": "The evidence points to one species the system knows.",
    "ambiguous": "There is a likely candidate, but the evidence is too weak or contradictory to accept it.",
    "unknown": "The signal is clear, but it does not match any species the system knows.",
    "noise": "There is no sign of an animal in this observation.",
}


def explain(rec: dict, settings: dict) -> dict:
    """The `triage` field: the bucket under its display name with the evidence behind it. Works on old records too."""
    reviewed = rec["review"]["status"] in ("verified", "relabelled")
    out = {"bucket": NAMES[rec["bucket"]], "key": rec["bucket"], "decided_by": "reviewer" if reviewed else "automatic",
           "summary": f"A reviewer placed this in {NAMES[rec['bucket']]}." if reviewed else _SUMMARY[rec["bucket"]],
           "reasons": rec["reasons"], "cautions": rec.get("cautions") or [], "evidence": []}
    try:
        out["evidence"] = _evidence(rec, settings)
    except Exception as e:  # noqa: BLE001
        out["error"] = f"{type(e).__name__}: {e}"[:200]
    return out
