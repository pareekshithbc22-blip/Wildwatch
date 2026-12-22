"""4-bucket open-set engine."""
from __future__ import annotations

from typing import Optional

import numpy as np

from .chroma_store import store
from .ecology import co_occurrence, species
from .model_labels import is_animal, same_group

BUCKETS = ["known", "unknown", "noise", "ambiguous"]

# A species from the taxonomy (ecology.py) is Known without reaching the certainty threshold when its own
# prototype is the nearest one and at least this similar. The classifier floor is needed because the
# embedding only blends taxonomy classes: a weak guess spread over other classes can still land close to
# a prototype.
KNOWN_PROTOTYPE_SIMILARITY = 0.65
KNOWN_MIN_CLASSIFIER = 0.40


def _unit(v):
    v = np.asarray(v, dtype=float)
    n = np.linalg.norm(v)
    return v / n if n else v


def fuse(preds: dict, signal: dict, eco: Optional[dict] = None, blank_image: bool = False) -> dict:
    """`eco` holds an ecological weight per modality, used only when the two name different animals.
    A blank frame counts as empty whatever the image model names."""
    out = _fuse(preds, signal, eco or {}, blank_image)
    return {**out, "blank_image": True} if blank_image else out


def _fuse(preds: dict, signal: dict, eco: dict, blank_image: bool) -> dict:
    mods = [m for m in ("image", "audio") if preds.get(m)]
    if len(mods) == 1:
        p = preds[mods[0]]
        return {"label": p["top"], "prob": p["top_prob"], "embedding": p["embedding"], "conflict": False,
                "primary": mods[0], "quality": signal[mods[0]]["quality"], "backend": p.get("backend")}
    img, aud = preds["image"], preds["audio"]
    qi, qa = signal["image"]["quality"], signal["audio"]["quality"]
    img_noise = blank_image or not is_animal(img["top"])
    aud_noise = not is_animal(aud["top"])
    emb = _unit(np.asarray(img["embedding"]) * (0.5 + qi) + np.asarray(aud["embedding"]) * (0.5 + qa)).tolist()
    if img_noise and not aud_noise:
        return {"label": aud["top"], "prob": aud["top_prob"], "embedding": aud["embedding"], "conflict": False,
                "primary": "audio", "quality": qa, "backend": aud.get("backend"), "note": "Image empty/noise; audio used"}
    if aud_noise and not img_noise:
        return {"label": img["top"], "prob": img["top_prob"], "embedding": img["embedding"], "conflict": False,
                "primary": "image", "quality": qi, "backend": img.get("backend"), "note": "Audio is background noise; image used"}
    if img_noise and aud_noise:
        p = img if not blank_image and img["top_prob"] * (0.5 + qi) >= aud["top_prob"] * (0.5 + qa) else aud
        return {"label": p["top"], "prob": p["top_prob"], "embedding": p["embedding"], "conflict": False,
                "primary": p["modality"], "quality": max(qi, qa), "backend": p.get("backend"), "note": "Both sensors: environment only"}
    if img["top"] == aud["top"]:
        prob = 1 - (1 - img["top_prob"]) * (1 - aud["top_prob"])
        return {"label": img["top"], "prob": round(prob, 4), "embedding": emb, "conflict": False,
                "primary": "both", "quality": max(qi, qa), "backend": img.get("backend")}
    if same_group(img["top"], aud["top"]):
        return {"label": img["top"], "prob": img["top_prob"], "embedding": img["embedding"], "conflict": False,
                "primary": "image", "quality": qi, "backend": img.get("backend"),
                "note": "The sound is from the same broad group; the image names the species"}
    conflict = img["top_prob"] >= 0.45 and aud["top_prob"] >= 0.45
    wi, wa = img["top_prob"] * (0.5 + qi) * eco.get("image", 1.0), aud["top_prob"] * (0.5 + qa) * eco.get("audio", 1.0)
    primary = "image" if wi >= wa else "audio"
    p = preds[primary]
    return {"label": p["top"], "prob": p["top_prob"], "embedding": emb if conflict else p["embedding"],
            "conflict": conflict, "primary": primary, "quality": signal[primary]["quality"],
            "backend": p.get("backend"), "relationship": co_occurrence(img["top"], aud["top"]) if conflict else None}


def route(fused: dict, signal: dict, settings: dict) -> dict:
    label, prob, q = fused["label"], fused["prob"], fused["quality"]
    lab = species(label)
    nearest = store.nearest_prototypes(fused["embedding"], k=3)
    top_proto = nearest[0] if nearest else {"label": None, "similarity": 0.0, "custom": False}
    sim_pred = next((n["similarity"] for n in nearest if n["label"] == label), None)
    if sim_pred is None:
        sim_pred = top_proto["similarity"] if top_proto["label"] == label else max(0.0, top_proto["similarity"] - 0.25)
    agree = top_proto["label"] == label
    certainty = round(0.45 * prob + 0.35 * sim_pred + 0.20 * q, 4)
    novelty = round(1 - top_proto["similarity"], 4)
    reasons: list[str] = []
    label_display: Optional[str] = None
    bucket: Optional[str] = None
    final_label: Optional[str] = label

    audio = signal.get("audio")
    no_bio_audio = audio is not None and audio["snr_db"] < settings["min_snr_db"] and audio["bio_activity"] < 0.05
    is_onnx_non_atlas = lab is None and fused.get("backend") == "onnx-local" and label is not None

    if (lab and lab.is_noise and prob >= 0.5) or (no_bio_audio and fused["primary"] == "audio"):
        bucket = "noise"
        reasons.append(f"Top class is {lab.common if lab else 'noise'} ({prob:.0%})" if lab and lab.is_noise
                       else f"No biological energy above the noise floor (SNR {audio['snr_db']:.1f} dB)")
    elif fused["conflict"]:
        bucket = "ambiguous"
        reasons.append("Image and audio models disagree with high confidence (cross-modal conflict)")
    elif q < settings["min_signal_quality"]:
        bucket = "ambiguous"
        reasons.append(f"Signal quality {q:.2f} below {settings['min_signal_quality']:.2f} (covariate shift)")
        img = signal.get("image")
        if img:
            reasons += img.get("issues", [])
        if audio and audio["snr_db"] < settings["min_snr_db"] + 3:
            reasons.append(f"Low acoustic SNR ({audio['snr_db']:.1f} dB)")
    elif top_proto.get("custom") and top_proto["similarity"] >= settings["known_threshold"] + 0.1:
        bucket = "known"
        final_label = top_proto["label"]
        label_display = top_proto["display"]
        reasons.append(f"Matches ecologist-verified prototype '{top_proto['display']}' (similarity {top_proto['similarity']:.2f})")
    elif is_onnx_non_atlas and fused["primary"] == "audio":
        name = label.replace("_", " ")
        if prob >= settings["known_threshold"]:
            bucket = "known"
            label_display = name
            certainty = round(0.75 * prob + 0.25 * q, 4)
            reasons.append(f"Trained ONNX audio model identified {name} ({prob:.0%} >= {settings['known_threshold']:.0%})")
        elif prob < 0.45:
            bucket = "unknown"
            reasons.append(f"Clear audio (quality {q:.2f}) but ONNX top confidence {prob:.0%} is too low")
        else:
            bucket = "ambiguous"
            label_display = name
            reasons.append(f"ONNX audio model suggests {name} ({prob:.0%}), below {settings['known_threshold']:.0%}")
    elif is_onnx_non_atlas:
        if prob >= settings["known_threshold"]:
            bucket = "known"
            final_label = label
            label_display = label
            certainty = round(0.75 * prob + 0.25 * q, 4)
            reasons.append(f"Trained ONNX image model identified {label} ({prob:.0%} >= {settings['known_threshold']:.0%})")
        elif prob < 0.45:
            bucket = "unknown"
            final_label = None
            reasons.append(f"Clear image (quality {q:.2f}) but ONNX top confidence {prob:.0%} is too low")
        else:
            bucket = "ambiguous"
            final_label = label
            label_display = label
            reasons.append(f"ONNX image model suggests {label} ({prob:.0%}), below {settings['known_threshold']:.0%}")
    elif certainty >= settings["known_threshold"] and agree:
        bucket = "known"
        reasons.append(f"Certainty {certainty:.2f} >= {settings['known_threshold']:.2f} and nearest prototype agrees")
    elif (lab and not lab.is_noise and agree and sim_pred >= KNOWN_PROTOTYPE_SIMILARITY
          and prob >= KNOWN_MIN_CLASSIFIER):
        bucket = "known"
        reasons.append(f"Matches {lab.common} in the species taxonomy: prototype similarity {sim_pred:.2f} "
                       f">= {KNOWN_PROTOTYPE_SIMILARITY:.2f} (certainty {certainty:.2f})")
    elif top_proto["similarity"] < settings["novelty_threshold"]:
        bucket = "unknown"
        final_label = None
        reasons.append(f"Clear biological signal (quality {q:.2f}) but max prototype similarity {top_proto['similarity']:.2f} < {settings['novelty_threshold']:.2f}")
    else:
        bucket = "ambiguous"
        if not agree:
            reasons.append(f"Classifier says {lab.common if lab else label} but nearest prototype is {(species(top_proto['label']).common if species(top_proto['label']) else top_proto['label'])}")
        reasons.append(f"Certainty {certainty:.2f} below Known threshold {settings['known_threshold']:.2f}")
        if audio and fused["primary"] in ("audio", "both"):
            bands = [b for b in audio["bands"] if b["kind"] == "bio" and b["activity"] > 0.08]
            if len(bands) > 1:
                reasons.append("Overlapping calls in multiple biological bands")

    if bucket in ("unknown", "noise"):
        final_label = final_label if bucket == "noise" else None
    return {
        "bucket": bucket, "label": final_label, "label_display": label_display, "reasons": reasons,
        "scores": {"classifier": round(prob, 4), "prototype_similarity": round(sim_pred, 4),
                   "nearest_similarity": top_proto["similarity"], "signal_quality": round(q, 4),
                   "certainty": certainty, "novelty": novelty, "ncm_agree": agree},
        "nearest_prototypes": nearest,
    }
