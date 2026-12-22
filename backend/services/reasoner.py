"""Local ecological reasoner: plausibility verdict, cross-modal conflict resolution and a
plain-English investigation brief, generated 100% on this machine from the structured species
metadata (ecology.py) and the ChromaDB prototype evidence. No external API is called."""
from __future__ import annotations

import time

from .ecology import IUCN_LABEL, co_occurrence, species


def build_case(obs: dict) -> dict:
    """Structured evidence the local reasoner works from (also exported in reports)."""
    md = obs["metadata"]
    preds = {}
    for m in ("image", "audio"):
        p = obs["predictions"].get(m)
        if p:
            s = species(p["top"])
            preds[m] = {"species": s.common if s else p["top"], "scientific": s.scientific if s else None,
                        "confidence": p["top_prob"], "signal_quality": obs["signal"].get(m, {}).get("quality")}
    lab = species(obs.get("label"))
    return {
        "observation_id": obs["id"],
        "bucket": obs["bucket"],
        "predicted_species": lab.common if lab else obs.get("label_display"),
        "ecologist_defined_taxon": bool(obs.get("label_display") and not lab),
        "scientific_name": lab.scientific if lab else None,
        "iucn_status": IUCN_LABEL.get(lab.iucn) if lab and not lab.is_noise else None,
        "endemic_to_western_ghats": lab.endemic if lab else None,
        "combined_certainty": obs["scores"]["certainty"],
        "prototype_similarity": obs["scores"]["prototype_similarity"],
        "modality_predictions": preds,
        "modality_conflict": obs["conflict"],
        "location": {"lat": md.get("lat"), "lon": md.get("lon"), "elevation_m": md.get("elevation"),
                     "habitat": md.get("habitat")},
        "time_of_day": md.get("time_of_day"),
        "rule_checks": obs["plausibility"].get("checks", []),
    }



def _reason(case: dict, obs: dict) -> dict:
    bucket = case["bucket"]
    plaus = obs["plausibility"]
    score = plaus.get("score")
    loc = case["location"]
    where_s = ""
    if loc.get("habitat"):
        where_s += f" in {loc['habitat'].lower()}"
    if loc.get("elevation_m") is not None:
        where_s += f" at {loc['elevation_m']:,.0f} m"
    when = (" at night" if case['time_of_day'] == "night" else f" during the {case['time_of_day']}" if case['time_of_day'] == "day" else f" at {case['time_of_day']}") if case.get("time_of_day") else ""
    actions: list[str] = []
    conflict_res = None

    if obs["conflict"]:
        a = obs["predictions"]["audio"]["top"]; i = obs["predictions"]["image"]["top"]
        sa, si = species(a), species(i)
        rel = co_occurrence(i, a)
        if rel in ("predator-prey", "predator-alarm"):
            conflict_res = {"type": "Ecological co-occurrence",
                            "explanation": f"The image shows {si.common} while the audio is dominated by "
                                           f"{sa.common}. {sa.common} is known to vocalise when a large "
                                           f"predator such as {si.common} moves nearby, so both detections "
                                           f"are likely true and describe one event."}
            actions.append(f"Keep both labels and log a {si.common}–{sa.common} interaction event")
        elif sa and sa.is_noise or si and si.is_noise:
            conflict_res = {"type": "Sensor mismatch",
                            "explanation": "One sensor captured only environmental noise while the other "
                                           "registered an animal. Trust the higher-quality modality and "
                                           "check sensor placement and trigger timing."}
            actions.append("Check microphone / camera trigger synchronisation")
        else:
            conflict_res = {"type": "Unresolved disagreement",
                            "explanation": f"Image ({si.common if si else i}) and audio "
                                           f"({sa.common if sa else a}) do not share a known ecological "
                                           f"link. This is more consistent with a sensor mismatch or a "
                                           f"misclassification in one modality."}
            actions.append("Send to ecologist review with both media")

    if bucket == "noise":
        verdict, brief = "Not applicable", (
            f"No biological signal was detected{where_s}{when}. The recording or frame is dominated by "
            f"{(species(obs.get('label')).common if species(obs.get('label')) else obs.get('label_display') or 'background noise').lower()} "
            "and was filtered out of the species pipeline so it does not consume reviewer time.")
        actions.append("Auto-archive; no review needed")
        if obs.get("label") == "noise_chainsaw":
            actions.insert(0, "Possible illegal logging: alert the range forest officer")
            brief += " The acoustic signature matches a chainsaw or engine, which is an anthropogenic threat signal."
    elif bucket == "unknown":
        verdict = "Plausible" if (score is None or score > 0.5) else "Questionable"
        near = obs.get("nearest_prototypes", [])
        nearest = species(near[0]["label"]).common if near and species(near[0]["label"]) else "any known class"
        brief = (f"A clear biological signal was recorded{where_s}{when}, but its embedding is far from every "
                 f"known prototype (closest: {nearest}, similarity {case['prototype_similarity']:.2f}). "
                 "It was not force-classified. "
                 + (f"It groups with {obs['cluster_id'].replace('unknown_', 'Unknown Cluster #')} "
                    "alongside similar observations. " if obs.get("cluster_id") else "")
                 + "The Western Ghats still yield undescribed amphibians and invertebrates, so this is "
                 "a candidate for taxonomic follow-up rather than an error.")
        actions += ["Ecologist review of the cluster", "Collect a voucher recording / photo series",
                    "Compare with regional call libraries"]
        score = score if score is not None else 0.6
    elif bucket == "ambiguous":
        verdict = "Questionable"
        reasons = obs.get("reasons", [])
        brief = (f"The observation{where_s}{when} could not be resolved with enough certainty. "
                 + (" ".join(r.rstrip(".") + "." for r in reasons[:3]) + " " if reasons else "")
                 + "It is held for human review rather than auto-labelled, to avoid a silent error.")
        actions.append("Human review in Priority Queue")
        if any("night" in r.lower() or "blur" in r.lower() for r in reasons):
            actions.append("Pull adjacent frames from the same trigger burst")
    elif species(obs.get("label")) is None:
        verdict = "Plausible"
        brief = (f"This recording{where_s}{when} matches the ecologist-verified working taxon "
                 f"'{obs.get('label_display') or obs.get('label')}' through its learned ChromaDB prototype "
                 f"(similarity {case['prototype_similarity']:.2f}). The edge classifier has no class for it yet, "
                 "so the match comes from human-in-the-loop learning rather than the model.")
        actions += ["Add to the working-taxon series", "Queue for retraining the Edge Impulse model"]
        score = 0.8
    else:
        lab = species(obs.get("label"))
        if score is not None and score < 0.5:
            verdict = "Implausible"
            brief = (f"{lab.common} ({lab.scientific}) was detected with high model confidence{where_s}{when}, "
                     f"but this conflicts with its known ecology: {'; '.join(plaus['flags'])}. Either this is "
                     "a misclassification of a look-alike or sound-alike species, or a genuine range "
                     "anomaly worth documenting.")
            actions += ["Verify against a look-alike species", "If confirmed, report as range anomaly"]
        else:
            verdict = "Plausible" if (score is None or score >= 0.75) else "Questionable"
            status = IUCN_LABEL.get(lab.iucn, "")
            brief = (f"{lab.common} ({lab.scientific}) is consistent with its documented range and habitat"
                     f"{where_s}{when}. " + (f"It is listed as {status} by the IUCN" if lab.iucn in
                                             ("CR", "EN", "VU", "NT") else "It is of low conservation concern")
                     + (" and is endemic to the Western Ghats. " if lab.endemic else ". ")
                     + ("Add this record to the occupancy dataset." if lab.iucn in ("CR", "EN", "VU")
                        else "Log as a routine occurrence."))
            if plaus["flags"]:
                brief += " Minor flags: " + "; ".join(plaus["flags"]) + "."
            actions.append("Add to occupancy model" if lab.iucn in ("CR", "EN", "VU") else "Auto-accept")
    return {
        "plausibility_score": None if score is None else round(float(score), 3),
        "verdict": verdict,
        "conflict_resolution": conflict_res,
        "brief": brief,
        "recommended_actions": actions[:6],
    }


def ecological_brief(obs: dict) -> dict:
    t0 = time.perf_counter()
    out = _reason(build_case(obs), obs)
    out.update(source="local-reasoner", latency_ms=round((time.perf_counter() - t0) * 1000, 2))
    return out
