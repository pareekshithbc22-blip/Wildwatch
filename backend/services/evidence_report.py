"""Field report for one observation, as JSON or Markdown."""
from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Optional

from .model_labels import display_name, scientific_name
from .triage import NAMES


def build(rec: dict) -> dict:
    """`rec` is the full record as GET /api/observations/{id} returns it."""
    sp, tri = rec.get("species") or {}, rec.get("triage") or {}
    label = rec.get("label")
    name = sp.get("common") or rec.get("label_display") or display_name(label)
    sidecar = {}
    for m, blocks in (rec.get("enrichment") or {}).items():
        if isinstance(blocks, dict):
            sidecar[m] = {k: {a: b for a, b in v.items() if a not in ("ok", "chroma_hist")}
                          for k, v in blocks.items() if isinstance(v, dict) and v.get("ok")}
    tax = rec.get("taxonomy") or {}
    return {
        "report": "WildWatch field evidence", "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "observation": {"id": rec["id"], "recorded_at": rec["created_at"], "modality": rec["modality"], "media": rec["media"]},
        "prediction": {
            "name": name, "scientific_name": sp.get("scientific") or scientific_name(label, rec.get("label_display")),
            "label": label, "iucn": sp.get("iucn_label"), "best_guess": display_name((rec.get("fusion") or {}).get("label")),
            "scores": rec["scores"], "models": {m: {"top": display_name(p["top"]), "confidence": p["top_prob"],
                                                    "ranked": [{"name": display_name(r["label"]), "probability": r["prob"]}
                                                               for r in p.get("ranked", [])], "backend": p.get("backend")}
                                                for m, p in rec["predictions"].items()}},
        "triage": {"bucket": NAMES[rec["bucket"]], "decided_by": tri.get("decided_by"), "summary": tri.get("summary"),
                   "reasons": rec["reasons"], "cautions": tri.get("cautions") or [], "evidence": tri.get("evidence") or []},
        "modality": {"status": rec.get("modality_status"), "resolution": rec.get("conflict_resolution")},
        "sidecar_metrics": sidecar, "self_supervised": rec.get("ssl"),
        "confidence": {"raw": rec.get("raw_confidence"), "tta_calibrated": rec.get("tta_calibrated_confidence"),
                       "test_time_augmentation": rec.get("tta")},
        "taxonomy": {"status": tax.get("status"), "lineage": tax.get("lineage"), "predicted_family": tax.get("predicted")},
        "ecology": {"field_data": rec["metadata"], "forest_region": rec.get("region"), "plausibility": rec["plausibility"],
                    "brief": (rec.get("brief") or {}).get("brief"),
                    "recommended_actions": (rec.get("brief") or {}).get("recommended_actions") or []},
        "external_lookup": rec.get("external_lookup"), "review": rec["review"],
    }


def _text(v: Any) -> str:
    if v is None or v == "":
        return "not available"
    if isinstance(v, bool):
        return "yes" if v else "no"
    if isinstance(v, float):
        return f"{v:.3f}".rstrip("0").rstrip(".")
    if isinstance(v, dict):
        return ", ".join(f"{k.replace('_', ' ')} {_text(x)}" for k, x in v.items() if x is not None)
    if isinstance(v, list):
        return "; ".join(_text(x) for x in v) or "none"
    return " ".join(str(v).split())


def _cell(v: Any) -> str:
    return _text(v).replace("|", "\\|")


def markdown(rep: dict) -> str:
    p, t, m, e = rep["prediction"], rep["triage"], rep["modality"], rep["ecology"]
    L: list[str] = []

    def bullets(d: dict) -> None:
        L.extend(f"- **{k}:** {_text(v)}" for k, v in d.items())

    L += [f"# {p['name'] or t['bucket']}", "", f"WildWatch field evidence for `{rep['observation']['id']}`, "
          f"generated {rep['generated_at']}", "", "## Prediction", ""]
    bullets({"Bucket": t["bucket"], "Name": p["name"] or "Not identified", "Scientific name": p["scientific_name"],
             "IUCN status": p["iucn"], "Recorded": rep["observation"]["recorded_at"],
             "Certainty": p["scores"]["certainty"], "Prototype similarity": p["scores"]["nearest_similarity"]})
    for mod, x in p["models"].items():
        L += ["", f"**{mod.capitalize()} model**", "", "| Candidate | Probability |", "|---|---|"]
        L += [f"| {_cell(r['name'])} | {r['probability']:.1%} |" for r in x["ranked"]]
    L += ["", "## Why this bucket", "", _text(t["summary"]), ""]
    L += [f"- {_text(r)}" for r in t["reasons"]] + [f"- Caution: {_text(c)}" for c in t["cautions"]]
    if t["evidence"]:
        L += ["", "| Check | Value | Reading |", "|---|---|---|"]
        L += [f"| {_cell(x['check'])} | {_cell(x['value'])} | {_cell(x['reading'])} |" for x in t["evidence"]]
    res = m["resolution"] or {}
    L += ["", "## Image and sound", ""]
    bullets({"Status": (m["status"] or "").replace("_", " "), "How it was handled": res.get("explanation"),
             "Ecological weighting used": res.get("ecological_weighting_applied")})
    L += ["", "## Sidecar metrics", ""]
    if not rep["sidecar_metrics"]:
        L.append("None were saved for this observation.")
    for mod, blocks in rep["sidecar_metrics"].items():
        for k, v in blocks.items():
            L.append(f"- **{mod.capitalize()}, {k.replace('_', ' ')}:** {_text(v)}")
    ssl = rep["self_supervised"] or {}
    if ssl.get("status") == "ok":
        L += ["", "## Self-supervised adapter", ""]
        bullets({"Consistency score": ssl["ssl_consistency_score"], "Refined novelty distance": ssl["refined_novelty"]})
    if (conf := rep["confidence"])["tta_calibrated"] is not None:
        L += ["", "## Confidence check (test-time augmentation)", ""]
        bullets({"Raw confidence": conf["raw"], "Calibrated confidence": conf["tta_calibrated"]})
        L += [f"- **{m.capitalize()}:** {_text(r['view_agreement'])} of {r['views']} views name {display_name(r['label'])}"
              + ("" if r["fitted"] else ", averaged only: no labelled test set was available to calibrate it")
              for m, r in conf["test_time_augmentation"]["modalities"].items()]
    L += ["", "## Taxonomy", ""]
    lin = rep["taxonomy"]["lineage"]
    if lin:
        bullets({k.capitalize(): lin.get(k) or "undetermined" for k in
                 ("kingdom", "phylum", "class", "order", "family", "genus", "species")})
    else:
        L.append("No lineage is available for this result.")
    L += ["", "## Ecology", ""]
    bullets({k.replace("_", " ").capitalize(): v for k, v in e["field_data"].items() if v is not None})
    if e["forest_region"]:
        L.append(f"- **Forest region:** {e['forest_region']['name']}, {e['forest_region']['distance_km']} km from its centre")
    pl = e["plausibility"]
    L.append(f"- **Plausibility:** {_text(pl.get('score')) if pl.get('score') is not None else 'not scored for this bucket'}")
    L += [f"  - {c['check']}: {_text(c['detail'])}" for c in pl.get("checks", [])]
    if e["brief"]:
        L += ["", _text(e["brief"])]
    if e["recommended_actions"]:
        L += ["", "**Recommended actions**", ""] + [f"- {_text(a)}" for a in e["recommended_actions"]]
    L += ["", "## Live web evidence", ""] + _lookup(rep["external_lookup"])
    r = rep["review"]
    L += ["", "## Review", "", f"- **Status:** {r['status']}" + (f", by {_text(r['by'])}" if r.get("by") else "")]
    if r.get("note"):
        L.append(f"- **Note:** {_text(r['note'])}")
    return "\n".join(L) + "\n"


def _lookup(x: Optional[dict]) -> list[str]:
    if not x or not x.get("sources"):
        return ["Not checked for this observation."]
    names = {"gbif": "GBIF", "inaturalist": "iNaturalist", "xeno_canto": "xeno-canto"}
    out = [f"Checked {x['checked_at']}. These records do not confirm the identification.", ""]
    for k, s in x["sources"].items():
        if s["status"] != "ok":
            out.append(f"- **{names.get(k, k)}:** {s['status'].replace('_', ' ')}" + (f" ({_text(s['note'])})" if s.get("note") else ""))
            continue
        n = s.get("nearby_count") if s.get("nearby_count") is not None else s.get("recordings_total")
        out.append(f"- **{names.get(k, k)}:** [{_text(s.get('common_name') or s.get('scientific_name'))}]({s.get('url')})"
                   + (f", {n:,} records" if n is not None else ""))
        out += [f"  - [{_text(r.get('title') or 'Record')}]({r['url']}) {_text(r.get('date'))}, {_text(r.get('place'))}"
                for r in s.get("records", [])]
    return out
