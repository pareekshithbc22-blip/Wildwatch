"""Evaluation against ground truth (problem statement section 6).

Ground truth comes from (a) the synthetic generator of the seed dataset (`synth`), and (b) annotations
imported through Data Ingest (`annotation`). Only records that have a truth value are scored."""
from __future__ import annotations

from collections import Counter, defaultdict

import numpy as np

from .ecology import SPECIES

BUCKETS = ("known", "unknown", "noise", "ambiguous")


def truth_of(r: dict) -> tuple[str | None, str | None]:
    """-> (true label, expected bucket)."""
    syn = r.get("synth") or {}
    lab = r.get("annotation") or syn.get("label")
    if not lab:
        return None, None
    if syn.get("degraded") or syn.get("audio_label"):
        return lab, "ambiguous"
    if lab == "unknown":
        return lab, "unknown"
    s = SPECIES.get(lab)
    if s is None:
        return None, None
    return lab, "noise" if s.is_noise else "known"


def group_of(r: dict) -> str | None:
    syn = r.get("synth") or {}
    if syn.get("label") == "unknown" and syn.get("band"):
        return f"{syn['band'][0]}-{syn['band'][1]}"
    return None


def evaluate(recs: list[dict]) -> dict:
    scored = []
    for r in recs:
        lab, exp = truth_of(r)
        if exp:
            scored.append((r, lab, exp))
    conf = {e: {p: 0 for p in BUCKETS} for e in BUCKETS}
    for r, lab, exp in scored:
        conf[exp][r["bucket"]] += 1

    known = [(r, lab) for r, lab, exp in scored if exp == "known"]
    k_correct = sum(1 for r, lab in known if r["bucket"] == "known" and r.get("label") == lab)
    k_routed = [(r, lab) for r, lab in known if r["bucket"] == "known"]
    k_prec = sum(1 for r, lab in k_routed if r.get("label") == lab) / max(1, len(k_routed))
    per_species = defaultdict(lambda: [0, 0])
    for r, lab in known:
        per_species[lab][1] += 1
        if r["bucket"] == "known" and r.get("label") == lab:
            per_species[lab][0] += 1

    unk = [r for r, lab, exp in scored if exp == "unknown"]
    unk_rec = sum(1 for r in unk if r["bucket"] == "unknown") / max(1, len(unk))
    forced = sum(1 for r in unk if r["bucket"] == "known") / max(1, len(unk))
    pred_unknown = [(r, exp) for r, lab, exp in scored if r["bucket"] == "unknown"]
    unk_prec = sum(1 for r, exp in pred_unknown if exp == "unknown") / max(1, len(pred_unknown))

    noise = [r for r, lab, exp in scored if exp == "noise"]
    noise_rec = sum(1 for r in noise if r["bucket"] == "noise") / max(1, len(noise))
    bio = [r for r, lab, exp in scored if exp in ("known", "unknown")]
    false_noise = sum(1 for r in bio if r["bucket"] == "noise") / max(1, len(bio))

    amb = [r for r, lab, exp in scored if exp == "ambiguous"]
    amb_caught = sum(1 for r in amb if r["bucket"] in ("ambiguous", "unknown")) / max(1, len(amb))
    amb_wrong = sum(1 for r, lab, exp in scored if exp == "ambiguous" and r["bucket"] == "known" and r.get("label") != lab)

    # clustering quality on unknowns with a known generator group
    groups = [(group_of(r), r.get("cluster_id")) for r in unk if group_of(r)]
    by_cluster = defaultdict(Counter)
    for g, c in groups:
        if c:
            by_cluster[c][g] += 1
    purity = sum(c.most_common(1)[0][1] for c in by_cluster.values()) / max(1, sum(sum(c.values()) for c in by_cluster.values()))
    coverage = sum(1 for g, c in groups if c) / max(1, len(groups))
    true_groups = Counter(g for g, _ in groups)
    recurring = [g for g, n in true_groups.items() if n >= 4]
    found = sum(1 for g in recurring if any(c.most_common(1)[0][0] == g for c in by_cluster.values()))

    # calibration: certainty vs correctness on routed-known
    bins = np.linspace(0, 1, 6)
    calib = []
    for lo, hi in zip(bins[:-1], bins[1:]):
        sel = [(r, lab) for r, lab, exp in scored if lo <= r["scores"]["certainty"] < hi and r["bucket"] == "known"]
        if sel:
            calib.append({"bin": f"{lo:.1f}–{hi:.1f}", "n": len(sel),
                          "accuracy": round(sum(1 for r, lab in sel if r.get("label") == lab) / len(sel), 3),
                          "mean_certainty": round(float(np.mean([r["scores"]["certainty"] for r, _ in sel])), 3)})

    n = len(scored)
    open_set_acc = sum(conf[b][b] for b in BUCKETS) / max(1, n)
    return {
        "n_scored": n,
        "n_total": len(recs),
        "confusion": conf,
        "open_set_accuracy": round(open_set_acc, 3),
        "known": {"n": len(known), "accuracy": round(k_correct / max(1, len(known)), 3), "precision": round(k_prec, 3),
                  "per_species": sorted([{"id": k, "name": SPECIES[k].common, "correct": v[0], "n": v[1],
                                          "recall": round(v[0] / max(1, v[1]), 3)} for k, v in per_species.items()],
                                        key=lambda d: -d["n"])},
        "unknown": {"n": len(unk), "recall": round(unk_rec, 3), "precision": round(unk_prec, 3),
                    "forced_classification_rate": round(forced, 3)},
        "noise": {"n": len(noise), "recall": round(noise_rec, 3), "bio_lost_as_noise": round(false_noise, 3)},
        "uncertainty": {"n": len(amb), "flagged_rate": round(amb_caught, 3), "silent_errors": amb_wrong},
        "clustering": {"purity": round(purity, 3), "coverage": round(coverage, 3), "recurring_groups": len(recurring),
                       "groups_found": found, "clusters": len(by_cluster)},
        "calibration": calib,
    }
