"""Data preprocessing & integration for heterogeneous field datasets (problem statement 4A).

Takes a tabular metadata file (CSV) exported from camera traps / acoustic recorders / field sheets and
returns a cleaned table plus a data-quality report:
  * column names are matched to the canonical schema (case, spaces and common synonyms)
  * duplicate rows and duplicate media file names are removed
  * species annotations are normalised (common name, scientific name, typos, case) to one taxonomy id
  * missing values are imputed from other columns / other sources (site gazetteer, timestamp, coordinates)
  * out-of-range values (lat/lon/elevation) are flagged and cleared
"""
from __future__ import annotations

import csv
import difflib
import io
import re
from collections import Counter
from datetime import datetime
from typing import Optional

from .ecology import HABITATS, SPECIES

CANON = ["file", "image_file", "audio_file", "timestamp", "site", "lat", "lon", "elevation", "habitat",
         "time_of_day", "annotation", "recorder", "notes"]
SYNONYMS = {
    "file": ["file", "filename", "file_name", "media", "media_file", "clip", "recording_id", "id"],
    "image_file": ["image", "image_file", "photo", "frame", "img", "picture", "camera_file"],
    "audio_file": ["audio", "audio_file", "sound", "wav", "recording", "clip_audio"],
    "timestamp": ["timestamp", "datetime", "date_time", "date", "time", "recorded_at", "captured_at"],
    "site": ["site", "station", "location", "place", "camera_station", "plot"],
    "lat": ["lat", "latitude", "y", "gps_lat"],
    "lon": ["lon", "lng", "long", "longitude", "x", "gps_lon"],
    "elevation": ["elevation", "elev", "altitude", "alt", "elevation_m", "height_m"],
    "habitat": ["habitat", "vegetation", "land_cover", "landcover", "biome"],
    "time_of_day": ["time_of_day", "tod", "period", "diel"],
    "annotation": ["annotation", "label", "species", "species_name", "common_name", "scientific_name", "taxon", "id_by_observer"],
    "recorder": ["recorder", "device", "sensor", "camera", "observer"],
    "notes": ["notes", "note", "comment", "comments", "remarks"],
}
# Site gazetteer used to integrate location information that is missing from a row
GAZETTEER = {
    "mukurthi np": {"lat": 11.27, "lon": 76.51, "elevation": 2350, "habitat": "Montane grassland"},
    "avalanche": {"lat": 11.30, "lon": 76.58, "elevation": 2120, "habitat": "Shola forest"},
    "doddabetta": {"lat": 11.40, "lon": 76.73, "elevation": 2480, "habitat": "Shola forest"},
    "naduvattam": {"lat": 11.47, "lon": 76.55, "elevation": 1970, "habitat": "Tea / plantation"},
    "kodanad": {"lat": 11.47, "lon": 76.92, "elevation": 1720, "habitat": "Tea / plantation"},
    "mudumalai": {"lat": 11.57, "lon": 76.55, "elevation": 1000, "habitat": "Moist deciduous forest"},
    "gudalur": {"lat": 11.50, "lon": 76.49, "elevation": 1080, "habitat": "Evergreen forest"},
    "ooty lake": {"lat": 11.41, "lon": 76.69, "elevation": 2220, "habitat": "Wetland / reservoir"},
}
UNKNOWN_WORDS = {"unknown", "unk", "?", "unidentified", "unid", "sp.", "novel", "new"}
NOISE_WORDS = {"rain": "noise_rain", "wind": "noise_wind", "chainsaw": "noise_chainsaw", "engine": "noise_chainsaw",
               "vehicle": "noise_chainsaw", "empty": "empty_frame", "blank": "empty_frame", "noise": "noise_rain"}


def _key(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", s.strip().lower()).strip("_")


def _alias_table() -> dict[str, str]:
    t = {}
    for sid, s in SPECIES.items():
        for a in (sid, s.common, s.scientific):
            if a and a != "—":
                t[_key(a)] = sid
        t[_key(s.common.split()[-1])] = t.get(_key(s.common.split()[-1]), sid)
    return t


ALIASES = _alias_table()


def normalise_label(raw: Optional[str]) -> tuple[Optional[str], str]:
    """-> (canonical id | 'unknown' | None, how it was matched)."""
    if raw is None or str(raw).strip() == "":
        return None, "missing"
    k = _key(str(raw))
    if k in UNKNOWN_WORDS or str(raw).strip().lower() in UNKNOWN_WORDS or k.endswith("_sp"):
        return "unknown", "unknown"
    if k in ALIASES:
        return ALIASES[k], "exact" if k == _key(ALIASES[k]) else "alias"
    for w, sid in NOISE_WORDS.items():
        if w in k.split("_"):
            return sid, "alias"
    m = difflib.get_close_matches(k, list(ALIASES), n=1, cutoff=0.78)
    if m:
        return ALIASES[m[0]], "fuzzy"
    return None, "unmatched"


def _map_columns(headers: list[str]) -> dict[str, str]:
    out = {}
    for h in headers:
        k = _key(h)
        for canon, syns in SYNONYMS.items():
            if k in syns and canon not in out.values():
                out[h] = canon
                break
    return out


def _num(v) -> Optional[float]:
    if v is None:
        return None
    s = str(v).strip().replace(",", ".")
    s = re.sub(r"[^0-9.\-]", "", s)
    try:
        return float(s) if s not in ("", "-", ".") else None
    except ValueError:
        return None


def _tod(ts: Optional[str]) -> Optional[str]:
    if not ts:
        return None
    for fmt in ("%Y-%m-%d %H:%M:%S", "%Y-%m-%dT%H:%M:%S", "%Y-%m-%d %H:%M", "%d/%m/%Y %H:%M", "%d-%m-%Y %H:%M",
                "%Y/%m/%d %H:%M", "%H:%M"):
        try:
            h = datetime.strptime(ts.strip()[:19], fmt).hour
            return "dawn" if 5 <= h < 8 else "day" if 8 <= h < 17 else "dusk" if 17 <= h < 20 else "night"
        except ValueError:
            continue
    return None


def _habitat(v: Optional[str]) -> Optional[str]:
    if not v:
        return None
    k = _key(v)
    for h in HABITATS:
        if _key(h) == k or _key(h).startswith(k) or k in _key(h):
            return h
    m = difflib.get_close_matches(k, [_key(h) for h in HABITATS], n=1, cutoff=0.6)
    return HABITATS[[_key(h) for h in HABITATS].index(m[0])] if m else None


def profile_csv(raw: bytes) -> dict:
    text = raw.decode("utf-8-sig", errors="replace")
    sample = text[:4096]
    try:
        dialect = csv.Sniffer().sniff(sample, delimiters=",;\t|")
    except csv.Error:
        dialect = csv.excel
    rows = list(csv.DictReader(io.StringIO(text), dialect=dialect))
    headers = list(rows[0].keys()) if rows else []
    colmap = _map_columns(headers)
    unmapped = [h for h in headers if h not in colmap]

    issues: list[dict] = []
    missing_before: Counter = Counter()
    missing_after: Counter = Counter()
    fixes: Counter = Counter()
    label_matches: Counter = Counter()
    cleaned: list[dict] = []
    seen_rows: set = set()
    seen_files: set = set()
    dup_rows = dup_files = 0

    for i, r in enumerate(rows, start=2):  # line numbers as in a spreadsheet
        row = {c: None for c in CANON}
        for h, v in r.items():
            if h in colmap:
                row[colmap[h]] = (v or "").strip() or None
        sig = tuple(sorted((k, v) for k, v in row.items() if v))
        if sig in seen_rows:
            dup_rows += 1
            issues.append({"row": i, "type": "duplicate", "detail": "Exact duplicate row removed"})
            continue
        seen_rows.add(sig)
        if row["file"] and not (row["image_file"] or row["audio_file"]):
            f = row["file"].lower()
            row["image_file" if re.search(r"\.(jpe?g|png|webp|bmp)$", f) else "audio_file"] = row["file"]
        media_key = (row["image_file"] or "", row["audio_file"] or "")
        if any(media_key):
            if media_key in seen_files:
                dup_files += 1
                issues.append({"row": i, "type": "duplicate", "detail": f"Media {media_key[0] or media_key[1]} listed twice; kept first"})
                continue
            seen_files.add(media_key)
        for c in ("lat", "lon", "elevation", "habitat", "time_of_day", "site", "annotation"):
            if not row[c]:
                missing_before[c] += 1
        # numeric parsing + range checks
        for c, lo, hi in (("lat", -90, 90), ("lon", -180, 180), ("elevation", -50, 9000)):
            v = _num(row[c])
            if row[c] and v is None:
                issues.append({"row": i, "type": "format", "detail": f"{c} '{row[c]}' is not a number; cleared"})
            if v is not None and not lo <= v <= hi:
                issues.append({"row": i, "type": "range", "detail": f"{c} {v} out of range; cleared"})
                v = None
            if c == "elevation" and v is not None and v < 50 and row[c] and "ft" not in row[c].lower():
                pass
            if c == "elevation" and row[c] and "ft" in str(row[c]).lower() and v is not None:
                v = round(v * 0.3048)
                fixes["elevation feet → metres"] += 1
            row[c] = v
        # site gazetteer integration
        site_k = (row["site"] or "").strip().lower()
        gz = next((g for k, g in GAZETTEER.items() if site_k and (k == site_k or k.startswith(site_k) or site_k in k)), None)
        if gz:
            row["site"] = next(k for k, g in GAZETTEER.items() if g is gz).title().replace("Np", "NP")
            for c in ("lat", "lon", "elevation"):
                if row[c] is None:
                    row[c] = gz[c]; fixes[f"{c} imputed from site gazetteer"] += 1
        # nearest gazetteer site from coordinates
        if not gz and row["lat"] is not None and row["lon"] is not None:
            name, g = min(GAZETTEER.items(), key=lambda kv: (kv[1]["lat"] - row["lat"]) ** 2 + (kv[1]["lon"] - row["lon"]) ** 2)
            if ((g["lat"] - row["lat"]) ** 2 + (g["lon"] - row["lon"]) ** 2) ** 0.5 < 0.08:
                gz = g
                if not row["site"]:
                    row["site"] = name.title().replace("Np", "NP"); fixes["site inferred from coordinates"] += 1
                if row["elevation"] is None:
                    row["elevation"] = g["elevation"]; fixes["elevation imputed from nearest site"] += 1
        hb = _habitat(row["habitat"])
        if row["habitat"] and hb != row["habitat"]:
            if hb:
                fixes["habitat name standardised"] += 1
            else:
                issues.append({"row": i, "type": "annotation", "detail": f"Unknown habitat '{row['habitat']}'; cleared"})
        row["habitat"] = hb
        if not row["habitat"] and gz:
            row["habitat"] = gz["habitat"]; fixes["habitat imputed from site"] += 1
        tod = (row["time_of_day"] or "").lower() or None
        if tod not in (None, "dawn", "day", "dusk", "night"):
            tod = {"morning": "dawn", "evening": "dusk", "noon": "day", "afternoon": "day", "midnight": "night"}.get(tod)
            if tod:
                fixes["time of day standardised"] += 1
        if not tod:
            tod = _tod(row["timestamp"])
            if tod:
                fixes["time of day derived from timestamp"] += 1
        row["time_of_day"] = tod
        raw_label = row["annotation"]
        lab, how = normalise_label(raw_label)
        label_matches[how] += 1
        if how in ("alias", "fuzzy"):
            fixes["species annotation normalised"] += 1
            issues.append({"row": i, "type": "annotation", "detail": f"'{raw_label}' → {SPECIES[lab].common if lab in SPECIES else lab} ({how})"})
        elif how == "unmatched":
            issues.append({"row": i, "type": "annotation", "detail": f"'{raw_label}' not in taxonomy; kept as unlabelled"})
        row["annotation_raw"] = raw_label
        row["annotation"] = lab
        for c in ("lat", "lon", "elevation", "habitat", "time_of_day", "site", "annotation"):
            if row[c] in (None, ""):
                missing_after[c] += 1
        row["row"] = i
        cleaned.append(row)

    n = len(rows)
    completeness_before = 1 - sum(missing_before.values()) / max(1, n * 7)
    completeness_after = 1 - sum(missing_after.values()) / max(1, len(cleaned) * 7)
    species_dist = Counter((SPECIES[r["annotation"]].common if r["annotation"] in SPECIES else r["annotation"] or "Unlabelled")
                           for r in cleaned)
    return {
        "rows_in": n, "rows_out": len(cleaned), "columns": headers, "column_map": colmap, "unmapped_columns": unmapped,
        "duplicates": {"rows": dup_rows, "media": dup_files},
        "missing_before": dict(missing_before), "missing_after": dict(missing_after),
        "completeness_before": round(completeness_before, 3), "completeness_after": round(completeness_after, 3),
        "fixes": dict(fixes), "label_matching": dict(label_matches),
        "class_balance": dict(species_dist.most_common()),
        "issues": issues[:300], "issue_count": len(issues),
        "rows": cleaned,
    }


SAMPLE_CSV = """Filename,Station,Latitude,Longitude,Altitude,Vegetation,Date Time,Species,Observer
tahr_001.jpg,Mukurthi NP,11.271,76.512,2340,montane grassland,2026-12-02 06:40,Nilgiri Tahr,RK
tahr_001.jpg,Mukurthi NP,11.271,76.512,2340,montane grassland,2026-12-02 06:40,Nilgiri Tahr,RK
frog_call_07.wav,Avalanche,,,,shola,2026-12-03 21:15,unknown,SM
bulbul_12.wav,Kodanad,11.47,76.92,1720,Tea plantation,2026-12-04 07:10,Pycnonotus jocosus,SM
lth_03.wav,doddabetta,,,7900 ft,,2026-12-04 06:05,Nilgiri laughing thrush,AP
leopard_cam4.jpg,Naduvattam,11.47,76.55,1960,Tea / plantation,2026-12-05 23:50,leopard,RK
rain_0091.wav,Gudalur,11.50,76.49,1080,evergreen,2026-12-06 14:00,rain,AP
blank_0332.jpg,Mudumalai,11.57,76.55,1000,moist deciduous,2026-12-06 13:12,empty,RK
flycatcher_2.wav,,11.401,76.731,,Shola forest,2026-12-07 07:30,Nilgiri Flycatcher,SM
gaur_cam2.jpg,Mudumalai,11.57,76.55,abc,Moist deciduous forest,2026-12-07 18:20,Gaur,RK
trill_x.wav,Avalanche,11.30,76.58,2120,Shola forest,2026-12-08 19:45,?,SM
sambar_9.jpg,Mukurthi,11.27,76.51,2300,Shola forest,2026-12-08 05:55,Sambar deer,AP
langur_1.jpg,Naduvattam,11.47,76.55,1960,Shola forest,2026-12-09 10:02,Semnopithecus johni,AP
whistling_4.wav,Kodanad,95.0,76.92,1720,Evergreen forest,2026-12-09 18:40,Malabar Whistling Thrush,SM
"""
