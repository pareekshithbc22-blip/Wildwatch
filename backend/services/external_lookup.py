"""Live evidence from public wildlife databases for results WildWatch is unsure about.

GBIF and iNaturalist report whether the candidate has been recorded near the observation; xeno-canto gives
reference recordings for audio. Every source runs on its own with a short timeout, so one that is slow, offline
or changed leaves the others and the identification untouched. The evidence is about the model's best guess: it
does not confirm it and never changes the bucket.
"""
from __future__ import annotations

import threading
import time
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor, wait
from datetime import datetime, timezone
from typing import Any, Callable, Optional
from urllib.parse import quote_plus, urlparse

import httpx

import config

from .model_labels import is_animal, scientific_name

CERTAINTY_TRIGGER = 0.70
TIMEOUT_S = 3.5          # per request
BUDGET_S = 8.0           # for all sources together; GBIF and iNaturalist make at least two requests each
RADIUS_KM = 50
CACHE_TTL_S = 3600
CACHE_MAX = 256
COOLDOWN_S = 60          # after a failure, automatic lookups leave that source alone for a while

GBIF = "https://api.gbif.org/v1"
INAT = "https://api.inaturalist.org/v1"
XENO = "https://xeno-canto.org/api"
_BROAD_RANKS = {"kingdom", "phylum", "class", "subclass", "infraclass", "superorder", "order", "suborder",
                "infraorder", "superfamily", "family", "subfamily", "tribe"}
_XENO_GROUPS = {"Aves": "birds", "Anura": "frogs", "Gryllidae": "grasshoppers", "Orthoptera": "grasshoppers",
                "Chiroptera": "bats"}

_KEY_NOTE = "Set XENO_CANTO_KEY in backend/.env to list recordings here"

_cache: "OrderedDict[tuple, tuple[float, Any]]" = OrderedDict()
_down_until: dict[str, float] = {}
_lock = threading.Lock()
_pool = ThreadPoolExecutor(max_workers=6, thread_name_prefix="web-lookup")


class SourceError(Exception):
    """A failure that is safe to show: it never contains the request URL, which can hold the API key."""


def _get(url: str, params: dict, secret: Optional[dict] = None) -> dict:
    key = (url, tuple(sorted((k, str(v)) for k, v in params.items())))
    now = time.monotonic()
    with _lock:
        hit = _cache.get(key)
        if hit and hit[0] > now:
            _cache.move_to_end(key)
            return hit[1]
    try:
        r = httpx.get(url, params={**params, **(secret or {})}, timeout=TIMEOUT_S, follow_redirects=True,
                      headers={"User-Agent": "WildWatch/1.0", "Accept": "application/json"})
    except httpx.TimeoutException:
        raise SourceError("timed out") from None
    except httpx.HTTPError:
        raise SourceError("could not be reached") from None
    if r.status_code != 200:
        raise SourceError("is rate limiting requests" if r.status_code == 429 else f"answered HTTP {r.status_code}")
    try:
        data = r.json()
    except ValueError:
        raise SourceError("sent an unreadable answer") from None
    if not isinstance(data, dict):
        raise SourceError("sent an unexpected answer")
    with _lock:
        _cache[key] = (now + CACHE_TTL_S, data)
        while len(_cache) > CACHE_MAX:
            _cache.popitem(last=False)
    return data


def _link(url: Any, *hosts: str) -> Optional[str]:
    """Only https links to the expected sites reach the page."""
    if not isinstance(url, str):
        return None
    url = "https:" + url if url.startswith("//") else url.replace("http://", "https://", 1)
    p = urlparse(url)
    host = p.hostname or ""
    return url if p.scheme == "https" and any(host == h or host.endswith("." + h) for h in hosts) else None


def _photo(p: Any) -> Optional[dict]:
    if not isinstance(p, dict) or not p.get("license_code"):    # no licence means all rights reserved
        return None
    url = _link(p.get("square_url") or p.get("url"), "inaturalist.org", "inaturalist-open-data.s3.amazonaws.com")
    return {"url": url, "attribution": p.get("attribution") or ""} if url else None


# ----------------------------------------------------------------- sources
def _gbif_match(name: str) -> Optional[dict]:
    """GBIF's taxon for a name. For a one-word name shared by several groups (Mus, Anura) it falls back to
    "Animalia" and would report every animal nearby, so narrower questions follow and a wider taxon is refused."""
    narrower: list[dict] = [{}]
    if " " not in name:
        narrower += [{"rank": "ORDER"}, {"rank": "GENUS", "phylum": "Chordata"}]
    for extra in narrower:
        m = _get(f"{GBIF}/species/match", {"name": name, "kingdom": "Animalia", **extra})
        got = str(m.get("canonicalName") or "")
        same = got.lower() == name.lower()
        if m.get("usageKey") and (same or m.get("matchType") in ("EXACT", "FUZZY") or name.startswith(got + " ")):
            return {**m, "exact": same}
    return None


def _gbif(q: dict) -> dict:
    m = _gbif_match(q["scientific_name"])
    if m is None:
        return {"status": "no_match"}
    taxon = m.get("acceptedUsageKey") or m["usageKey"]
    rank = str(m.get("rank") or "").lower()
    out = {"status": "ok", "taxon_key": taxon, "scientific_name": m.get("canonicalName") or m.get("scientificName"),
           "rank": rank, "broad": rank in _BROAD_RANKS, "exact": m["exact"],
           "url": f"https://www.gbif.org/species/{taxon}", "nearby_count": None, "records": []}
    if q["lat"] is None:
        return out
    try:
        s = _get(f"{GBIF}/occurrence/search",
                 {"taxonKey": taxon, "geoDistance": f"{q['lat']},{q['lon']},{RADIUS_KM}km",
                  "occurrenceStatus": "PRESENT", "limit": 3})
    except SourceError as e:
        return {**out, "note": f"Nearby records: GBIF {e}"}
    out["nearby_count"] = int(s.get("count") or 0)
    out["records"] = [{"title": o.get("species") or o.get("scientificName"), "date": str(o.get("eventDate") or "")[:10],
                       "place": o.get("locality") or o.get("stateProvince"),
                       "url": f"https://www.gbif.org/occurrence/{o['key']}"}
                      for o in s.get("results") or [] if o.get("key")]
    return out


def _inaturalist(q: dict) -> dict:
    name = q["scientific_name"]
    found = _get(f"{INAT}/taxa", {"q": name, "is_active": "true", "per_page": 10}).get("results") or []
    t = next((t for t in found if str(t.get("name", "")).lower() == name.lower()), None)
    exact = t is not None
    # Its search also matches old names ("matched_term"); anything else is a different animal.
    t = t or next((t for t in found if str(t.get("matched_term", "")).lower() == name.lower()), None)
    if not t or not t.get("id"):
        return {"status": "no_match"}
    rank = str(t.get("rank") or "").lower()
    out = {"status": "ok", "taxon_id": t["id"], "scientific_name": t.get("name"),
           "common_name": t.get("preferred_common_name"), "rank": rank, "broad": rank in _BROAD_RANKS,
           "exact": exact, "url": f"https://www.inaturalist.org/taxa/{t['id']}", "photo": _photo(t.get("default_photo")),
           "nearby_count": None, "records": []}
    if q["lat"] is None:
        return out
    try:
        s = _get(f"{INAT}/observations",
                 {"taxon_id": t["id"], "lat": q["lat"], "lng": q["lon"], "radius": RADIUS_KM,
                  "quality_grade": "research", "photos": "true", "order_by": "observed_on", "per_page": 3})
    except SourceError as e:
        return {**out, "note": f"Nearby sightings: iNaturalist {e}"}
    out["nearby_count"] = int(s.get("total_results") or 0)
    for o in s.get("results") or []:
        url = _link(o.get("uri"), "inaturalist.org")
        if url:
            taxon = o.get("taxon") or {}
            out["records"].append({"title": taxon.get("preferred_common_name") or taxon.get("name"),
                                   "date": o.get("observed_on"), "place": o.get("place_guess"), "url": url,
                                   "photo": _photo((o.get("photos") or [None])[0])})
    return out


def _xeno_canto(q: dict) -> dict:
    name = q["audio_name"]
    words = name.split()
    group = _XENO_GROUPS.get(name)
    if group:
        v2 = v3 = f"grp:{group}"
    elif name.endswith(("idae", "formes", "ptera")) or name == "Insecta":
        return {"status": "skipped", "note": "Needs a genus or species to search for"}
    else:
        v2 = " ".join(words[:2])
        v3 = f"gen:{words[0]}" + (f" sp:{words[1]}" if len(words) > 1 else "")
    page = f"https://xeno-canto.org/explore?query={quote_plus(v2)}"
    if not config.XENO_CANTO_KEY:      # version 2, which needed no key, has been switched off
        return {"status": "needs_key", "url": page, "note": _KEY_NOTE}
    d = _get(f"{XENO}/3/recordings", {"query": v3, "per_page": 50}, secret={"key": config.XENO_CANTO_KEY})
    recs = d.get("recordings") or []
    if not recs:
        return {"status": "no_match", "url": page}
    out = {"status": "ok", "scientific_name": name, "url": page, "broad": bool(group),
           "recordings_total": int(d.get("numRecordings") or len(recs)), "records": []}
    for r in sorted(recs, key=lambda r: {"A": 0, "B": 1}.get(r.get("q"), 2))[:3]:
        rid = str(r.get("id") or "")
        if rid.isdigit():
            place = ", ".join(x for x in (r.get("loc"), r.get("cnt")) if x)
            out["records"].append({"title": " · ".join(x for x in (r.get("en"), r.get("type")) if x),
                                   "date": r.get("date"), "place": place, "url": f"https://xeno-canto.org/{rid}",
                                   "recordist": r.get("rec"), "quality": r.get("q")})
    return out


# ----------------------------------------------------------------- entry point
def trigger_for(rec: dict, force: bool = False) -> Optional[str]:
    if force:
        return "requested"
    if rec["bucket"] != "known":
        return "bucket"
    return "low_certainty" if rec["scores"]["certainty"] < CERTAINTY_TRIGGER else None


def _candidate(rec: dict) -> Optional[dict]:
    label = rec.get("label") or (rec.get("fusion") or {}).get("label")
    sci = scientific_name(label, rec.get("label_display"))
    if rec["bucket"] == "noise" or not sci:
        return None
    audio = (rec["predictions"].get("audio") or {}).get("top")
    audio_name = scientific_name(audio) if audio and audio != label else sci
    return {"label": label, "scientific_name": sci, "audio_name": audio_name if audio else None,
            "probability": (rec.get("fusion") or {}).get("prob")}


def _run(source: str, step: Callable[[dict], dict], q: dict, force: bool) -> dict:
    if not force and _down_until.get(source, 0) > time.monotonic():
        return {"status": "unavailable", "note": "Did not answer a moment ago, so it was not asked again"}
    try:
        out = step(q)
        _down_until.pop(source, None)
        return out
    except SourceError as e:
        _down_until[source] = time.monotonic() + COOLDOWN_S
        return {"status": "unavailable", "note": f"The site {e}"}
    except Exception:  # noqa: BLE001  (the answer changed shape)
        return {"status": "unavailable", "note": "The site sent an answer WildWatch could not read"}


def lookup(rec: dict, force: bool = False) -> Optional[dict]:
    """Evidence block for `external_lookup`, or None when no lookup is needed."""
    trigger = trigger_for(rec, force)
    if trigger is None or not config.WEB_LOOKUP:
        return None
    t0 = time.perf_counter()
    base = {"trigger": trigger, "checked_at": datetime.now(timezone.utc).isoformat(timespec="seconds")}
    c = _candidate(rec)
    if c is None:
        return {**base, "status": "no_candidate", "query": None, "coordinates": None, "sources": {}}
    md = rec["metadata"]
    lat, lon = md.get("lat"), md.get("lon")
    has_gps = lat is not None and lon is not None
    # About 1 km: enough for a 50 km search without giving the exact site to other services.
    q = {**c, "lat": round(lat, 2) if has_gps else None, "lon": round(lon, 2) if has_gps else None}
    steps: dict[str, Callable[[dict], dict]] = {"gbif": _gbif, "inaturalist": _inaturalist}
    if c["audio_name"] and is_animal((rec["predictions"].get("audio") or {}).get("top")):
        steps["xeno_canto"] = _xeno_canto
    jobs = {name: _pool.submit(_run, name, step, q, force) for name, step in steps.items()}
    wait(jobs.values(), timeout=BUDGET_S)
    sources = {name: j.result() if j.done() else {"status": "unavailable", "note": "The site took too long"}
               for name, j in jobs.items()}
    return {**base, "status": "ok" if any(s["status"] == "ok" for s in sources.values()) else "no_evidence",
            "query": {k: c[k] for k in ("label", "scientific_name", "probability")},
            "coordinates": {"lat": q["lat"], "lon": q["lon"], "radius_km": RADIUS_KM} if has_gps else None,
            "sources": sources, "elapsed_ms": round((time.perf_counter() - t0) * 1000)}
