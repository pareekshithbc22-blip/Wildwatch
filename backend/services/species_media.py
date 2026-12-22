"""Reference photos for Atlas cards that have no picture of their own.

The 15 reference species ship with a photo. For other animals one openly licensed photo is fetched from iNaturalist in
the background and kept in data/species_media with its credit, so it is fetched once and then works offline. Only the
scientific name is sent. WEB_LOOKUP=false switches this off, and the page then draws artwork instead.
"""
from __future__ import annotations

import hashlib
import io
import json
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Optional

import httpx
from PIL import Image

import config

from . import external_lookup as web
from .safe import read_json, write_json

DIR = config.DATA_DIR / "species_media"
INDEX = DIR / "index.json"
BUNDLED = config.BASE_DIR.parent / "frontend" / "public" / "species"
MAX_BYTES = 8 * 1024 * 1024
MAX_SIDE = 640
RETRY_S = 300                   # after a network failure
NO_PHOTO_TTL_S = 7 * 86400      # iNaturalist had no openly licensed photo

_lock = threading.RLock()
_busy: set[str] = set()
_retry_at: dict[str, float] = {}
_pool = ThreadPoolExecutor(max_workers=2, thread_name_prefix="species-media")


def _bundled(key: str) -> Optional[dict]:
    if not (BUNDLED / f"{key}.jpg").is_file():
        return None
    try:
        c = json.loads((BUNDLED / "credits.json").read_text(encoding="utf-8")).get(key) or {}
    except (OSError, ValueError):
        c = {}
    return {"url": f"/species/{key}.jpg", "bundled": True, "credit": c.get("author") or "Wikimedia Commons",
            "page": c.get("page"), "source": "Wikimedia Commons"}


def reference(key: str, scientific: Optional[str], wanted: bool = True) -> tuple[Optional[dict], bool]:
    """(photo, whether one is being fetched). Never waits for the network."""
    found = _bundled(key)
    if found or not scientific:
        return found, False
    name = scientific.casefold()
    with _lock:
        hit = read_json(INDEX).get(name)
        if hit and hit.get("file") and (DIR / hit["file"]).is_file():
            return {"url": f"/api/species-media/{hit['file']}", "bundled": False, "source": "iNaturalist",
                    **{k: hit.get(k) for k in ("credit", "page")}}, False
        if name in _busy:
            return None, True
        none_yet = hit and not hit.get("file") and hit.get("checked", 0) + NO_PHOTO_TTL_S > time.time()
        if not wanted or not config.WEB_LOOKUP or none_yet or _retry_at.get(name, 0) > time.monotonic():
            return None, False
        _busy.add(name)
    _pool.submit(_fetch, name, scientific)
    return None, True


def _fetch(name: str, scientific: str) -> None:
    try:
        entry = _download(scientific)
        with _lock:
            write_json(INDEX, {**read_json(INDEX), name: {**entry, "checked": time.time()}})
    except Exception as e:  # noqa: BLE001  (the card keeps its artwork)
        _retry_at[name] = time.monotonic() + RETRY_S
        print(f"[WildWatch] No reference photo for {scientific} yet: {type(e).__name__}")
    finally:
        with _lock:
            _busy.discard(name)


def _download(scientific: str) -> dict:
    """The index entry for a photo saved to disk, or an empty one when there is no openly licensed photo."""
    found = web._inaturalist({"scientific_name": scientific, "lat": None, "lon": None})
    photo = found.get("photo")
    if not photo:
        return {}
    r = httpx.get(photo["url"].replace("/square.", "/medium."), timeout=10, headers={"User-Agent": "WildWatch/1.0"})
    r.raise_for_status()
    if len(r.content) > MAX_BYTES:
        raise ValueError("photo too large")
    img = Image.open(io.BytesIO(r.content)).convert("RGB")      # re-encoded, so only real pictures are kept
    img.thumbnail((MAX_SIDE, MAX_SIDE))
    DIR.mkdir(parents=True, exist_ok=True)
    file = hashlib.sha1(scientific.casefold().encode()).hexdigest()[:16] + ".jpg"
    img.save(DIR / file, "JPEG", quality=85)
    return {"file": file, "credit": photo["attribution"], "page": found.get("url")}


def path_of(file: str) -> Optional[Path]:
    """The saved photo, only for a name that is in the index."""
    with _lock:
        known = any(e.get("file") == file for e in read_json(INDEX).values())
    p = DIR / file
    return p if known and p.is_file() else None
