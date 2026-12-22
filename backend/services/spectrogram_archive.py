"""Archive behind the Spectrogram tab: one saved entry per identified observation.

An entry is written when an identify run completes, and once at startup for the observations that were saved before
the archive existed. Nothing else writes here: reading, polling, reviewing and re-routing leave every entry as it was.

Each entry is two files in data/spectrogram_archive: `<id>.entry.json` with the details for the list, and
`<id>.<kind>.json` with the numbers for the viewer. The kind says what the numbers are:

    recorded     `amp`, measured from the recording (STFT, mel scale)
    image_proxy  `brightness`, taken from the photo because there is no usable audio. It is not sound, so it has
                 no seconds, hertz or decibels
    unavailable  no numbers, only the reason why
"""
from __future__ import annotations

import json
import re
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

import numpy as np
import soundfile as sf
from PIL import Image

import config

from . import audio_processor as ap
from . import image_processor as ip
from .model_labels import display_name, scientific_name
from .onnx_audio import CLIP_SECONDS
from .safe import write_json
from .triage import NAMES

DIR = config.DATA_DIR / "spectrogram_archive"
IMPORTED = DIR / "import.json"
MAX_AUDIO_SECONDS = 30.0       # what audio_processor.load_audio reads
COLUMNS, ROWS = 120, 56
NO_AUDIO = "No audio attached — synthetic/proxy acoustic profile"
BAD_AUDIO = "Audio could not be read — synthetic/proxy acoustic profile"
PROXY_SOURCE = ("Brightness of the uploaded photo: left to right along the photo, bottom to top, and height is how "
                "bright that spot is. It is not sound and says nothing about the animal's call.")

_lock = threading.RLock()


class Unavailable(Exception):
    """The file behind an entry is gone or unreadable. The message is shown to the user."""


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _media(rec: dict, kind: str) -> Optional[Path]:
    url = (rec.get("media") or {}).get(kind)
    return config.MEDIA_DIR / Path(url).name if url else None


# ---------------------------------------------------------------- profiles
def _recorded(rec: dict) -> dict:
    if rec.get("synth"):
        raise Unavailable("This is a demo record. Its sound was made by the computer, so there is no recording to show.")
    path = _media(rec, "audio")
    if not path or not path.exists():
        raise Unavailable("The recording is no longer on this computer, so its spectrogram cannot be drawn.")
    try:
        data = ap.surface(path)
    except Exception as e:  # noqa: BLE001
        raise Unavailable(f"The recording could not be read ({type(e).__name__}).") from e
    out = {"kind": "recorded", "is_recorded_sound": True,
           "generated_from": "The recording itself (STFT, mel scale)", **data}
    if (rec["predictions"].get("audio") or {}).get("backend") == "onnx-local":
        out["classified_s"] = min(CLIP_SECONDS, data["duration_s"])
    try:
        total = float(sf.info(str(path)).duration)
        if total > MAX_AUDIO_SECONDS + 0.05:
            out["file_duration_s"] = round(total, 1)
    except Exception:  # noqa: BLE001  (only used for a note under the viewer)
        pass
    return out


def _image_proxy(rec: dict) -> dict:
    path = _media(rec, "image")
    if rec.get("synth") or not path or not path.exists():
        raise Unavailable("There is no audio, and the photo is no longer on this computer.")
    try:
        small = ip.load_image(path).convert("L").resize((COLUMNS, ROWS), Image.Resampling.BOX)
    except Exception as e:  # noqa: BLE001
        raise Unavailable(f"There is no audio, and the photo could not be read ({type(e).__name__}).") from e
    grid = np.asarray(small, dtype=float)[::-1].T / 255          # [left to right][bottom to top]
    return {"kind": "image_proxy", "is_recorded_sound": False,
            "badge": BAD_AUDIO if (rec.get("unreadable") or {}).get("audio") else NO_AUDIO,
            "generated_from": PROXY_SOURCE, "brightness": grid.round(3).tolist()}


# ----------------------------------------------------------------- writing
def _name(rec: dict) -> str:
    if rec["bucket"] == "unknown":
        return NAMES["unknown"]
    return ((rec.get("species") or {}).get("common") or rec.get("label_display") or display_name(rec.get("label"))
            or NAMES[rec["bucket"]])


def _write(rec: dict, origin: str) -> dict:
    has_audio = rec["modality"] != "image"
    note = None
    try:
        profile = _recorded(rec) if has_audio else _image_proxy(rec)
    except Unavailable as e:
        profile, note = {"kind": "unavailable", "is_recorded_sound": False}, str(e)
    md, media = rec["metadata"], rec.get("media") or {}
    badge = profile.get("badge")
    if not badge and not has_audio:
        badge = "No audio attached"
    entry = {
        "id": rec["id"], "created_at": rec["created_at"], "archived_at": _now(), "origin": origin,
        "kind": profile["kind"], "is_recorded_sound": profile["is_recorded_sound"], "badge": badge, "note": note,
        "modality": rec["modality"], "name": _name(rec), "scientific": None if rec["bucket"] == "unknown" else scientific_name(rec.get("label"), rec.get("label_display")),
        "bucket": rec["bucket"], "certainty": rec["scores"]["certainty"], "site": md.get("site"),
        "region": (rec.get("region") or {}).get("name"), "habitat": md.get("habitat"),
        "image": media.get("image"), "duration_s": profile.get("duration_s"),
    }
    with _lock:
        DIR.mkdir(parents=True, exist_ok=True)
        for old in DIR.glob(f"{rec['id']}.*.json"):
            if old.name not in (f"{rec['id']}.entry.json", f"{rec['id']}.{profile['kind']}.json"):
                old.unlink(missing_ok=True)
        if profile["kind"] != "unavailable":
            write_json(DIR / f"{rec['id']}.{profile['kind']}.json", {"id": rec["id"], **profile})
        write_json(DIR / f"{rec['id']}.entry.json", entry)     # last, so a listed entry always has its numbers
    return entry


def record(rec: dict) -> dict:
    """Add the entry of a completed identify run. Never raises and never changes `rec`."""
    try:
        _write(rec, "identify")
        return {"ok": True}
    except Exception as e:  # noqa: BLE001
        print(f"[WildWatch] Spectrogram archive entry skipped: {type(e).__name__}: {e}")
        return {"ok": False, "error": f"{type(e).__name__}: {e}"[:200]}


def import_saved(records: list[dict]) -> int:
    """One-time import of the observations saved before the archive existed. Only reads them. Never raises."""
    done = failed = 0
    try:
        if IMPORTED.exists():
            return 0
        DIR.mkdir(parents=True, exist_ok=True)
        for r in records:
            try:
                if not (DIR / f"{r['id']}.entry.json").exists():
                    _write(r, "import")
                    done += 1
            except Exception as e:  # noqa: BLE001
                failed += 1
                print(f"[WildWatch] Spectrogram archive: {r.get('id')} not imported: {type(e).__name__}: {e}")
        if not failed:                  # otherwise the next start tries the missing ones again
            write_json(IMPORTED, {"imported_at": _now(), "entries": done})
        print(f"[WildWatch] Spectrogram archive: imported {done} saved observations")
    except Exception as e:  # noqa: BLE001
        print(f"[WildWatch] Spectrogram archive import skipped: {type(e).__name__}: {e}")
    return done


def clear() -> None:
    """Part of Reset & re-seed, which removes the observations the entries belong to."""
    with _lock:
        for f in DIR.glob("*.json"):
            if f != IMPORTED:
                f.unlink(missing_ok=True)


# ----------------------------------------------------------------- reading
def entries() -> dict:
    """Newest first. A damaged file is counted and skipped, never rewritten."""
    out, unreadable = [], 0
    for f in DIR.glob("*.entry.json"):
        try:
            e = json.loads(f.read_text(encoding="utf-8"))
            out.append((e["created_at"], e["archived_at"], e["id"], e))
        except (OSError, ValueError, KeyError, TypeError):
            unreadable += 1
    out.sort(key=lambda t: t[:3], reverse=True)
    return {"total": len(out), "unreadable": unreadable, "entries": [t[3] for t in out]}


def get(oid: str) -> Optional[dict]:
    """One entry with its profile, or None when there is no such entry."""
    if not re.fullmatch(r"[A-Za-z0-9_-]{1,64}", oid):
        return None
    path = DIR / f"{oid}.entry.json"
    if not path.exists():
        return None
    entry = json.loads(path.read_text(encoding="utf-8"))
    profile = None
    if entry["kind"] != "unavailable":
        try:
            profile = json.loads((DIR / f"{oid}.{entry['kind']}.json").read_text(encoding="utf-8"))
        except (OSError, ValueError) as e:
            entry = {**entry, "note": f"The saved spectrogram could not be read ({type(e).__name__})."}
    return {**entry, "profile": profile}
