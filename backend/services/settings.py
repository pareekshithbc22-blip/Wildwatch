"""Runtime-tunable settings persisted to data/settings.json."""
from __future__ import annotations

import json

import config


def load() -> dict:
    s = dict(config.DEFAULT_SETTINGS)
    if config.SETTINGS_FILE.exists():
        s.update(json.loads(config.SETTINGS_FILE.read_text()))
    return s


def save(updates: dict) -> dict:
    s = load()
    s.update({k: float(v) for k, v in updates.items() if k in config.DEFAULT_SETTINGS and v is not None})
    config.SETTINGS_FILE.write_text(json.dumps(s, indent=2))
    return s
