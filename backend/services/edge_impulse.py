"""Model inference adapter for WildWatch's audio and image models."""
from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path
from typing import Any, Optional

import httpx
import numpy as np

import config
from . import audio_processor as ap
from . import image_processor as ip
from .ecology import AUDIO_LABELS, IMAGE_LABELS, SPECIES
from .model_labels import is_animal
from .onnx_audio import onnx_audio
from .onnx_image import onnx_image

_RNG = np.random.default_rng(20260219)
ALL_LABELS = list(SPECIES.keys())
PROTOTYPES: dict[str, np.ndarray] = {}
for _lab in ALL_LABELS:
    v = _RNG.normal(size=config.EMBED_DIM)
    PROTOTYPES[_lab] = v / np.linalg.norm(v)
_AUDIO_PROJ = _RNG.normal(size=(48, config.EMBED_DIM)) / np.sqrt(48)
_IMAGE_PROJ = _RNG.normal(size=(29, config.EMBED_DIM)) / np.sqrt(29)

REGISTRY_FILE = config.SAMPLES_DIR / "registry.json"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 16), b""):
            h.update(chunk)
    return h.hexdigest()


def _registry() -> dict:
    if REGISTRY_FILE.exists():
        return json.loads(REGISTRY_FILE.read_text())
    return {}


def unit(v: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(v)
    return v / n if n > 0 else v


def _embed(probs: dict[str, float], features: Optional[np.ndarray], proj: Optional[np.ndarray],
           unknown_seed: Optional[int] = None) -> list[float]:
    top_p = max(probs.values()) if probs else 0.0
    cls = sum(p * PROTOTYPES[l] for l, p in probs.items() if l in PROTOTYPES)
    cls = unit(cls) if np.linalg.norm(cls) > 0 else np.zeros(config.EMBED_DIM)
    feat = np.zeros(config.EMBED_DIM)
    if features is not None and proj is not None:
        f = np.zeros(proj.shape[0])
        f[: min(len(features), len(f))] = features[: len(f)]
        feat = unit(np.tanh(f) @ proj)
    if unknown_seed is not None:
        r = np.random.default_rng(unknown_seed).normal(size=config.EMBED_DIM)
        feat = unit(0.85 * unit(r) + 0.15 * feat + np.random.default_rng().normal(size=config.EMBED_DIM) * 0.04)
        return unit(0.15 * cls + feat).round(5).tolist()
    w = 0.35 + 0.6 * top_p
    return unit(w * cls + (1 - w) * feat).round(5).tolist()


def _softmax(scores: dict[str, float], temp: float) -> dict[str, float]:
    keys = list(scores)
    x = np.array([scores[k] for k in keys]) / temp
    e = np.exp(x - x.max())
    p = e / e.sum()
    return {k: float(v) for k, v in zip(keys, p)}


def _ranked(probs: dict[str, float], k: int = 5) -> list[dict]:
    return [{"label": l, "prob": round(p, 4)} for l, p in sorted(probs.items(), key=lambda kv: -kv[1])[:k]]


class EdgeImpulseClient:
    def __init__(self) -> None:
        self._info_cache: dict[str, Any] = {}
        self._eim: dict[str, Any] = {}

    def backend_for(self, modality: str) -> str:
        if modality == "image" and config.USE_ONNX_IMAGE and onnx_image.available():
            return "onnx-local"
        if modality == "audio" and config.USE_ONNX_AUDIO and onnx_audio.available():
            return "onnx-local"
        if not config.USE_LIVE_MODELS:
            return "mock"
        url = config.EI_AUDIO_URL if modality == "audio" else config.EI_IMAGE_URL
        eim = config.EI_AUDIO_EIM if modality == "audio" else config.EI_IMAGE_EIM
        if url:
            return "http"
        if eim:
            return "eim"
        return "mock"

    def status(self) -> dict:
        out = {"use_live_models": config.USE_LIVE_MODELS, "use_onnx_image": config.USE_ONNX_IMAGE,
               "use_onnx_audio": config.USE_ONNX_AUDIO, "models": {}}
        for m in ("audio", "image"):
            backend = self.backend_for(m)
            entry: dict[str, Any] = {"backend": backend, "connected": backend == "mock", "detail": ""}
            if backend == "onnx-local":
                info = (onnx_audio if m == "audio" else onnx_image).status()
                entry["connected"] = bool(info.get("connected"))
                entry["detail"] = info.get("detail", "")
                entry["info"] = info
            elif backend == "mock":
                entry["detail"] = "Deterministic signal-driven mock (USE_LIVE_MODELS=false or not configured)"
            elif backend == "http":
                url = config.EI_AUDIO_URL if m == "audio" else config.EI_IMAGE_URL
                try:
                    info = self._http_info(url)
                    entry["connected"] = True
                    entry["detail"] = f"{url} · {info.get('project', {}).get('name', 'Edge Impulse model')}"
                    entry["info"] = info.get("model_parameters", {})
                except Exception as e:
                    entry["detail"] = f"{url} unreachable: {e}"
            else:
                path = config.EI_AUDIO_EIM if m == "audio" else config.EI_IMAGE_EIM
                entry["connected"] = Path(path).exists()
                entry["detail"] = path if entry["connected"] else f"{path} not found"
            out["models"][m] = entry
        return out

    def _headers(self) -> dict:
        return {"x-api-key": config.EI_API_KEY} if config.EI_API_KEY else {}

    def _http_info(self, url: str) -> dict:
        if url not in self._info_cache:
            r = httpx.get(f"{url.rstrip('/')}/api/info", timeout=config.EI_TIMEOUT, headers=self._headers())
            r.raise_for_status()
            self._info_cache[url] = r.json()
        return self._info_cache[url]

    @staticmethod
    def _parse_result(res: dict) -> tuple[dict[str, float], list[dict]]:
        result = res.get("result", res)
        probs = {k: float(v) for k, v in (result.get("classification") or {}).items()}
        boxes = result.get("bounding_boxes") or []
        if not probs and boxes:
            for b in boxes:
                probs[b["label"]] = max(probs.get(b["label"], 0.0), float(b.get("value", 0)))
        return probs, boxes

    def _http_audio(self, y: np.ndarray) -> dict[str, float]:
        import librosa
        url = config.EI_AUDIO_URL.rstrip("/")
        info = self._http_info(url).get("model_parameters", {})
        fs = int(info.get("frequency", 16000))
        n = int(info.get("input_features_count", fs))
        y2 = librosa.resample(y, orig_sr=ap.SR, target_sr=fs)
        windows = [y2[i:i + n] for i in range(0, max(1, len(y2) - n + 1), max(1, n // 2))][:8]
        acc: dict[str, list[float]] = {}
        for w in windows:
            if len(w) < n:
                w = np.pad(w, (0, n - len(w)))
            feats = np.clip(w * 32767, -32768, 32767).astype(int).tolist()
            r = httpx.post(f"{url}/api/features", json={"features": feats}, timeout=config.EI_TIMEOUT, headers=self._headers())
            r.raise_for_status()
            probs, _ = self._parse_result(r.json())
            for k, v in probs.items():
                acc.setdefault(k, []).append(v)
        return {k: float(np.mean(v)) for k, v in acc.items()}

    def _http_image(self, path: Path) -> tuple[dict[str, float], list[dict]]:
        url = config.EI_IMAGE_URL.rstrip("/")
        with open(path, "rb") as f:
            r = httpx.post(f"{url}/api/image", files={"file": (path.name, f, "image/jpeg")}, timeout=config.EI_TIMEOUT, headers=self._headers())
        r.raise_for_status()
        return self._parse_result(r.json())

    def _eim_runner(self, path: str, kind: str):
        if path not in self._eim:
            if kind == "audio":
                from edge_impulse_linux.audio import AudioImpulseRunner as Runner
            else:
                from edge_impulse_linux.image import ImageImpulseRunner as Runner
            runner = Runner(path)
            runner.init()
            self._eim[path] = runner
        return self._eim[path]

    def _eim_audio(self, y: np.ndarray) -> dict[str, float]:
        import librosa
        runner = self._eim_runner(config.EI_AUDIO_EIM, "audio")
        params = runner.init()["model_parameters"]
        fs, n = int(params["frequency"]), int(params["input_features_count"])
        y2 = librosa.resample(y, orig_sr=ap.SR, target_sr=fs)[:n]
        y2 = np.pad(y2, (0, max(0, n - len(y2))))
        res = runner.classify((y2 * 32767).astype(int).tolist())
        return self._parse_result(res)[0]

    def _eim_image(self, path: Path) -> tuple[dict[str, float], list[dict]]:
        import cv2
        runner = self._eim_runner(config.EI_IMAGE_EIM, "image")
        img = cv2.cvtColor(cv2.imread(str(path)), cv2.COLOR_BGR2RGB)
        features, _ = runner.get_features_from_image(img)
        return self._parse_result(runner.classify(features))

    def classify_audio(self, path: Path, y: np.ndarray, analysis: dict, override: Optional[dict[str, float]] = None) -> dict:
        t0 = time.perf_counter()
        backend = "wasm-browser" if override else self.backend_for("audio")
        error = None
        probs: dict[str, float] = {}
        unknown_seed = None
        feats = ap.feature_vector(y)
        if override:
            probs = self._normalise_override(override, AUDIO_LABELS)
        try:
            if backend == "onnx-local":
                probs = onnx_audio.predict(path)
            elif backend == "http":
                probs = self._http_audio(y)
            elif backend == "eim":
                probs = self._eim_audio(y)
        except Exception as e:
            error, backend = f"live audio model failed, used mock: {e}", "mock"
        if backend == "mock":
            probs, unknown_seed = self._mock_audio(path, analysis)
        top = max(probs, key=probs.get) if probs else None
        return {
            "modality": "audio", "backend": backend, "error": error,
            "top": top, "top_prob": round(probs.get(top, 0.0), 4) if top else 0.0,
            "ranked": _ranked(probs), "non_animal_prob": round(sum(p for l, p in probs.items() if not is_animal(l)), 4),
            "embedding": _embed(probs, feats, _AUDIO_PROJ, unknown_seed),
            "latency_ms": round((time.perf_counter() - t0) * 1000, 1),
        }

    def classify_image(self, path: Path, img, quality: dict, sal: np.ndarray, override: Optional[dict[str, float]] = None) -> dict:
        t0 = time.perf_counter()
        if config.USE_ONNX_IMAGE and onnx_image.available():
            backend = "onnx-local"
        elif override:
            backend = "wasm-browser"
        else:
            backend = self.backend_for("image")

        error = None
        probs: dict[str, float] = {}
        boxes: list[dict] = []
        unknown_seed = None
        feats = ip.feature_vector(img)
        if backend == "wasm-browser" and override:
            probs = self._normalise_override(override, IMAGE_LABELS)
        try:
            if backend == "onnx-local":
                probs = onnx_image.predict(img)
            elif backend == "http":
                probs, boxes = self._http_image(path)
            elif backend == "eim":
                probs, boxes = self._eim_image(path)
        except Exception as e:
            error, backend = f"live image model failed, used mock: {e}", "mock"
        bbox = None
        if backend == "mock":
            probs, bbox, unknown_seed = self._mock_image(path, quality, sal)
        elif boxes:
            best = max(boxes, key=lambda b: b.get("value", 0))
            w = float(best.get("width", 0)); h = float(best.get("height", 0))
            scale = max(1.0, float(max(best.get("x", 0) + w, best.get("y", 0) + h)))
            info = self._info_cache.get(config.EI_IMAGE_URL.rstrip("/"), {}).get("model_parameters", {})
            iw = float(info.get("image_input_width", scale)); ih = float(info.get("image_input_height", scale))
            bbox = [best["x"] / iw, best["y"] / ih, w / iw, h / ih]
        if bbox is None:
            bbox, _ = ip.bbox_from_saliency(sal)
        top = max(probs, key=probs.get) if probs else None
        return {
            "modality": "image", "backend": backend, "error": error,
            "top": top, "top_prob": round(probs.get(top, 0.0), 4) if top else 0.0,
            "ranked": _ranked(probs), "bbox": [round(float(v), 4) for v in bbox] if bbox else None,
            "embedding": _embed(probs, feats, _IMAGE_PROJ, unknown_seed),
            "attention": "saliency-proxy" if backend == "mock" else "saliency-proxy (model exposes no Grad-CAM)",
            "latency_ms": round((time.perf_counter() - t0) * 1000, 1),
        }

    @staticmethod
    def _normalise_override(override: dict[str, float], labels: list[str]) -> dict[str, float]:
        probs = {k: max(0.0, float(v)) for k, v in override.items()}
        total = sum(probs.values()) or 1.0
        return {k: v / total for k, v in probs.items()}

    def _mock_audio(self, path: Path, a: dict) -> tuple[dict[str, float], Optional[int]]:
        reg = _registry().get(sha256_file(path))
        if reg and "audio" in reg:
            r = reg["audio"]
            return self._spread(r["label"], r["prob"], AUDIO_LABELS, r.get("runner_up")), r.get("unknown_seed")
        if a["noise_guess"]:
            return self._spread(a["noise_guess"], 0.78, AUDIO_LABELS), None
        dom = max(a["dominant_hz"], 30.0)
        scores = {}
        for lab in AUDIO_LABELS:
            s = SPECIES[lab]
            if s.is_noise:
                wind_share = next((b["energy_share"] for b in a["bands"] if b["id"] == "wind"), 0.0)
                scores[lab] = {"noise_rain": -2.2 + a["flatness"] * 8,
                               "noise_wind": -2.2 + wind_share * 4,
                               "noise_chainsaw": -2.6 + a.get("harmonic_ratio", 0) * 1.5 - a["modulation"] * 0.4,
                               }.get(lab, -3.0)
                continue
            lo, hi = s.audio_band
            centre = np.sqrt(lo * hi)
            width = np.log2(hi / lo) / 2 + 0.3
            scores[lab] = -abs(np.log2(dom / centre)) / width + a["modulation"] * 0.1
        return _softmax(scores, temp=0.35), None

    def _mock_image(self, path: Path, q: dict, sal: np.ndarray):
        reg = _registry().get(sha256_file(path))
        if reg and "image" in reg:
            r = reg["image"]
            return self._spread(r["label"], r["prob"], IMAGE_LABELS, r.get("runner_up")), r.get("bbox"), r.get("unknown_seed")
        bbox, strength = ip.bbox_from_saliency(sal)
        if bbox is None or strength < 0.25:
            return self._spread("empty_frame", 0.7, IMAGE_LABELS), None, None
        h = int(sha256_file(path)[:8], 16)
        candidates = [l for l in IMAGE_LABELS if not SPECIES[l].is_noise]
        top = candidates[h % len(candidates)]
        conf = 0.38 + (h % 23) / 100 - (0.15 if q["night"] else 0)
        return self._spread(top, conf, IMAGE_LABELS), bbox, None

    @staticmethod
    def _spread(top: str, p: float, labels: list[str], runner_up: Optional[list] = None) -> dict[str, float]:
        rest = [l for l in labels if l != top]
        probs = {l: 0.0 for l in labels}
        probs[top] = p
        remaining = 1 - p
        if runner_up:
            probs[runner_up[0]] = runner_up[1]
            remaining -= runner_up[1]
            rest = [l for l in rest if l != runner_up[0]]
        w = np.random.default_rng(int(hashlib.md5(top.encode()).hexdigest()[:8], 16)).dirichlet(np.ones(len(rest)) * 0.6)
        for l, x in zip(rest, w):
            probs[l] = float(remaining * x)
        return probs


edge_impulse = EdgeImpulseClient()
