"""Local offline ONNX runtime wrapper for WildWatch's trained image classifier."""
from __future__ import annotations

import json
import threading
from pathlib import Path
from typing import Any, Optional

import numpy as np
from PIL import Image

import config

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)

CANON_MAP: dict[str, Optional[str]] = {
    "Tiger": "bengal_tiger",
    "Tiger Resize 224": "bengal_tiger",
    "Tiger Resize 300": "bengal_tiger",
    "Tiger Resize 512": "bengal_tiger",
    "Leopard": "indian_leopard",
    "Elephant": "asian_elephant",
    "Flamingo": "greater_flamingo",
    "Bison": "gaur",
    "Deer": "sambar",
    "Fox Resize 224": "Fox",
    "Fox Resize 300": "Fox",
    "Fox Resize 512": "Fox",
    "Lion Resize 224": "Lion",
    "Lion Resize 300": "Lion",
    "Lion Resize 512": "Lion",
    "Wolf Resize 224": "Wolf",
    "Wolf Resize 300": "Wolf",
    "Wolf Resize 512": "Wolf",
    "Cobra Venoumous": "Cobra (Venomous)",
    "Cobra": "Cobra (Venomous)",
    "Kukri Non Venomous": "Kukri Snake (Non-venomous)",
    "Kukri": "Kukri Snake (Non-venomous)",
    "Turtle Tortoise": "Turtle",
    "Black Headed Royal Snake Non Venoumous": "Black-headed Royal Snake (Non-venomous)",
    "Common Krait Venomous": "Common Krait (Venomous)",
    "Common Trinket Non Venoumous": "Common Trinket Snake (Non-venomous)",
    "Indian Boa Non Venoumous": "Indian Boa (Non-venomous)",
    "Indian Cat Ven": "Indian Cat Snake (Venomous)",
    "Keelback Non Venomous": "Keelback (Non-venomous)",
    "Pit Vipper Venomous": "Pit Viper (Venomous)",
    "Python Non Venomous": "Python (Non-venomous)",
    "Racer Snake Non Venomous": "Racer Snake (Non-venomous)",
    "Rat Snake Non Venomous": "Rat Snake (Non-venomous)",
    "Russell Vipper Venomous": "Russell's Viper (Venomous)",
    "Saw Scaled Vipper Venomous": "Saw-scaled Viper (Venomous)",
    "Wolf Snake Non Venomous": "Wolf Snake (Non-venomous)",
    "Crocodile Alligator": "Crocodile / Alligator",
    "Ladybugs": "Ladybug",
    "Pelecaniformes": "Pelecaniformes (Pelican / Heron)",
    "Resize 224": None,
    "Resize 300": None,
    "Resize 512": None,
    "Black": None,
}


class OnnxImageModel:
    def __init__(self, model_path: Path, labels_path: Path) -> None:
        self.model_path = Path(model_path)
        self.labels_path = Path(labels_path)
        self._lock = threading.Lock()
        self._session = None
        self._input_name: str = "image"
        self._output_name: str = "logits"
        self._height: int = 288
        self._width: int = 288
        self._raw_labels: list[str] = []
        self._mapped_labels: list[Optional[str]] = []
        self._clean_count: int = 0
        self._load_error: Optional[str] = None

    def available(self) -> bool:
        return self.model_path.exists() and self.labels_path.exists()

    def _ensure_loaded(self) -> None:
        if self._session is not None:
            return
        with self._lock:
            if self._session is not None:
                return
            if not self.available():
                self._load_error = f"Missing {self.model_path.name} or {self.labels_path.name}"
                raise FileNotFoundError(self._load_error)

            import onnxruntime as ort

            raw_obj = json.loads(self.labels_path.read_text(encoding="utf-8"))
            ordered = [raw_obj[str(i)] for i in range(len(raw_obj))] if isinstance(raw_obj, dict) else list(raw_obj)
            self._raw_labels = [str(x).strip() for x in ordered]
            self._mapped_labels = [CANON_MAP.get(lbl, lbl) for lbl in self._raw_labels]
            self._clean_count = len({m for m in self._mapped_labels if m is not None})

            opts = ort.SessionOptions()
            opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
            sess = ort.InferenceSession(str(self.model_path), sess_options=opts, providers=["CPUExecutionProvider"])
            inp = sess.get_inputs()[0]
            out = sess.get_outputs()[0]
            self._input_name = inp.name
            self._output_name = out.name
            if len(inp.shape) == 4:
                if isinstance(inp.shape[2], int):
                    self._height = inp.shape[2]
                if isinstance(inp.shape[3], int):
                    self._width = inp.shape[3]
            self._session = sess
            self._load_error = None

    def _preprocess(self, img: Image.Image) -> np.ndarray:
        rgb = img.convert("RGB").resize((self._width, self._height), Image.BICUBIC)
        arr = np.asarray(rgb, dtype=np.float32) / 255.0
        arr = (arr - IMAGENET_MEAN) / IMAGENET_STD
        chw = np.transpose(arr, (2, 0, 1))[None, ...]
        return np.ascontiguousarray(chw, dtype=np.float32)

    def predict(self, img: Image.Image) -> dict[str, float]:
        self._ensure_loaded()
        x = self._preprocess(img)
        raw_out = self._session.run([self._output_name], {self._input_name: x})[0]
        logits = np.asarray(raw_out)[0].astype(np.float64)
        logits -= logits.max()
        exps = np.exp(logits)
        raw_probs = exps / (exps.sum() or 1.0)

        merged: dict[str, float] = {}
        for idx, p in enumerate(raw_probs):
            if idx >= len(self._mapped_labels):
                break
            target = self._mapped_labels[idx]
            if target is None:
                continue
            merged[target] = merged.get(target, 0.0) + float(p)
        return merged

    def logits(self, imgs: list[Image.Image]) -> np.ndarray:
        """Raw class scores for several images, one row each."""
        self._ensure_loaded()
        x = np.concatenate([self._preprocess(im) for im in imgs])
        return np.asarray(self._session.run([self._output_name], {self._input_name: x})[0], dtype=np.float64)

    def class_names(self) -> list[Optional[str]]:
        """The app's name for each output column. None is a column that names no animal."""
        self._ensure_loaded()
        return list(self._mapped_labels)

    def status(self) -> dict[str, Any]:
        if not self.available():
            return {"connected": False, "path": str(self.model_path), "detail": f"Missing {self.model_path.name} or {self.labels_path.name}"}
        try:
            self._ensure_loaded()
            return {
                "connected": True,
                "path": str(self.model_path),
                "input_name": self._input_name,
                "output_name": self._output_name,
                "width": self._width,
                "height": self._height,
                "raw_classes": len(self._raw_labels),
                "clean_classes": self._clean_count,
                "detail": f"{self.model_path.name} · {len(self._raw_labels)} raw -> {self._clean_count} clean classes ({self._width}x{self._height}, CPU)",
            }
        except Exception as exc:
            self._load_error = str(exc)
            return {"connected": False, "path": str(self.model_path), "detail": f"Failed to load ONNX image model: {exc}"}


onnx_image = OnnxImageModel(config.IMAGE_ONNX_PATH, config.IMAGE_LABELS_PATH)
