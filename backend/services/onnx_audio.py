"""Local offline ONNX runtime wrapper for WildWatch's trained audio classifier (ESC-50, ResNet-34).

The preprocessing reproduces torchaudio's defaults (MelSpectrogram -> AmplitudeToDB -> ComputeDeltas)
with librosa / scipy, so torch is not needed at runtime. Changing any constant below lowers accuracy
without raising an error.
"""
from __future__ import annotations

import json
import threading
from pathlib import Path
from typing import Any

import librosa
import numpy as np
from scipy.ndimage import correlate1d

import config

SAMPLE_RATE = 16000
CLIP_SECONDS = 5
CLIP_SAMPLES = SAMPLE_RATE * CLIP_SECONDS
N_FFT = 1024
HOP_LENGTH = 320
N_MELS = 128
N_FRAMES = CLIP_SAMPLES // HOP_LENGTH + 1  # centred STFT -> 251, the model's fixed time dimension
DELTA_KERNEL = np.arange(-2, 3, dtype=np.float64) / 10.0  # 5-frame regression window

# ESC-50 classes that already exist in the app under another id: the noise classes in ecology.py, and
# animals the image model also knows (so a matching image + audio pair agrees instead of conflicting).
# Every other class keeps its name from audio_labels.json.
LABEL_ALIASES: dict[str, str] = {
    "rain": "noise_rain",
    "wind": "noise_wind",
    "chainsaw": "noise_chainsaw",
    "cat": "Cat",
    "cow": "Cow",
    "crow": "Crow",
    "dog": "Dog",
    "frog": "Frog",
    "pig": "Pig",
    "sheep": "Sheep",
}


def _delta(x: np.ndarray) -> np.ndarray:
    return correlate1d(x, DELTA_KERNEL, axis=-1, mode="nearest")


def load_clip(path: Path) -> np.ndarray:
    """First 5 s as 16 kHz mono, zero-padded. Not peak-normalised: the model was trained on raw levels."""
    y, _ = librosa.load(str(path), sr=SAMPLE_RATE, mono=True, duration=CLIP_SECONDS)
    y = y[:CLIP_SAMPLES]
    return np.pad(y, (0, CLIP_SAMPLES - len(y)))


def spectrogram(y: np.ndarray) -> np.ndarray:
    """(3, 128, 251): log-mel, delta and delta-delta, standardised together over the whole sample."""
    mel = librosa.feature.melspectrogram(
        y=y, sr=SAMPLE_RATE, n_fft=N_FFT, hop_length=HOP_LENGTH, n_mels=N_MELS, power=2.0,
        center=True, pad_mode="reflect", fmin=0.0, fmax=SAMPLE_RATE / 2, htk=True, norm=None)
    db = 10.0 * np.log10(np.maximum(mel, 1e-10))
    delta = _delta(db)
    x = np.stack([db, delta, _delta(delta)])
    return ((x - x.mean()) / (x.std() + 1e-6)).astype(np.float32)


class OnnxAudioModel:
    def __init__(self, model_path: Path, labels_path: Path) -> None:
        self.model_path = Path(model_path)
        self.labels_path = Path(labels_path)
        self._lock = threading.Lock()
        self._session = None
        self._labels: list[str] = []

    def available(self) -> bool:
        return self.model_path.exists() and self.labels_path.exists()

    def _ensure_loaded(self) -> None:
        if self._session is not None:
            return
        with self._lock:
            if self._session is not None:
                return
            if not self.available():
                raise FileNotFoundError(f"Missing {self.model_path.name} or {self.labels_path.name}")

            import onnxruntime as ort

            labels = [str(x).strip() for x in json.loads(self.labels_path.read_text(encoding="utf-8"))]
            sess = ort.InferenceSession(str(self.model_path), providers=["CPUExecutionProvider"])
            shape = next(i.shape for i in sess.get_inputs() if i.name == "spectrogram")
            classes = next(o.shape for o in sess.get_outputs() if o.name == "logits")[-1]
            if list(shape[1:]) != [3, N_MELS, N_FRAMES]:
                raise ValueError(f"model expects spectrogram {shape}, preprocessing makes (3, {N_MELS}, {N_FRAMES})")
            if classes != len(labels):
                raise ValueError(f"model has {classes} classes but {self.labels_path.name} has {len(labels)}")
            self._labels = labels
            self._session = sess

    def logits(self, path: Path) -> np.ndarray:
        """Raw class scores for the first 5 s of an audio file."""
        return self.logits_from(spectrogram(load_clip(path)))

    def logits_from(self, x: np.ndarray) -> np.ndarray:
        """Raw class scores for one spectrogram made by `spectrogram`."""
        self._ensure_loaded()
        return self._session.run(["logits"], {"spectrogram": x[None, ...]})[0][0].astype(np.float64)

    def predict(self, path: Path) -> dict[str, float]:
        """Class probabilities for the first 5 s of an audio file."""
        logits = self.logits(path)
        exps = np.exp(logits - logits.max())
        probs = exps / exps.sum()
        return {LABEL_ALIASES.get(lbl, lbl): float(p) for lbl, p in zip(self._labels, probs)}

    def class_names(self) -> list[str]:
        """The app's name for each output column."""
        self._ensure_loaded()
        return [LABEL_ALIASES.get(lbl, lbl) for lbl in self._labels]

    def status(self) -> dict[str, Any]:
        info: dict[str, Any] = {"connected": False, "path": str(self.model_path)}
        try:
            self._ensure_loaded()
        except Exception as exc:
            return {**info, "detail": f"Failed to load ONNX audio model: {exc}"}
        return {**info, "connected": True, "input_name": "spectrogram", "output_name": "logits",
                "classes": len(self._labels),
                "detail": f"{self.model_path.name} · {len(self._labels)} classes "
                          f"({CLIP_SECONDS} s @ {SAMPLE_RATE // 1000} kHz, CPU)"}


onnx_audio = OnnxAudioModel(config.AUDIO_ONNX_PATH, config.AUDIO_LABELS_PATH)
