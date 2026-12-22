"""Acoustic processing: Mel-spectrograms, spectral-gating noise estimates, SNR,
biological band activity and a compact feature vector for embeddings."""
from __future__ import annotations

import io
from pathlib import Path

import librosa
import numpy as np
import soundfile as sf

SR = 22050
N_MELS = 96
HOP = 256
FMAX = 11025

BIO_BANDS = [
    {"id": "mammal_low", "label": "Large mammal / low-frequency calls", "lo": 40, "hi": 1200},
    {"id": "avian", "label": "Avian song", "lo": 1200, "hi": 8000},
    {"id": "insect_amphibian", "label": "Insect / amphibian chorus", "lo": 3500, "hi": 11000},
]
NOISE_BANDS = [
    {"id": "wind", "label": "Wind rumble", "lo": 0, "hi": 200},
]


def load_audio(path: Path | str, max_seconds: float = 30.0) -> np.ndarray:
    y, _ = librosa.load(str(path), sr=SR, mono=True, duration=max_seconds)
    if y.size == 0:
        raise ValueError("Audio file is empty")
    peak = np.max(np.abs(y))
    return y / peak if peak > 0 else y


def analyse(y: np.ndarray) -> dict:
    """Return SNR, spectral flatness, dominant frequency, band activity and a noise class guess."""
    S = np.abs(librosa.stft(y, n_fft=1024, hop_length=HOP)) ** 2
    freqs = librosa.fft_frequencies(sr=SR, n_fft=1024)
    # Spectral gating: per-frequency noise floor = 20th percentile across time
    noise_floor = np.percentile(S, 20, axis=1, keepdims=True) + 1e-12
    signal_mask = S > noise_floor * 6.0
    sig_energy = float(np.sum(S * signal_mask)) + 1e-12
    noise_energy = float(np.sum(np.minimum(S, noise_floor * 6.0))) + 1e-12
    snr_db = 10 * np.log10(sig_energy / noise_energy)

    flatness = float(np.mean(librosa.feature.spectral_flatness(S=np.sqrt(S))))
    centroid = float(np.mean(librosa.feature.spectral_centroid(S=np.sqrt(S), sr=SR)))
    mean_spec = S.mean(axis=1)
    dominant = float(freqs[int(np.argmax(mean_spec[1:])) + 1])

    # Temporal modulation: biological calls are pulsed, rain/wind/engines are stationary
    frame_energy = (S * signal_mask).sum(axis=0)
    modulation = float(np.std(frame_energy) / (np.mean(frame_energy) + 1e-12))

    bands = []
    total = float(mean_spec.sum()) + 1e-12
    for b in BIO_BANDS + NOISE_BANDS:
        sel = (freqs >= b["lo"]) & (freqs < b["hi"])
        energy_share = float(mean_spec[sel].sum() / total)
        active = float(signal_mask[sel].mean()) if sel.any() else 0.0
        bands.append({**b, "energy_share": round(energy_share, 3), "activity": round(active, 3),
                      "kind": "noise" if b in NOISE_BANDS else "bio"})

    low_share = next(b["energy_share"] for b in bands if b["id"] == "wind")
    # Harmonicity: stationary tonal engines (chainsaw) have strong low-order harmonics
    harmonic, percussive = librosa.effects.hpss(y)
    harm_ratio = float(np.sum(harmonic ** 2) / (np.sum(y ** 2) + 1e-12))

    noise_guess = None
    if harm_ratio > 0.75 and modulation < 0.8 and 70 < dominant < 2500:
        noise_guess = "noise_chainsaw"   # stationary, strongly harmonic engine drone
    elif low_share > 0.55 and modulation < 1.2:
        noise_guess = "noise_wind"
    elif flatness > 0.25 and modulation < 1.0:
        noise_guess = "noise_rain"

    bio_activity = max(b["activity"] for b in bands if b["kind"] == "bio")
    quality = float(np.clip((snr_db - 0) / 18, 0, 1) * 0.7 + np.clip(modulation / 2.5, 0, 1) * 0.3)

    return {
        "snr_db": round(float(snr_db), 2),
        "flatness": round(flatness, 4),
        "centroid_hz": round(centroid, 1),
        "dominant_hz": round(dominant, 1),
        "modulation": round(modulation, 3),
        "harmonic_ratio": round(harm_ratio, 3),
        "bands": bands,
        "bio_activity": round(bio_activity, 3),
        "noise_guess": noise_guess,
        "quality": round(quality, 3),
        "duration_s": round(len(y) / SR, 2),
    }


def mel_spectrogram(y: np.ndarray, max_frames: int = 600) -> dict:
    """Mel-spectrogram in dB plus a spectral-gating mask of 'signal' cells, for the inspector."""
    M = librosa.feature.melspectrogram(y=y, sr=SR, n_fft=1024, hop_length=HOP, n_mels=N_MELS, fmax=FMAX)
    floor = np.percentile(M, 20, axis=1, keepdims=True) + 1e-12
    mask = M > floor * 6.0
    db = librosa.power_to_db(M, ref=np.max)
    frames = db.shape[1]
    if frames > max_frames:
        step = int(np.ceil(frames / max_frames))
        trimmed = (frames // step) * step
        db = db[:, :trimmed].reshape(N_MELS, -1, step).max(axis=2)
        mask = mask[:, :trimmed].reshape(N_MELS, -1, step).any(axis=2)
        hop_s = HOP * step / SR
    else:
        hop_s = HOP / SR
    mel_freqs = librosa.mel_frequencies(n_mels=N_MELS, fmax=FMAX)
    # Downsampled waveform envelope for the player
    env_bins = 800
    chunk = max(1, len(y) // env_bins)
    env = np.abs(y[: chunk * (len(y) // chunk)]).reshape(-1, chunk).max(axis=1)
    return {
        "db": np.round(db, 1).tolist(),
        "mask": mask.astype(int).tolist(),
        "mel_freqs": np.round(mel_freqs, 1).tolist(),
        "hop_s": hop_s,
        "duration_s": round(len(y) / SR, 3),
        "db_min": float(np.min(db)),
        "db_max": float(np.max(db)),
        "waveform": np.round(env, 3).tolist(),
        "bands": BIO_BANDS + NOISE_BANDS,
    }


def _surface_from_wave(path: Path) -> tuple[np.ndarray, int]:
    """Plain PCM reader for a .wav that librosa cannot open."""
    import wave
    with wave.open(str(path), "rb") as w:
        width, channels, sr = w.getsampwidth(), w.getnchannels(), w.getframerate()
        raw = w.readframes(min(w.getnframes(), sr * 30))
    if width not in (1, 2, 4):
        raise ValueError(f"{width * 8}-bit WAV is not supported")
    x = np.frombuffer(raw, dtype={1: np.uint8, 2: "<i2", 4: "<i4"}[width]).astype(np.float32)
    x = (x - 128) / 128 if width == 1 else x / float(2 ** (8 * width - 1))
    return x[: len(x) // channels * channels].reshape(-1, channels).mean(axis=1), sr


def surface(source: Path | np.ndarray, frames: int = 120, bins: int = 56, range_db: float = 70.0) -> dict:
    """Time-by-frequency matrix for the 3D spectrogram: `amp[time][frequency]` from 0 (quiet) to 1 (loudest).
    Frequencies are mel-spaced, and each cell keeps the loudest value it covers so short calls stay visible."""
    if isinstance(source, np.ndarray):
        y, sr = source, SR
    else:
        try:
            y, sr = load_audio(source), SR
        except Exception:  # noqa: BLE001
            y, sr = _surface_from_wave(Path(source))
    if len(y) < 1024:
        y = np.pad(y, (0, 1024 - len(y)))
    fmax = min(FMAX, sr / 2)
    M = librosa.feature.melspectrogram(y=np.asarray(y, dtype=np.float32), sr=sr, n_fft=1024, hop_length=HOP, n_mels=bins, fmax=fmax)
    if M.shape[1] > frames:
        edges = np.linspace(0, M.shape[1], frames + 1).astype(int)
        M = np.stack([M[:, a:b].max(axis=1) for a, b in zip(edges, edges[1:])], axis=1)
    peak = float(M.max())
    db = 10 * np.log10(np.maximum(M, 1e-12) / peak) if peak > 1e-12 else np.full(M.shape, -range_db)
    return {"amp": np.clip(1 + db / range_db, 0, 1).round(3).T.tolist(),
            "freqs": librosa.mel_frequencies(n_mels=bins, fmax=fmax).round(0).tolist(),
            "duration_s": round(len(y) / sr, 3), "range_db": range_db, "silent": peak <= 1e-12}


def feature_vector(y: np.ndarray) -> np.ndarray:
    """Compact descriptor (mean/std of 20 MFCCs + 8 spectral stats) for embedding projection."""
    mfcc = librosa.feature.mfcc(y=y, sr=SR, n_mfcc=20)
    S = np.abs(librosa.stft(y, n_fft=1024, hop_length=HOP))
    extra = [
        librosa.feature.spectral_centroid(S=S, sr=SR).mean() / 5000,
        librosa.feature.spectral_bandwidth(S=S, sr=SR).mean() / 5000,
        librosa.feature.spectral_rolloff(S=S, sr=SR).mean() / 10000,
        librosa.feature.spectral_flatness(S=S).mean() * 5,
        librosa.feature.zero_crossing_rate(y).mean() * 10,
        np.std(S.sum(axis=0)) / (np.mean(S.sum(axis=0)) + 1e-9),
        float(np.mean(np.abs(y))) * 5,
        float(np.std(y)) * 5,
    ]
    return np.concatenate([mfcc.mean(axis=1) / 100, mfcc.std(axis=1) / 50, np.array(extra)])


# --------------------------------------------------------------------------
# Demo synthesiser: deterministic synthetic calls so seed records have audio.
# --------------------------------------------------------------------------

def synthesize(kind: str, band: tuple[int, int] = (2000, 5000), seconds: float = 4.0, seed: int = 0,
               noise_level: float = 0.04) -> np.ndarray:
    rng = np.random.default_rng(seed)
    t = np.arange(int(SR * seconds)) / SR
    y = np.zeros_like(t)
    lo, hi = band
    if kind == "bird":
        n = rng.integers(5, 10)
        for i in range(n):
            start = rng.uniform(0.1, seconds - 0.4)
            dur = rng.uniform(0.08, 0.25)
            f0, f1 = rng.uniform(lo, hi), rng.uniform(lo, hi)
            sel = (t >= start) & (t < start + dur)
            tt = t[sel] - start
            f = f0 + (f1 - f0) * tt / dur + 300 * np.sin(2 * np.pi * 18 * tt)
            phase = 2 * np.pi * np.cumsum(f) / SR
            y[sel] += np.sin(phase) * np.hanning(sel.sum())
    elif kind == "alarm":  # rapid repeated harsh notes
        for k in range(14):
            start = 0.2 + k * 0.22
            sel = (t >= start) & (t < start + 0.09)
            tt = t[sel] - start
            f = np.linspace(hi, lo, sel.sum())
            y[sel] += (np.sin(2 * np.pi * np.cumsum(f) / SR) + 0.4 * rng.normal(size=sel.sum())) * np.hanning(sel.sum())
    elif kind == "mammal":  # low pulsed calls (sawing / bellows)
        n = rng.integers(3, 7)
        for i in range(n):
            start = 0.2 + i * (seconds - 0.4) / n
            dur = rng.uniform(0.25, 0.5)
            sel = (t >= start) & (t < start + dur)
            tt = t[sel] - start
            f0 = rng.uniform(lo, (lo + hi) / 2)
            sig = sum(np.sin(2 * np.pi * f0 * h * tt) / h for h in range(1, 6))
            y[sel] += sig * np.hanning(sel.sum()) * 0.8
    elif kind == "unknown":  # trilled frog-like pulses in an unusual band
        for k in range(int(seconds * 6)):
            start = 0.1 + k / 6
            sel = (t >= start) & (t < start + 0.05)
            tt = t[sel] - start
            y[sel] += np.sin(2 * np.pi * (lo + (hi - lo) * 0.5) * tt) * np.sin(np.pi * tt / 0.05) * \
                (1 + 0.5 * np.sin(2 * np.pi * 220 * tt))
    elif kind == "rain":
        y += rng.normal(size=t.size) * 0.6
        drops = rng.integers(0, t.size, 300)
        y[drops] += rng.normal(size=drops.size) * 2
        noise_level = 0
    elif kind == "wind":
        w = rng.normal(size=t.size)
        for _ in range(6):
            w = np.convolve(w, np.ones(25) / 25, mode="same")
        y += w * 8 * (1 + 0.5 * np.sin(2 * np.pi * 0.3 * t))
        noise_level = 0.01
    elif kind == "chainsaw":
        f0 = 110
        y += sum(np.sin(2 * np.pi * f0 * h * t + rng.uniform(0, 6)) / h for h in range(1, 12)) * 0.6
        y += rng.normal(size=t.size) * 0.05
    y += rng.normal(size=t.size) * noise_level * (np.max(np.abs(y)) + 1e-9)
    peak = np.max(np.abs(y)) + 1e-9
    return (y / peak * 0.9).astype(np.float32)


def kind_for_species(sid: str) -> str:
    from .ecology import SPECIES
    s = SPECIES.get(sid)
    if s is None:
        return "unknown"
    if sid == "noise_rain":
        return "rain"
    if sid == "noise_wind":
        return "wind"
    if sid == "noise_chainsaw":
        return "chainsaw"
    if sid == "empty_frame":
        return "wind"
    return "bird" if s.taxon == "Bird" else "mammal"


def to_wav_bytes(y: np.ndarray) -> bytes:
    buf = io.BytesIO()
    sf.write(buf, y, SR, format="WAV", subtype="PCM_16")
    return buf.getvalue()
