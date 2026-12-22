"""Video support: split an .mp4 into candidate key frames + its audio track, using the ffmpeg
binary that ships inside the `imageio-ffmpeg` wheel (no system install needed on Windows).

The sharpest, best-exposed frame becomes the image input and the audio track (if any) becomes the
audio input, so a video runs through exactly the same multimodal pipeline as a paired upload."""
from __future__ import annotations

import subprocess
import uuid
from pathlib import Path

from . import image_processor as ip

import config

MAX_FRAMES = 8


def _ffmpeg() -> str:
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:  # noqa: BLE001
        import shutil
        exe = shutil.which("ffmpeg")
        if not exe:
            raise RuntimeError("Video support needs the imageio-ffmpeg package (pip install imageio-ffmpeg)")
        return exe


def _run(args: list[str], timeout: int = 120) -> subprocess.CompletedProcess:
    return subprocess.run([_ffmpeg(), "-hide_banner", "-loglevel", "error", "-y", *args],
                          capture_output=True, timeout=timeout)


def _duration(path: Path) -> float | None:
    p = subprocess.run([_ffmpeg(), "-hide_banner", "-i", str(path)], capture_output=True, timeout=60)
    txt = p.stderr.decode(errors="ignore")
    if "Duration:" not in txt:
        return None
    h, m, s = txt.split("Duration:")[1].split(",")[0].strip().split(":")
    try:
        return int(h) * 3600 + int(m) * 60 + float(s)
    except ValueError:
        return None


def extract(video_path: Path) -> dict:
    """Returns {key_frame: Path, audio: Path|None, frames: [...], duration, has_audio}."""
    tag = uuid.uuid4().hex[:10]
    dur = _duration(video_path) or 0.0
    fps = MAX_FRAMES / dur if dur > 0 else 1.0
    pattern = config.MEDIA_DIR / f"vid_{tag}_f%02d.jpg"
    _run(["-i", str(video_path), "-vf", f"fps={fps:.4f},scale='min(960,iw)':-2", "-frames:v", str(MAX_FRAMES),
          "-q:v", "3", str(pattern)])
    frame_files = sorted(config.MEDIA_DIR.glob(f"vid_{tag}_f*.jpg"))
    if not frame_files:
        raise ValueError("No video frames could be decoded from this file")

    frames = []
    for i, f in enumerate(frame_files):
        q = ip.quality(ip.load_image(f))
        frames.append({"url": f"/media/{f.name}", "t": round(i / fps, 2) if fps else None,
                       "sharpness": q["sharpness"], "quality": q["quality"]})
    best = max(range(len(frames)), key=lambda i: (frames[i]["quality"], frames[i]["sharpness"]))
    for i, fr in enumerate(frames):
        fr["key"] = i == best

    audio = config.MEDIA_DIR / f"vid_{tag}_audio.wav"
    p = _run(["-i", str(video_path), "-vn", "-ac", "1", "-ar", "22050", "-t", "30", str(audio)])
    has_audio = p.returncode == 0 and audio.exists() and audio.stat().st_size > 4096
    if not has_audio:
        audio.unlink(missing_ok=True)

    return {"key_frame": frame_files[best], "audio": audio if has_audio else None,
            "info": {"url": f"/media/{video_path.name}", "duration": round(dur, 2) if dur else None,
                     "frames": frames, "key_frame_index": best, "has_audio": has_audio,
                     "frames_sampled": len(frames)}}
