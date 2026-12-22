"""Image signal-quality checks (blur / night / exposure), saliency-based attention maps,
and a synthetic camera-trap frame generator for demo data."""
from __future__ import annotations

import io
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont
from scipy import ndimage

WORK = 256


def load_image(path: Path | str) -> Image.Image:
    img = Image.open(path)
    img.load()
    return img.convert("RGB")


def _gray(img: Image.Image, size: int = WORK) -> np.ndarray:
    g = img.convert("L").resize((size, int(size * img.height / img.width) or size))
    return np.asarray(g, dtype=np.float32) / 255.0


def quality(img: Image.Image) -> dict:
    g = ndimage.gaussian_filter(_gray(img, 512), 1.0)  # denoise so sensor grain is not read as detail
    lap = ndimage.laplace(g)
    blur_var = float(lap.var() * 1e4)
    brightness = float(g.mean())
    arr = np.asarray(img.resize((128, 128)), dtype=np.float32)
    sat = float((arr.max(axis=2) - arr.min(axis=2)).mean() / 255)
    night = sat < 0.06  # IR camera traps produce near-monochrome frames
    sharp = float(np.clip((blur_var - 1.0) / 3.5, 0, 1))
    expo = float(1 - min(1, abs(brightness - 0.45) / 0.45))
    q = 0.55 * sharp + 0.20 * expo + 0.25 * (0.2 if night else 1.0)
    issues = []
    if sharp < 0.35:
        issues.append("Motion blur / out of focus")
    if night:
        issues.append("Night-vision (IR, monochrome) frame")
    if brightness < 0.15:
        issues.append("Under-exposed")
    if brightness > 0.85:
        issues.append("Over-exposed")
    return {
        "blur_variance": round(blur_var, 2), "sharpness": round(sharp, 3), "brightness": round(brightness, 3),
        "saturation": round(sat, 3), "night": night, "quality": round(float(q), 3), "issues": issues,
        "width": img.width, "height": img.height,
    }


def saliency(img: Image.Image) -> np.ndarray:
    """Spectral-residual saliency (Hou & Zhang, 2007) blended with local colour contrast.
    Used as the attention map when the live model does not expose Grad-CAM activations."""
    g = _gray(img, 128)
    F = np.fft.fft2(g)
    log_amp = np.log(np.abs(F) + 1e-9)
    phase = np.angle(F)
    residual = log_amp - ndimage.uniform_filter(log_amp, size=3)
    sal = np.abs(np.fft.ifft2(np.exp(residual + 1j * phase))) ** 2
    sal = ndimage.gaussian_filter(sal, 3)
    arr = np.asarray(img.resize((g.shape[1], g.shape[0])), dtype=np.float32) / 255
    blurred = ndimage.gaussian_filter(arr, sigma=(12, 12, 0))
    contrast = np.linalg.norm(arr - blurred, axis=2)
    contrast = ndimage.gaussian_filter(contrast, 2)
    def norm(a):
        a = a - a.min()
        return a / (a.max() + 1e-9)
    s = norm(0.5 * norm(sal) + 0.5 * norm(contrast))
    # suppress frame borders and the camera-trap info strip
    s[: max(1, s.shape[0] // 12), :] *= 0.2
    s[-max(1, s.shape[0] // 10):, :] *= 0.2
    return norm(ndimage.gaussian_filter(s, 2))


def bbox_from_saliency(sal: np.ndarray, thresh: float = 0.55) -> tuple[list[float] | None, float]:
    """Return [x, y, w, h] in 0..1 coordinates of the dominant salient blob, and its strength."""
    mask = sal > thresh
    if mask.sum() < 0.004 * sal.size:
        return None, float(sal.mean())
    labels, n = ndimage.label(mask)
    sizes = ndimage.sum(mask, labels, range(1, n + 1))
    best = int(np.argmax(sizes)) + 1
    ys, xs = np.where(labels == best)
    H, W = sal.shape
    x0, x1, y0, y1 = xs.min() / W, (xs.max() + 1) / W, ys.min() / H, (ys.max() + 1) / H
    pad = 0.03
    x0, y0 = max(0, x0 - pad), max(0, y0 - pad)
    x1, y1 = min(1, x1 + pad), min(1, y1 + pad)
    strength = float(sal[labels == best].mean() - sal[~mask].mean())
    return [round(x0, 4), round(y0, 4), round(x1 - x0, 4), round(y1 - y0, 4)], strength


def heatmap_png(sal: np.ndarray, size: tuple[int, int]) -> bytes:
    """Render a transparent viridis-like heatmap PNG for overlaying in the inspector."""
    stops = np.array([[68, 1, 84], [59, 82, 139], [33, 145, 140], [94, 201, 98], [253, 231, 37]], dtype=np.float32)
    v = np.clip(sal, 0, 1)
    idx = v * (len(stops) - 1)
    lo = np.floor(idx).astype(int)
    hi = np.minimum(lo + 1, len(stops) - 1)
    frac = (idx - lo)[..., None]
    rgb = stops[lo] * (1 - frac) + stops[hi] * frac
    alpha = (np.clip((v - 0.15) / 0.85, 0, 1) ** 1.2 * 215)[..., None]
    rgba = np.concatenate([rgb, alpha], axis=2).astype(np.uint8)
    out = Image.fromarray(rgba, "RGBA").resize(size, Image.BILINEAR)
    buf = io.BytesIO()
    out.save(buf, "PNG")
    return buf.getvalue()


def feature_vector(img: Image.Image) -> np.ndarray:
    """Colour histogram (HSV, 24 bins) + edge / texture stats for embedding projection."""
    small = img.resize((96, 96))
    hsv = np.asarray(small.convert("HSV"), dtype=np.float32) / 255
    hist = []
    for c, bins in ((0, 12), (1, 6), (2, 6)):
        h, _ = np.histogram(hsv[..., c], bins=bins, range=(0, 1))
        hist.append(h / h.sum())
    g = _gray(img, 96)
    gx, gy = ndimage.sobel(g, 1), ndimage.sobel(g, 0)
    mag = np.hypot(gx, gy)
    tex = [mag.mean(), mag.std(), g.mean(), g.std(), float(ndimage.laplace(g).var() * 100)]
    return np.concatenate(hist + [np.array(tex)])


# --------------------------------------------------------------------------
# Synthetic camera-trap frames (demo only)
# --------------------------------------------------------------------------

def _font(size: int):
    for name in ("DejaVuSansMono.ttf", "consola.ttf", "Courier New.ttf", "arial.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    return ImageFont.load_default()


def synth_frame(subject: str | None, color=(120, 100, 80), seed: int = 0, night: bool = False,
                blur: float = 0.0, stamp: str = "CAM-07  2026-11-02 06:14:22  12°C") -> Image.Image:
    rng = np.random.default_rng(seed)
    W, H = 960, 640
    base = np.zeros((H, W, 3), dtype=np.float32)
    yy = np.linspace(0, 1, H)[:, None]
    sky = np.array([170, 190, 170]) * (1 - yy) + np.array([70, 95, 55]) * yy
    base[:] = sky[:, None, :].squeeze()[:, None, :] if sky.ndim == 3 else sky[:, None, :]
    noise = ndimage.gaussian_filter(rng.normal(size=(H // 4, W // 4)), 3)
    noise = np.kron(noise, np.ones((4, 4)))[:H, :W]
    base += (noise[..., None] * np.array([18, 30, 14]))
    img = Image.fromarray(np.clip(base, 0, 255).astype(np.uint8))
    d = ImageDraw.Draw(img)
    # tree trunks
    for _ in range(9):
        x = int(rng.uniform(0, W))
        w = int(rng.uniform(14, 46))
        shade = int(rng.uniform(35, 70))
        d.rectangle([x, 0, x + w, int(H * rng.uniform(0.72, 0.85))], fill=(shade, shade - 8, shade - 18))
    # ground
    d.rectangle([0, int(H * 0.78), W, H], fill=(84, 92, 52))
    for _ in range(500):
        x, y = rng.uniform(0, W), rng.uniform(H * 0.74, H)
        d.line([x, y, x + rng.uniform(-6, 6), y - rng.uniform(6, 22)], fill=(60, int(rng.uniform(90, 130)), 45), width=2)
    c = tuple(int(v) for v in color)
    if subject == "quadruped":
        cx, cy = W * rng.uniform(0.38, 0.6), H * 0.6
        bw, bh = 230, 100
        d.ellipse([cx - bw / 2, cy - bh / 2, cx + bw / 2, cy + bh / 2], fill=c)
        d.ellipse([cx + bw / 2 - 40, cy - bh / 2 - 45, cx + bw / 2 + 45, cy - bh / 2 + 25], fill=c)
        for lx in (-80, -45, 50, 85):
            d.rectangle([cx + lx, cy + 25, cx + lx + 18, cy + 115], fill=tuple(max(0, v - 25) for v in c))
        d.polygon([(cx + bw / 2 + 5, cy - bh / 2 - 40), (cx + bw / 2 - 5, cy - bh / 2 - 80),
                   (cx + bw / 2 + 15, cy - bh / 2 - 45)], fill=(50, 45, 40))
    elif subject == "cat":
        cx, cy = W * rng.uniform(0.35, 0.6), H * 0.62
        d.ellipse([cx - 140, cy - 45, cx + 140, cy + 45], fill=c)
        d.ellipse([cx + 110, cy - 85, cx + 185, cy - 15], fill=c)
        for lx in (-110, -80, 70, 100):
            d.rectangle([cx + lx, cy + 20, cx + lx + 16, cy + 105], fill=c)
        d.line([cx - 140, cy - 10, cx - 230, cy - 70], fill=c, width=16)
        for _ in range(60):  # rosettes
            x, y = cx + rng.uniform(-130, 130), cy + rng.uniform(-35, 35)
            d.ellipse([x - 6, y - 6, x + 6, y + 6], outline=(40, 30, 20), width=3)
    elif subject == "bird":
        cx, cy = W * rng.uniform(0.4, 0.6), H * 0.42
        d.line([cx - 160, cy + 38, cx + 160, cy + 38], fill=(60, 45, 30), width=10)
        d.ellipse([cx - 40, cy - 30, cx + 40, cy + 30], fill=c)
        d.ellipse([cx + 22, cy - 50, cx + 60, cy - 12], fill=c)
        d.polygon([(cx + 58, cy - 34), (cx + 80, cy - 28), (cx + 58, cy - 24)], fill=(220, 180, 60))
        d.polygon([(cx - 38, cy), (cx - 95, cy + 20), (cx - 40, cy + 18)], fill=c)
    elif subject == "frog":
        cx, cy = W * 0.5, H * 0.55
        d.ellipse([cx - 220, cy - 30, cx + 220, cy + 60], fill=(50, 110, 40))  # leaf
        d.ellipse([cx - 60, cy - 40, cx + 60, cy + 30], fill=c)
        d.ellipse([cx - 55, cy - 55, cx - 25, cy - 25], fill=(200, 170, 60))
        d.ellipse([cx + 25, cy - 55, cx + 55, cy - 25], fill=(200, 170, 60))
        d.ellipse([cx - 44, cy - 46, cx - 36, cy - 36], fill=(10, 10, 10))
        d.ellipse([cx + 36, cy - 46, cx + 44, cy - 36], fill=(10, 10, 10))
        for sx in (-1, 1):
            d.line([cx + sx * 50, cy + 10, cx + sx * 95, cy + 40], fill=c, width=12)
    if night:
        img = img.convert("L").convert("RGB")
        arr = np.asarray(img, dtype=np.float32) * 0.55 + rng.normal(0, 14, (H, W, 1))
        img = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))
    if blur > 0:
        img = img.filter(ImageFilter.GaussianBlur(blur))
    d = ImageDraw.Draw(img)
    d.rectangle([0, H - 34, W, H], fill=(15, 15, 15))
    d.text((14, H - 28), stamp, fill=(235, 235, 235), font=_font(18))
    return img


def to_jpeg_bytes(img: Image.Image) -> bytes:
    buf = io.BytesIO()
    img.save(buf, "JPEG", quality=88)
    return buf.getvalue()
