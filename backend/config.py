"""Runtime configuration, read from environment variables (or a .env file)."""
from __future__ import annotations

import os
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent


def _load_dotenv() -> None:
    env_path = BASE_DIR / ".env"
    if not env_path.exists():
        return
    for line in env_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))


_load_dotenv()


def _bool(name: str, default: bool) -> bool:
    return os.getenv(name, str(default)).strip().lower() in {"1", "true", "yes", "on"}


DATA_DIR = Path(os.getenv("CANOPY_DATA_DIR", BASE_DIR / "data"))
CHROMA_DIR = DATA_DIR / "chroma"
MEDIA_DIR = DATA_DIR / "media"
SAMPLES_DIR = DATA_DIR / "samples"
OBS_LOG = DATA_DIR / "observations.json"
SETTINGS_FILE = DATA_DIR / "settings.json"
MODELS_DIR = BASE_DIR / "models"

for _d in (DATA_DIR, CHROMA_DIR, MEDIA_DIR, SAMPLES_DIR, MODELS_DIR):
    _d.mkdir(parents=True, exist_ok=True)

EMBED_DIM = 64

USE_ONNX_IMAGE = _bool("USE_ONNX_IMAGE", True)
IMAGE_ONNX_PATH = Path(os.getenv("IMAGE_ONNX_PATH", MODELS_DIR / "wildwatch_image_model.onnx"))
IMAGE_LABELS_PATH = Path(os.getenv("IMAGE_LABELS_PATH", MODELS_DIR / "image_labels.json"))

USE_ONNX_AUDIO = _bool("USE_ONNX_AUDIO", True)
AUDIO_ONNX_PATH = Path(os.getenv("AUDIO_ONNX_PATH", MODELS_DIR / "wildwatch_audio_model.onnx"))
AUDIO_LABELS_PATH = Path(os.getenv("AUDIO_LABELS_PATH", MODELS_DIR / "audio_labels.json"))

# Learned weights of the self-supervised adapter. The ONNX models above are never written.
SSL_ADAPTER_PATH = Path(os.getenv("SSL_ADAPTER_PATH", MODELS_DIR / "ssl_adapter.npz"))

# Test-time augmentation: also run the model on a few slightly changed copies of each upload. It adds a calibrated
# confidence next to the raw one and never changes the bucket. Its temperature and measured results are in this file.
TTA_ENABLED = _bool("TTA_ENABLED", True)
TTA_CALIBRATION_PATH = Path(os.getenv("TTA_CALIBRATION_PATH", MODELS_DIR / "tta_calibration.json"))

USE_LIVE_MODELS = _bool("USE_LIVE_MODELS", False)
EI_AUDIO_EIM = os.getenv("EI_AUDIO_EIM", "")
EI_IMAGE_EIM = os.getenv("EI_IMAGE_EIM", "")
EI_AUDIO_URL = os.getenv("EI_AUDIO_URL", "")
EI_IMAGE_URL = os.getenv("EI_IMAGE_URL", "")
EI_API_KEY = os.getenv("EI_API_KEY", "")
EI_TIMEOUT = float(os.getenv("EI_TIMEOUT", "15"))

# Live web evidence (GBIF, iNaturalist, xeno-canto). Set WEB_LOOKUP=false to never contact them.
WEB_LOOKUP = _bool("WEB_LOOKUP", True)
XENO_CANTO_KEY = os.getenv("XENO_CANTO_KEY", "")

DEFAULT_SETTINGS = {
    "known_threshold": 0.70,
    "novelty_threshold": 0.62,
    "min_signal_quality": 0.40,
    "min_snr_db": 3.0,
}

CORS_ORIGINS = [o.strip() for o in os.getenv(
    "CORS_ORIGINS", "http://localhost:5173,http://127.0.0.1:5173").split(",") if o.strip()]
