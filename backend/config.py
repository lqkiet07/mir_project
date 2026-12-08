"""Centralized path and runtime settings for MIR 12-Instrument Studio."""

from dataclasses import dataclass, field
import os
from pathlib import Path
import shutil

from dotenv import dotenv_values

APP_DIR = Path(__file__).resolve().parents[1]
PROJECT_ROOT = APP_DIR.parent
DEFAULT_ENV_PATH = APP_DIR / ".env"

ALLOWED_AUDIO_EXTS = frozenset({".wav", ".mp3", ".m4a", ".ogg", ".flac"})
MAX_UPLOAD_BYTES = 30 * 1024 * 1024
FFMPEG_TIMEOUT_S = 30
GEMINI_TIMEOUT_S = 12.0


def _read_app_env() -> dict[str, str]:
    if not DEFAULT_ENV_PATH.is_file():
        return {}
    raw = dotenv_values(DEFAULT_ENV_PATH)
    return {k: str(v).strip() for k, v in raw.items() if k and v is not None}


def _first_existing(*candidates: Path) -> Path:
    for p in candidates:
        if p.exists():
            return p
    return candidates[0]


def _resolve_bundle_path() -> Path:
    # Check MIR_BUNDLE_PATH override first, then standalone weights/, then legacy workspace path.
    raw = os.environ.get("MIR_BUNDLE_PATH", "").strip() or _read_app_env().get("MIR_BUNDLE_PATH", "")
    if raw:
        cand = Path(raw).expanduser()
        return cand if cand.is_absolute() else (APP_DIR / cand).resolve()

    local_w = APP_DIR / "weights" / "fusion_mir_12_fp16.pt"
    if local_w.is_file():
        return local_w
    legacy_w = PROJECT_ROOT / "team_training" / "04_quoc_kiet" / "output_fusion" / "fusion_mir_12_fp16.pt"
    if legacy_w.is_file():
        return legacy_w
    return local_w


def _resolve_configured_gemini_key() -> str:
    # Only trust mir_app/.env or app-scoped MIR_GEMINI_API_KEY, ignoring unrelated OS GEMINI_API_KEY vars.
    scoped = os.environ.get("MIR_GEMINI_API_KEY", "").strip()
    if scoped:
        return scoped
    return _read_app_env().get("GEMINI_API_KEY", "")


def _resolve_configured_gemini_model() -> str:
    scoped = os.environ.get("MIR_GEMINI_MODEL", "").strip()
    if scoped:
        return scoped
    env_model = _read_app_env().get("GEMINI_MODEL", "")
    if env_model:
        return env_model
    return os.environ.get("GEMINI_MODEL", "").strip() or "gemini-2.0-flash"


@dataclass(frozen=True)
class AppSettings:
    """Resolved file paths and runtime flags loaded at application startup."""

    project_root: Path = PROJECT_ROOT
    bundle_path: Path = field(default_factory=_resolve_bundle_path)
    kb_path: Path = field(
        default_factory=lambda: _first_existing(
            APP_DIR / "data" / "knowledge_base.csv",
            PROJECT_ROOT / "knowledge_base.csv",
        )
    )
    samples_dir: Path = field(
        default_factory=lambda: _first_existing(
            APP_DIR / "data" / "preview_mixes",
            PROJECT_ROOT / "multilabel_dataset_out" / "preview_mixes",
        )
    )
    audio_config_path: Path = field(
        default_factory=lambda: _first_existing(
            APP_DIR / "data" / "audio_config.json",
            PROJECT_ROOT / "multilabel_dataset_out" / "audio_config.json",
        )
    )
    cnn14_thresholds_path: Path = field(
        default_factory=lambda: _first_existing(
            APP_DIR / "data" / "thresholds_cnn14.json",
            PROJECT_ROOT / "team_training" / "04_quoc_kiet" / "output_multi_crnn" / "outputs" / "thresholds_multilabel_cnn14.json",
        )
    )
    crnn_thresholds_path: Path = field(
        default_factory=lambda: _first_existing(
            APP_DIR / "data" / "thresholds_crnn.json",
            PROJECT_ROOT / "team_training" / "04_quoc_kiet" / "output_multi" / "outputs" / "thresholds_multilabel_crnn.json",
        )
    )
    frontend_dist: Path = APP_DIR / "frontend" / "dist"
    gemini_api_key: str = field(default_factory=_resolve_configured_gemini_key)
    gemini_model: str = field(default_factory=_resolve_configured_gemini_model)

    @property
    def ffmpeg_available(self) -> bool:
        return shutil.which("ffmpeg") is not None


def get_settings() -> AppSettings:
    """Read current settings cleanly on demand."""
    return AppSettings(
        bundle_path=_resolve_bundle_path(),
        gemini_api_key=_resolve_configured_gemini_key(),
        gemini_model=_resolve_configured_gemini_model(),
    )
