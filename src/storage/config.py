"""JSON configuration persistence for LocalFlow user preferences."""

from __future__ import annotations

import json
import logging
from dataclasses import asdict, dataclass, fields
from pathlib import Path

from src.stt.whisper_service import DEFAULT_IDLE_UNLOAD_SECONDS, DEFAULT_MODEL_NAME

logger = logging.getLogger(__name__)

DEFAULT_DATA_DIR = Path("data")
DEFAULT_CONFIG_PATH = DEFAULT_DATA_DIR / "config.json"
DEFAULT_DB_PATH = DEFAULT_DATA_DIR / "localflow.db"

_VALID_PROFILES = frozenset({"eco", "fast_gpu", "zero_vram"})
_VALID_LANGUAGES = frozenset({"auto_en_fa", "en", "fa"})
_VALID_HOTKEY_MODES = frozenset({"push_to_talk", "toggle"})
_VALID_LLM_PROVIDERS = frozenset({"ollama", "openrouter"})


@dataclass
class AppConfig:
    """User preferences persisted in ``data/config.json`` across restarts."""

    profile: str = "eco"
    language_mode: str = "auto_en_fa"
    hotkey: str = "right_ctrl"
    hotkey_mode: str = "push_to_talk"
    auto_edit_enabled: bool = True
    stt_model: str = DEFAULT_MODEL_NAME
    llm_provider: str = "ollama"
    llm_model: str = "qwen3:1.7b"
    ollama_base_url: str = "http://localhost:11434"
    openrouter_api_key: str = ""
    openrouter_model: str = "openrouter/free"
    openrouter_base_url: str = "https://openrouter.ai/api/v1"
    mic_name: str | None = None
    mic_hostapi: str | None = None
    loopback_device_name: str | None = None
    clipboard_restore_delay_ms: int = 200
    stt_idle_unload_seconds: float = DEFAULT_IDLE_UNLOAD_SECONDS
    llm_keep_alive: str = "2m"
    show_floating_mic: bool = True


def _sanitize_config(config: AppConfig) -> AppConfig:
    defaults = AppConfig()
    if config.profile not in _VALID_PROFILES:
        config.profile = defaults.profile
    if config.language_mode not in _VALID_LANGUAGES:
        config.language_mode = defaults.language_mode
    if config.hotkey_mode not in _VALID_HOTKEY_MODES:
        config.hotkey_mode = defaults.hotkey_mode
    if config.llm_provider not in _VALID_LLM_PROVIDERS:
        config.llm_provider = defaults.llm_provider
    if not config.openrouter_model or not str(config.openrouter_model).strip():
        config.openrouter_model = defaults.openrouter_model
    if not config.openrouter_base_url or not str(config.openrouter_base_url).strip():
        config.openrouter_base_url = defaults.openrouter_base_url
    config.openrouter_api_key = str(config.openrouter_api_key or "").strip()
    if not config.hotkey or not str(config.hotkey).strip():
        config.hotkey = defaults.hotkey
    config.auto_edit_enabled = bool(config.auto_edit_enabled)
    config.show_floating_mic = bool(config.show_floating_mic)
    try:
        delay = int(config.clipboard_restore_delay_ms)
        config.clipboard_restore_delay_ms = max(0, min(5000, delay))
    except (TypeError, ValueError):
        config.clipboard_restore_delay_ms = defaults.clipboard_restore_delay_ms
    try:
        unload_s = float(config.stt_idle_unload_seconds)
        config.stt_idle_unload_seconds = max(0.0, unload_s)
    except (TypeError, ValueError):
        config.stt_idle_unload_seconds = defaults.stt_idle_unload_seconds
    return config


def load_config(path: Path | str = DEFAULT_CONFIG_PATH) -> AppConfig:
    """Load ``AppConfig`` from JSON, falling back cleanly to defaults if missing or corrupt."""
    cfg_path = Path(path)
    if not cfg_path.is_file():
        return AppConfig()

    try:
        raw = json.loads(cfg_path.read_text(encoding="utf-8"))
    except Exception as exc:
        logger.warning("Failed to parse config %s (%s); using defaults.", cfg_path, exc)
        return AppConfig()

    if not isinstance(raw, dict):
        logger.warning("Config %s is not a JSON object; using defaults.", cfg_path)
        return AppConfig()

    known_fields = {f.name for f in fields(AppConfig)}
    filtered = {k: v for k, v in raw.items() if k in known_fields}
    return _sanitize_config(AppConfig(**filtered))


def save_config(config: AppConfig, path: Path | str = DEFAULT_CONFIG_PATH) -> Path:
    """Persist ``AppConfig`` atomically as UTF-8 JSON."""
    cfg_path = Path(path)
    cfg_path.parent.mkdir(parents=True, exist_ok=True)
    clean = _sanitize_config(config)
    payload = json.dumps(asdict(clean), indent=2, ensure_ascii=False) + "\n"
    tmp_path = cfg_path.with_suffix(cfg_path.suffix + ".tmp")
    tmp_path.write_text(payload, encoding="utf-8")
    tmp_path.replace(cfg_path)
    return cfg_path
