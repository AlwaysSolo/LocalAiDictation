"""LocalFlow Phase 3 desktop runner wiring tray, HUD, hotkeys, STT, LLM, and SendInput.

Example:
    .\\.venv\\Scripts\\python.exe -m src.ui.app
    .\\.venv\\Scripts\\python.exe -m src.ui.app --hotkey ctrl+alt+space --hotkey-mode toggle --profile eco
"""

from __future__ import annotations

import argparse
import logging
import os
import signal
import sys
import threading
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from src.audio.devices import AudioDeviceError
from src.audio.recorder import MicRecorder, MicRecorderConfig
from src.llm.editor import AutoEditor
from src.llm.ollama_client import OllamaClient, OllamaConfig
from src.llm.openrouter_client import OpenRouterClient, OpenRouterConfig
from src.llm.snippet_matcher import match_snippets, restore_placeholders
from src.llm.text_cleanup import strip_noise_tags, strip_trailing_period
from src.storage.config import (
    DEFAULT_CONFIG_PATH,
    DEFAULT_DB_PATH,
    AppConfig,
    load_config,
    save_config,
)
from src.storage.database import Database
from src.storage.history import HistoryRepository
from src.storage.meetings import MeetingRepository
from src.storage.snippets import SnippetRepository
from src.storage.tone_rules import ToneMatch, ToneRulesRepository
from src.storage.vocabulary import VocabularyRepository
from src.stt.language import LanguageMode
from src.stt.whisper_service import DEFAULT_MODEL_NAME, ComputeDevice, WhisperConfig, WhisperService
from src.win32.active_window import ActiveWindowInfo, capture_active_window
from src.win32.hotkeys import DEFAULT_HOTKEY, GlobalHotkeyListener, HotkeyMode, HotkeyStateMachine
from src.win32.injector import InjectorConfig, TextInjector

logger = logging.getLogger(__name__)

ResourceProfileKey = Literal["eco", "fast_gpu", "zero_vram"]


@dataclass(frozen=True)
class ResourceProfileSpec:
    """Locked resource profile configuration combining STT + Ollama settings."""

    key: ResourceProfileKey
    menu_label: str
    short_label: str
    stt_device: ComputeDevice
    stt_compute_type: str
    stt_cpu_threads: int
    stt_idle_unload_s: float
    llm_num_gpu: int | None
    llm_keep_alive: str
    llm_timeout_s: float


RESOURCE_PROFILES: dict[ResourceProfileKey, ResourceProfileSpec] = {
    "eco": ResourceProfileSpec(
        key="eco",
        menu_label="Eco (~1GB peak, 0GB idle)",
        short_label="Eco ~1GB",
        stt_device="cuda",
        stt_compute_type="int8_float16",
        stt_cpu_threads=8,
        stt_idle_unload_s=300.0,
        llm_num_gpu=0,
        llm_keep_alive="2m",
        llm_timeout_s=45.0,
    ),
    "fast_gpu": ResourceProfileSpec(
        key="fast_gpu",
        menu_label="Fast GPU (~2.5GB peak, 0GB idle)",
        short_label="Fast GPU",
        stt_device="cuda",
        stt_compute_type="int8_float16",
        stt_cpu_threads=8,
        stt_idle_unload_s=300.0,
        llm_num_gpu=None,
        llm_keep_alive="2m",
        llm_timeout_s=45.0,
    ),
    "zero_vram": ResourceProfileSpec(
        key="zero_vram",
        menu_label="Zero-VRAM / Gaming (0MB VRAM)",
        short_label="Zero-VRAM",
        stt_device="cpu",
        stt_compute_type="int8",
        stt_cpu_threads=8,
        stt_idle_unload_s=300.0,
        llm_num_gpu=0,
        llm_keep_alive="2m",
        llm_timeout_s=45.0,
    ),
}


def build_configs_for_profile(
    profile_key: ResourceProfileKey,
    *,
    language_mode: LanguageMode = "auto_en_fa",
    stt_model: str = DEFAULT_MODEL_NAME,
    llm_model: str = "qwen3:1.7b",
    ollama_base_url: str = "http://localhost:11434",
    stt_idle_unload_seconds: float | None = None,
    llm_keep_alive: str | None = None,
) -> tuple[WhisperConfig, OllamaConfig]:
    """Construct synchronized Whisper and Ollama configs for the given profile."""
    spec = RESOURCE_PROFILES[profile_key]
    unload_s = spec.stt_idle_unload_s if stt_idle_unload_seconds is None else (
        None if stt_idle_unload_seconds <= 0 else float(stt_idle_unload_seconds)
    )
    keep_alive = spec.llm_keep_alive if llm_keep_alive is None else llm_keep_alive
    whisper_cfg = WhisperConfig(
        model_name=stt_model,
        device=spec.stt_device,
        compute_type=spec.stt_compute_type,
        cpu_threads=spec.stt_cpu_threads,
        language_mode=language_mode,
        idle_unload_seconds=unload_s,
    )
    ollama_cfg = OllamaConfig(
        base_url=ollama_base_url,
        model=llm_model,
        keep_alive=keep_alive,
        num_ctx=2048,
        num_gpu=spec.llm_num_gpu,
        timeout_s=spec.llm_timeout_s,
    )
    return whisper_cfg, ollama_cfg


def build_llm_client(app_config: AppConfig, ollama_cfg: OllamaConfig) -> OllamaClient | OpenRouterClient:
    """Create either the default local ``OllamaClient`` or optional ``OpenRouterClient``."""
    if app_config.llm_provider == "openrouter":
        return OpenRouterClient(
            OpenRouterConfig(
                base_url=app_config.openrouter_base_url,
                api_key=app_config.openrouter_api_key,
                model=app_config.openrouter_model,
                timeout_s=15.0,
            )
        )
    return OllamaClient(ollama_cfg)


@dataclass(frozen=True)
class DictationOutcome:
    """Result returned by one execution of ``run_dictation_pipeline``."""

    skipped: bool
    injected_text: str
    auto_edit_used: bool = False
    used_fallback: bool = False
    fallback_reason: str | None = None
    tone: str = "default"
    tone_rule: str = "Default"
    whisper_prompt: str | None = None
    snippet_matched: bool = False
    snippet_mode: str | None = None
    snippet_triggers: tuple[str, ...] = ()
    stt_warning: str | None = None
    edit_latency_s: float = 0.0
    edit_model: str = ""
    detected_language: str = "en"
    duration_s: float = 0.0
    cancelled: bool = False


def run_dictation_pipeline(
    audio: Any,
    *,
    stt: Any,
    editor: Any,
    injector: Any,
    language_mode: LanguageMode,
    auto_edit_enabled: bool = True,
    tone: str = "default",
    tone_rule: str = "Default",
    vocabulary_repo: VocabularyRepository | None = None,
    snippets_repo: SnippetRepository | None = None,
    on_stage: Callable[[str, str], None] | None = None,
    should_cancel: Callable[[], bool] | None = None,
) -> DictationOutcome:
    """Execute Transcribe (vocab) -> Noise Strip -> Snippet Match -> optional Auto-Edit -> Smart Punct -> Inject.

    Both custom vocabulary ``initial_prompt`` AND Voice Snippets run OUTSIDE
    ``auto_edit_enabled`` so they work identically in fast RAW mode and AI mode.
    Full-utterance (``exact``) snippets bypass ``AutoEditor`` completely; ``inline``
    snippets protect verbatim URLs/templates using ``__SNIPPET_N__`` placeholders.
    """
    if should_cancel is not None and should_cancel():
        return DictationOutcome(skipped=True, injected_text="", tone=tone, tone_rule=tone_rule, cancelled=True)

    if on_stage is not None:
        if hasattr(stt, "is_loaded") and not stt.is_loaded:
            on_stage("warming", "Loading model…")
        else:
            on_stage("transcribing", "Transcribing…")

    lang_hint = language_mode if language_mode in ("en", "fa") else None
    whisper_prompt = (
        vocabulary_repo.build_whisper_prompt(language=lang_hint)
        if vocabulary_repo is not None
        else None
    )

    if whisper_prompt:
        stt_res = stt.transcribe(audio, language_mode=language_mode, initial_prompt=whisper_prompt)
    else:
        stt_res = stt.transcribe(audio, language_mode=language_mode)

    stt_warning = getattr(stt_res, "warning", None)
    detected_lang = str(getattr(stt_res, "language", "en") or "en")
    duration_s = float(getattr(stt_res, "duration_s", 0.0) or 0.0)

    if should_cancel is not None and should_cancel():
        return DictationOutcome(
            skipped=True,
            injected_text="",
            tone=tone,
            tone_rule=tone_rule,
            whisper_prompt=whisper_prompt,
            stt_warning=stt_warning,
            detected_language=detected_lang,
            duration_s=duration_s,
            cancelled=True,
        )

    cleaned_stt_text = strip_noise_tags(stt_res.text) if not stt_res.skipped else ""
    if stt_res.skipped or not cleaned_stt_text:
        return DictationOutcome(
            skipped=True,
            injected_text="",
            tone=tone,
            tone_rule=tone_rule,
            whisper_prompt=whisper_prompt,
            stt_warning=stt_warning,
            detected_language=detected_lang,
            duration_s=duration_s,
        )

    enabled_snippets = (
        snippets_repo.list_entries(enabled_only=True)
        if snippets_repo is not None
        else ()
    )
    snip_match = match_snippets(cleaned_stt_text, enabled_snippets)

    # Full-utterance exact snippet: bypass AutoEditor completely in both AI and RAW modes.
    if snip_match.mode == "exact" and snip_match.exact_expansion is not None:
        injector.inject_text(snip_match.exact_expansion)
        return DictationOutcome(
            skipped=False,
            injected_text=snip_match.exact_expansion,
            auto_edit_used=False,
            tone=tone,
            tone_rule=tone_rule,
            whisper_prompt=whisper_prompt,
            snippet_matched=True,
            snippet_mode="exact",
            snippet_triggers=snip_match.matched_triggers,
            stt_warning=stt_warning,
            detected_language=detected_lang,
            duration_s=duration_s,
        )

    final_text = cleaned_stt_text
    used_fallback = False
    fallback_reason: str | None = None
    auto_edit_used = False
    edit_latency_s = 0.0
    edit_model = ""

    if snip_match.mode == "inline":
        if auto_edit_enabled:
            if on_stage is not None:
                on_stage("editing", "Editing…")
            llm_vocab = (
                vocabulary_repo.get_prompt_terms(language=stt_res.language)
                if vocabulary_repo is not None
                else None
            )
            edit_kwargs: dict[str, Any] = {"language": stt_res.language}
            if tone and tone != "default":
                edit_kwargs["tone"] = tone
            if llm_vocab:
                edit_kwargs["vocabulary"] = llm_vocab
            edit_res = editor.edit(snip_match.text_for_llm, **edit_kwargs)
            edit_latency_s = float(getattr(edit_res, "latency_s", 0.0))
            edit_model = str(getattr(edit_res, "model", ""))
            restored, missing = restore_placeholders(edit_res.text, snip_match.placeholders)
            if missing:
                # Safe fallback: LLM dropped a placeholder token; keep raw text + exact expansions.
                final_text, _ = restore_placeholders(snip_match.text_for_llm, snip_match.placeholders)
                used_fallback = True
                fallback_reason = f"snippet_token_dropped:{','.join(missing)}"
            else:
                final_text = restored
                used_fallback = edit_res.used_fallback
                fallback_reason = edit_res.fallback_reason
                auto_edit_used = not edit_res.used_fallback
        else:
            # RAW mode: restore exact inline snippet expansions directly (zero LLM call).
            final_text, _ = restore_placeholders(snip_match.text_for_llm, snip_match.placeholders)
    elif auto_edit_enabled:
        if on_stage is not None:
            on_stage("editing", "Editing…")
        llm_vocab = (
            vocabulary_repo.get_prompt_terms(language=stt_res.language)
            if vocabulary_repo is not None
            else None
        )
        edit_kwargs = {"language": stt_res.language}
        if tone and tone != "default":
            edit_kwargs["tone"] = tone
        if llm_vocab:
            edit_kwargs["vocabulary"] = llm_vocab
        edit_res = editor.edit(cleaned_stt_text, **edit_kwargs)
        edit_latency_s = float(getattr(edit_res, "latency_s", 0.0))
        edit_model = str(getattr(edit_res, "model", ""))
        final_text = edit_res.text
        used_fallback = edit_res.used_fallback
        fallback_reason = edit_res.fallback_reason
        auto_edit_used = True

    if should_cancel is not None and should_cancel():
        return DictationOutcome(
            skipped=True,
            injected_text="",
            tone=tone,
            tone_rule=tone_rule,
            whisper_prompt=whisper_prompt,
            stt_warning=stt_warning,
            detected_language=detected_lang,
            duration_s=duration_s,
            cancelled=True,
        )

    final_text = strip_trailing_period(final_text)
    injector.inject_text(final_text)
    return DictationOutcome(
        skipped=False,
        injected_text=final_text,
        auto_edit_used=auto_edit_used,
        used_fallback=used_fallback,
        fallback_reason=fallback_reason,
        tone=tone,
        tone_rule=tone_rule,
        whisper_prompt=whisper_prompt,
        snippet_matched=(snip_match.mode != "none"),
        snippet_mode=(snip_match.mode if snip_match.mode != "none" else None),
        snippet_triggers=snip_match.matched_triggers,
        stt_warning=stt_warning,
        edit_latency_s=edit_latency_s,
        edit_model=edit_model,
        detected_language=detected_lang,
        duration_s=duration_s,
    )


def _pretty_hotkey(spec: str) -> str:
    return " + ".join(part.replace("_", " ").title() for part in spec.split("+"))


def run_app(args: argparse.Namespace) -> int:
    """Launch the PySide6 tray app, floating HUD, and global dictation pipeline."""
    from PySide6.QtCore import QObject, QTimer, Signal
    from PySide6.QtWidgets import QApplication, QSystemTrayIcon

    from src.ui.hud import FloatingHUD
    from src.ui.mic_dock import FloatingMicDock
    from src.ui.notifications import NotificationManager
    from src.ui.tray import LocalFlowTray

    class _AppBridge(QObject):
        hud_state = Signal(str, str)
        audio_level = Signal(float)
        tray_status = Signal(str, str)
        tray_telemetry = Signal(str)
        toast = Signal(str, str, str)

    def _resolve_initial_config(cli_args: argparse.Namespace) -> AppConfig:
        cfg = load_config(cli_args.config)
        if cli_args.profile is not None:
            cfg.profile = cli_args.profile
        if cli_args.language is not None:
            cfg.language_mode = cli_args.language
        if cli_args.hotkey is not None:
            cfg.hotkey = cli_args.hotkey
        if cli_args.hotkey_mode is not None:
            cfg.hotkey_mode = cli_args.hotkey_mode
        if cli_args.stt_model is not None:
            cfg.stt_model = cli_args.stt_model
        if cli_args.llm_model is not None:
            cfg.llm_model = cli_args.llm_model
        if cli_args.ollama_url is not None:
            cfg.ollama_base_url = cli_args.ollama_url
        if cli_args.mic_name is not None:
            cfg.mic_name = cli_args.mic_name
        if cli_args.mic_hostapi is not None:
            cfg.mic_hostapi = cli_args.mic_hostapi
        if cli_args.restore_delay_ms is not None:
            cfg.clipboard_restore_delay_ms = cli_args.restore_delay_ms
        if cli_args.no_llm or cli_args.no_auto_edit:
            cfg.auto_edit_enabled = False
        return cfg

    class _LocalFlowController:
        def __init__(self, qt_app: QApplication) -> None:
            self.qt_app = qt_app
            self.bridge = _AppBridge()
            self._state_lock = threading.Lock()
            self._mic_op_lock = threading.Lock()
            self._cancel_start = False
            self._busy = False
            self._recording = False
            self._warming_up = False
            self._pipeline_session_id = 0
            self._shutting_down = False

            self._config_path = args.config
            self.app_config = _resolve_initial_config(args)
            self._db = Database(args.db)
            self._vocab_repo = VocabularyRepository(self._db)
            self._tone_repo = ToneRulesRepository(self._db)
            self._snippets_repo = SnippetRepository(self._db)
            self._meetings_repo = MeetingRepository(self._db)
            self._history_repo = HistoryRepository(self._db)
            self._notetaker: Any | None = None
            self._settings_win: Any | None = None
            self._meeting_busy = False
            self._hotkey_detecting = False
            self._notifier = NotificationManager(
                emit_toast=lambda title, body, sev: self.bridge.toast.emit(title, body, sev),
                emit_hud=lambda state, label: self.bridge.hud_state.emit(state, label),
                cooldown_s=30.0,
            )

            self._captured_window = ActiveWindowInfo()
            self._captured_tone = ToneMatch(
                tone="default",
                rule_name="Default",
                exe_name="",
                window_title="",
                matched_by="default",
            )

            self.language_mode: LanguageMode = self.app_config.language_mode  # type: ignore[assignment]
            self.hotkey_mode: HotkeyMode = self.app_config.hotkey_mode  # type: ignore[assignment]
            self.profile_key: ResourceProfileKey = self.app_config.profile  # type: ignore[assignment]
            self.auto_edit_enabled: bool = self.app_config.auto_edit_enabled
            self.hotkey_spec: str = self.app_config.hotkey

            whisper_cfg, ollama_cfg = build_configs_for_profile(
                self.profile_key,
                language_mode=self.language_mode,
                stt_model=self.app_config.stt_model,
                llm_model=self.app_config.llm_model,
                ollama_base_url=self.app_config.ollama_base_url,
                stt_idle_unload_seconds=self.app_config.stt_idle_unload_seconds,
                llm_keep_alive=self.app_config.llm_keep_alive,
            )
            self._stt = WhisperService(whisper_cfg)
            self._ollama_client = build_llm_client(self.app_config, ollama_cfg)
            self._editor = AutoEditor(self._ollama_client)
            self._recorder = MicRecorder(
                MicRecorderConfig(
                    sample_rate=16000,
                    device_name=self.app_config.mic_name,
                    device_hostapi=self.app_config.mic_hostapi,
                ),
                on_level=self._on_audio_level,
            )
            self._injector = TextInjector(
                InjectorConfig(
                    clipboard_restore_delay_ms=self.app_config.clipboard_restore_delay_ms,
                    async_restore=True,
                )
            )

            self.hud = FloatingHUD()
            self.hud.set_language_mode(self.language_mode)
            self.hud.set_profile_label(RESOURCE_PROFILES[self.profile_key].short_label)
            self.hud.set_auto_edit_enabled(self.auto_edit_enabled)

            self.mic_dock = FloatingMicDock()

            self.tray = LocalFlowTray(
                auto_edit_enabled=self.auto_edit_enabled,
                show_floating_mic=self.app_config.show_floating_mic,
                language_mode=self.language_mode,
                hotkey_mode=self.hotkey_mode,
                profile_key=self.profile_key,
                profile_items=[(p.key, p.menu_label) for p in RESOURCE_PROFILES.values()],
                hotkey_label=_pretty_hotkey(self.hotkey_spec),
            )

            self._hotkey_sm = HotkeyStateMachine(
                hotkey=self.hotkey_spec,
                mode=self.hotkey_mode,
                on_start=self._on_hotkey_start,
                on_stop=self._on_hotkey_stop,
                on_cancel=self._on_hotkey_cancel,
            )
            self._listener = GlobalHotkeyListener(self._hotkey_sm)

            self._wire_signals()

        def _wire_signals(self) -> None:
            def _show_toast(title: str, body: str, severity: str) -> None:
                icon = (
                    QSystemTrayIcon.MessageIcon.Critical
                    if severity == "error"
                    else QSystemTrayIcon.MessageIcon.Information
                    if severity == "info"
                    else QSystemTrayIcon.MessageIcon.Warning
                )
                self.tray.showMessage(title, body, icon, 3500)

            self.bridge.hud_state.connect(self.hud.set_state)
            self.bridge.hud_state.connect(self.mic_dock.set_state)
            self.bridge.audio_level.connect(self.hud.set_audio_level)
            self.bridge.audio_level.connect(self.mic_dock.set_audio_level)
            self.bridge.tray_status.connect(self.tray.update_status)
            self.bridge.tray_telemetry.connect(self.tray.update_telemetry)
            self.bridge.toast.connect(_show_toast)

            self.mic_dock.hold_started.connect(self._on_mouse_hold_start)
            self.mic_dock.hold_released.connect(self._on_mouse_hold_stop)

            self.tray.toggle_recording_requested.connect(self._toggle_from_tray)
            self.tray.open_notetaker_requested.connect(self.open_notetaker)
            self.tray.open_settings_requested.connect(self.open_settings)
            self.tray.auto_edit_toggled.connect(self.set_auto_edit_enabled)
            self.tray.floating_mic_toggled.connect(self.set_floating_mic_enabled)
            self.tray.language_selected.connect(self.set_language_mode)
            self.tray.hotkey_mode_selected.connect(self.set_hotkey_mode)
            self.tray.profile_selected.connect(self.set_profile)
            self.tray.quit_requested.connect(self.shutdown)

            self._telemetry_timer = QTimer(self.qt_app)
            self._telemetry_timer.setInterval(3000)
            self._telemetry_timer.timeout.connect(self._emit_telemetry)

        def start(self) -> None:
            self.tray.show()
            if self.app_config.show_floating_mic:
                self.mic_dock.show()
            self._update_idle_status()
            self._emit_telemetry()
            self._telemetry_timer.start()
            try:
                self._listener.start()
            except Exception as exc:
                logger.exception("Global hotkey listener failed to start: %s", exc)
                self._notifier.notify_hotkey_error(str(exc))
            logger.info(
                "LocalFlow ready | hotkey=%s (%s) | profile=%s | lang=%s | auto_edit=%s | restore_delay=%dms | vocab=%d",
                self.hotkey_spec,
                self.hotkey_mode,
                self.profile_key,
                self.language_mode,
                "AI" if self.auto_edit_enabled else "RAW",
                self.app_config.clipboard_restore_delay_ms,
                len(self._vocab_repo.list_entries(enabled_only=True)),
            )

        def _persist_config(self) -> None:
            try:
                save_config(self.app_config, self._config_path)
            except Exception as exc:
                logger.warning("Failed to persist config to %s: %s", self._config_path, exc)

        def _format_telemetry(self) -> str:
            with self._state_lock:
                stt = self._stt
                prof = RESOURCE_PROFILES[self.profile_key].short_label
                if not self.auto_edit_enabled:
                    llm_name = "OFF (RAW)"
                elif self.app_config.llm_provider == "openrouter":
                    llm_name = f"OpenRouter ({self.app_config.openrouter_model})"
                else:
                    llm_name = self.app_config.llm_model
            if stt.is_loaded:
                dev = stt.device_used or stt.config.device
                ct = stt.compute_type_used or stt.config.compute_type
                stt_status = f"STT loaded ({dev}/{ct})"
            else:
                stt_status = "STT idle (0 MB VRAM)"
            return f"{prof} • {stt_status} • LLM: {llm_name}"

        def _emit_telemetry(self) -> None:
            self.bridge.tray_telemetry.emit(self._format_telemetry())

        def _update_idle_status(self) -> None:
            prof = RESOURCE_PROFILES[self.profile_key].short_label
            mode_badge = "AI" if self.auto_edit_enabled else "RAW"
            if self._meeting_busy:
                self.bridge.tray_status.emit("recording", f"Meeting active • {prof}")
            else:
                self.bridge.tray_status.emit("idle", f"Ready • {prof} • {self.language_mode} • {mode_badge}")
            self._emit_telemetry()

        def _on_meeting_busy_changed(self, busy: bool) -> None:
            with self._state_lock:
                self._meeting_busy = bool(busy)
            self._update_idle_status()

        def open_notetaker(self) -> None:
            if self._notetaker is None:
                from src.ui.notetaker import MeetingNotetakerWindow

                def _get_whisper_prompt() -> str | None:
                    lang_hint = self.language_mode if self.language_mode in ("en", "fa") else None
                    return self._vocab_repo.build_whisper_prompt(language=lang_hint)

                self._notetaker = MeetingNotetakerWindow(
                    meetings_repo=self._meetings_repo,
                    get_stt=lambda: self._stt,
                    get_ollama_client=lambda: self._ollama_client,
                    get_language_mode=lambda: self.language_mode,
                    get_whisper_prompt=_get_whisper_prompt,
                    get_mic_config=lambda: (self.app_config.mic_name, self.app_config.mic_hostapi),
                    get_default_loopback=lambda: self.app_config.loopback_device_name,
                )
                self._notetaker.busy_changed.connect(self._on_meeting_busy_changed)
                self._notetaker.notify_requested.connect(
                    lambda title, body: self.bridge.toast.emit(title, body, "warning")
                )
            else:
                self._notetaker.refresh_meetings()
            self._notetaker.show()
            self._notetaker.raise_()
            self._notetaker.activateWindow()

        def open_settings(self) -> None:
            if self._settings_win is None:
                from src.ui.settings_window import SettingsWindow

                self._settings_win = SettingsWindow(
                    config=self.app_config,
                    tone_repo=self._tone_repo,
                    vocab_repo=self._vocab_repo,
                    snippets_repo=self._snippets_repo,
                    history_repo=self._history_repo,
                    get_telemetry=self._format_telemetry,
                    on_detect_mode_changed=self._set_hotkey_detecting,
                    use_global_hook_for_detect=True,
                )
                self._settings_win.config_applied.connect(self.apply_settings)
            else:
                self._settings_win.load_from_config(self.app_config)
                self._settings_win.refresh_audio_devices()
                self._settings_win.refresh_tone_rules()
                self._settings_win.refresh_vocabulary()
                self._settings_win.refresh_snippets()
                self._settings_win.refresh_history()
            self._settings_win.show()
            self._settings_win.raise_()
            self._settings_win.activateWindow()

        def _on_detected_key(self, key_name: str, is_press: bool) -> None:
            win = self._settings_win
            if win is not None:
                win.enqueue_detected_key(key_name, is_press)

        def _set_hotkey_detecting(self, active: bool) -> None:
            with self._state_lock:
                self._hotkey_detecting = bool(active)
            if active:
                self._listener.set_key_interceptor(self._on_detected_key)
                self._hotkey_sm.force_idle()
            else:
                self._listener.set_key_interceptor(None)

        def apply_settings(self, new_cfg: AppConfig) -> None:
            """Apply Settings changes live to tray, HUD, hotkeys, audio, and models."""
            old_cfg = self.app_config
            if new_cfg.hotkey != old_cfg.hotkey:
                try:
                    self._hotkey_sm.set_hotkey(new_cfg.hotkey)
                    self.hotkey_spec = new_cfg.hotkey
                    self.tray.sync_hotkey_label(_pretty_hotkey(new_cfg.hotkey))
                except ValueError as exc:
                    self._notifier.notify_hotkey_error(str(exc))
                    return

            self.app_config = new_cfg
            self.language_mode = new_cfg.language_mode  # type: ignore[assignment]
            self.hotkey_mode = new_cfg.hotkey_mode  # type: ignore[assignment]
            self.profile_key = new_cfg.profile  # type: ignore[assignment]
            self.auto_edit_enabled = new_cfg.auto_edit_enabled
            self._hotkey_sm.set_mode(self.hotkey_mode)

            self.hud.set_language_mode(self.language_mode)
            self.hud.set_profile_label(RESOURCE_PROFILES[self.profile_key].short_label)
            self.hud.set_auto_edit_enabled(self.auto_edit_enabled)
            self.tray.sync_language(self.language_mode)
            self.tray.sync_hotkey_mode(self.hotkey_mode)
            self.tray.sync_profile(self.profile_key)
            self.tray.sync_auto_edit(self.auto_edit_enabled)
            self.tray.sync_floating_mic(new_cfg.show_floating_mic)
            if new_cfg.show_floating_mic:
                self.mic_dock.show()
            else:
                self.mic_dock.hide()

            if not self._recorder.is_recording:
                self._recorder = MicRecorder(
                    MicRecorderConfig(
                        sample_rate=16000,
                        device_name=new_cfg.mic_name,
                        device_hostapi=new_cfg.mic_hostapi,
                    ),
                    on_level=self._on_audio_level,
                )
            self._injector = TextInjector(
                InjectorConfig(
                    clipboard_restore_delay_ms=new_cfg.clipboard_restore_delay_ms,
                    async_restore=True,
                )
            )
            self._persist_config()

            models_changed = (
                new_cfg.profile != old_cfg.profile
                or new_cfg.stt_model != old_cfg.stt_model
                or new_cfg.llm_provider != old_cfg.llm_provider
                or new_cfg.llm_model != old_cfg.llm_model
                or new_cfg.ollama_base_url != old_cfg.ollama_base_url
                or new_cfg.openrouter_api_key != old_cfg.openrouter_api_key
                or new_cfg.openrouter_model != old_cfg.openrouter_model
                or new_cfg.openrouter_base_url != old_cfg.openrouter_base_url
                or new_cfg.stt_idle_unload_seconds != old_cfg.stt_idle_unload_seconds
                or new_cfg.llm_keep_alive != old_cfg.llm_keep_alive
            )
            if models_changed:
                whisper_cfg, ollama_cfg = build_configs_for_profile(
                    self.profile_key,
                    language_mode=self.language_mode,
                    stt_model=new_cfg.stt_model,
                    llm_model=new_cfg.llm_model,
                    ollama_base_url=new_cfg.ollama_base_url,
                    stt_idle_unload_seconds=new_cfg.stt_idle_unload_seconds,
                    llm_keep_alive=new_cfg.llm_keep_alive,
                )

                def _swap() -> None:
                    with self._state_lock:
                        old_stt = self._stt
                        old_client = self._ollama_client
                        self._stt = WhisperService(whisper_cfg)
                        self._ollama_client = build_llm_client(new_cfg, ollama_cfg)
                        self._editor = AutoEditor(self._ollama_client)
                    old_stt.unload()
                    if self.profile_key == "zero_vram" or new_cfg.llm_provider == "openrouter":
                        old_client.unload_model()
                    old_client.close()
                    self._update_idle_status()

                threading.Thread(target=_swap, daemon=True, name="localflow-settings-swap").start()
            else:
                self._update_idle_status()

        def _on_audio_level(self, rms: float) -> None:
            self.bridge.audio_level.emit(rms)

        def _on_mouse_hold_start(self) -> None:
            # Always behaves as Press-to-Talk regardless of keyboard hotkey mode.
            self._on_hotkey_start()
            with self._state_lock:
                recording = self._recording
            if not recording:
                self.mic_dock.reset_hold()

        def _on_mouse_hold_stop(self) -> None:
            self._on_hotkey_stop()

        def set_floating_mic_enabled(self, enabled: bool) -> None:
            show = bool(enabled)
            self.app_config.show_floating_mic = show
            self.tray.sync_floating_mic(show)
            if show:
                self.mic_dock.show()
            else:
                self.mic_dock.hide()
            self._persist_config()
            logger.info("Floating Mic Button set to %s.", "ON" if show else "OFF")

        def _toggle_from_tray(self) -> None:
            with self._state_lock:
                is_rec = self._recording
            if is_rec:
                self._on_hotkey_stop()
            else:
                self._on_hotkey_start()

        def set_auto_edit_enabled(self, enabled: bool) -> None:
            with self._state_lock:
                self.auto_edit_enabled = bool(enabled)
                self.app_config.auto_edit_enabled = self.auto_edit_enabled
            self.hud.set_auto_edit_enabled(self.auto_edit_enabled)
            self.tray.sync_auto_edit(self.auto_edit_enabled)
            self._persist_config()
            self._update_idle_status()
            logger.info("Auto-Edit (AI Cleanup) set to %s.", "ON" if self.auto_edit_enabled else "OFF (RAW)")

        def set_language_mode(self, mode: str) -> None:
            self.language_mode = mode  # type: ignore[assignment]
            self.app_config.language_mode = mode
            self.hud.set_language_mode(mode)
            self.tray.sync_language(mode)
            self._persist_config()
            self._update_idle_status()

        def set_hotkey_mode(self, mode: str) -> None:
            self.hotkey_mode = mode  # type: ignore[assignment]
            self.app_config.hotkey_mode = mode
            self._hotkey_sm.set_mode(self.hotkey_mode)
            self.tray.sync_hotkey_mode(mode)
            self._persist_config()

        def set_profile(self, profile_key: str) -> None:
            key: ResourceProfileKey = profile_key  # type: ignore[assignment]
            if key not in RESOURCE_PROFILES:
                return
            self.profile_key = key
            self.app_config.profile = key
            self._persist_config()
            spec = RESOURCE_PROFILES[key]
            whisper_cfg, ollama_cfg = build_configs_for_profile(
                key,
                language_mode=self.language_mode,
                stt_model=self.app_config.stt_model,
                llm_model=self.app_config.llm_model,
                ollama_base_url=self.app_config.ollama_base_url,
            )
            self.hud.set_profile_label(spec.short_label)
            self.tray.sync_profile(key)

            def _swap_worker() -> None:
                with self._state_lock:
                    old_stt = self._stt
                    old_client = self._ollama_client
                    self._stt = WhisperService(whisper_cfg)
                    self._ollama_client = build_llm_client(self.app_config, ollama_cfg)
                    self._editor = AutoEditor(self._ollama_client)
                old_stt.unload()
                if key == "zero_vram":
                    old_client.unload_model()
                old_client.close()
                self._update_idle_status()

            threading.Thread(target=_swap_worker, daemon=True, name="localflow-profile-swap").start()

        def _on_hotkey_start(self) -> None:
            # Capture active foreground window at RECORDING START (not paste time).
            window_info = capture_active_window()
            tone_match = self._tone_repo.match_tone(window_info)
            with self._state_lock:
                if self._shutting_down or self._recording or self._busy or self._hotkey_detecting:
                    return
                if self._meeting_busy:
                    meeting_paused = True
                else:
                    meeting_paused = False
                    self._recording = True
                    self._cancel_start = False
                    self._captured_window = window_info
                    self._captured_tone = tone_match
            if meeting_paused:
                self._hotkey_sm.force_idle()
                self._notifier.notify_meeting_paused()
                return
            logger.info(
                "Context captured at start: exe=%s | title=%r | tone=%s (rule=%s, by=%s)",
                window_info.exe_name or "(none)",
                window_info.window_title,
                tone_match.tone,
                tone_match.rule_name,
                tone_match.matched_by,
            )
            # Pre-warm STT model while the user speaks so cold loads finish before release.
            self._warm_up_stt_async()

            def _start_mic() -> None:
                with self._mic_op_lock:
                    with self._state_lock:
                        cancelled = self._cancel_start or not self._recording or self._shutting_down
                    if cancelled:
                        return
                    try:
                        self._recorder.start()
                        with self._state_lock:
                            still_recording = self._recording and not self._cancel_start
                        if not still_recording:
                            self._recorder.stop()
                            return
                        self.bridge.hud_state.emit("recording", "Listening…")
                        self.bridge.tray_status.emit("recording", "Listening…")
                    except AudioDeviceError as exc:
                        with self._state_lock:
                            self._recording = False
                        self._hotkey_sm.force_idle()
                        logger.error("Mic start failed: %s", exc)
                        self._notifier.notify_mic_error(str(exc))
                        self._update_idle_status()

            threading.Thread(target=_start_mic, daemon=True, name="localflow-mic-start").start()

        def _warm_up_stt_async(self) -> None:
            with self._state_lock:
                if self._shutting_down or self._meeting_busy or self._warming_up:
                    return
                stt = self._stt
                if stt.is_loaded:
                    return
                self._warming_up = True

            def _worker() -> None:
                try:
                    load_s = stt.load()
                    logger.info("Pre-warmed STT model while speaking in %.2fs.", load_s)
                except Exception as exc:
                    logger.warning("STT pre-warm failed: %s", exc)
                finally:
                    with self._state_lock:
                        self._warming_up = False

            threading.Thread(target=_worker, daemon=True, name="localflow-stt-warmup").start()

        def _on_hotkey_cancel(self) -> None:
            with self._state_lock:
                if self._recording:
                    self._recording = False
                    self._cancel_start = True
                    self._pipeline_session_id += 1
                    was_recording = True
                elif self._busy:
                    self._pipeline_session_id += 1
                    was_recording = False
                else:
                    return

            if was_recording:
                def _discard() -> None:
                    with self._mic_op_lock:
                        try:
                            self._recorder.stop()
                        except Exception:
                            pass

                threading.Thread(target=_discard, daemon=True, name="localflow-mic-cancel").start()

            logger.info("Dictation cancelled by Escape.")
            self.bridge.hud_state.emit("skipped", "Cancelled")
            self._update_idle_status()

        def _on_hotkey_stop(self) -> None:
            with self._state_lock:
                if not self._recording:
                    return
                self._recording = False
                self._cancel_start = True
                self._busy = True
                self._pipeline_session_id += 1
                session_id = self._pipeline_session_id
                stt_loaded = self._stt.is_loaded
            # Switch HUD immediately so there is zero dead gap during mic drain/teardown.
            stage = "transcribing" if stt_loaded else "warming"
            label = "Transcribing…" if stt_loaded else "Loading model…"
            self.bridge.hud_state.emit(stage, label)
            self.bridge.tray_status.emit(stage, label)

            threading.Thread(
                target=self._process_pipeline,
                args=(session_id,),
                daemon=True,
                name="localflow-pipeline",
            ).start()

        def _process_pipeline(self, session_id: int) -> None:
            try:
                with self._mic_op_lock:
                    audio = self._recorder.stop()

                with self._state_lock:
                    if self._pipeline_session_id != session_id:
                        return
                    stt = self._stt
                    editor = self._editor
                    lang_mode = self.language_mode
                    use_llm = self.auto_edit_enabled
                    tone_match = self._captured_tone

                def _is_cancelled() -> bool:
                    with self._state_lock:
                        return self._pipeline_session_id != session_id or self._shutting_down

                def _emit_stage(stage: str, label: str) -> None:
                    if _is_cancelled():
                        return
                    self.bridge.hud_state.emit(stage, label)
                    tray_label = f"{label} ({tone_match.tone})" if stage == "editing" else label
                    self.bridge.tray_status.emit(stage, tray_label)

                outcome = run_dictation_pipeline(
                    audio,
                    stt=stt,
                    editor=editor,
                    injector=self._injector,
                    language_mode=lang_mode,
                    auto_edit_enabled=use_llm,
                    tone=tone_match.tone,
                    tone_rule=tone_match.rule_name,
                    vocabulary_repo=self._vocab_repo,
                    snippets_repo=self._snippets_repo,
                    on_stage=_emit_stage,
                    should_cancel=_is_cancelled,
                )
                if outcome.stt_warning:
                    self._notifier.notify_cuda_fallback(outcome.stt_warning)
                if outcome.cancelled:
                    return
                if outcome.skipped:
                    self.bridge.hud_state.emit("skipped", "No speech")
                    self._update_idle_status()
                    return

                # Record text-only history + lifetime stats (never writes dictation WAVs to disk).
                history_mode = (
                    "snippet"
                    if outcome.snippet_mode == "exact"
                    else ("ai" if outcome.auto_edit_used and not outcome.used_fallback else "raw")
                )
                model_label = outcome.edit_model or stt.config.model_name
                try:
                    self._history_repo.add(
                        outcome.injected_text,
                        duration_s=outcome.duration_s,
                        language=outcome.detected_language,
                        mode=history_mode,
                        tone=outcome.tone,
                        app_exe=tone_match.exe_name,
                        model=model_label,
                    )
                except Exception as exc:
                    logger.warning("Failed to record dictation history: %s", exc)

                if outcome.used_fallback:
                    reason = outcome.fallback_reason or "LLM unavailable"
                    if "openrouter" in reason.lower():
                        self._notifier.notify(
                            "openrouter_fallback",
                            "LocalFlow — OpenRouter Fallback",
                            f"Pasted raw text ({reason}).",
                            severity="warning",
                            hud_state="fallback",
                            hud_label="Pasted (raw)",
                        )
                    elif "ollama" in reason.lower() or "unreachable" in reason.lower() or "offline" in reason.lower():
                        self._notifier.notify_ollama_offline(reason)
                    else:
                        self._notifier.notify(
                            "fallback",
                            "LocalFlow — Fallback",
                            f"Pasted raw text ({reason}).",
                            severity="warning",
                            hud_state="fallback",
                            hud_label="Pasted (raw)",
                        )
                elif outcome.snippet_mode == "exact":
                    logger.info("Voice snippet pasted (exact): %s", ", ".join(outcome.snippet_triggers))
                    self.bridge.hud_state.emit("done", "Snippet pasted")
                else:
                    if outcome.auto_edit_used:
                        logger.info(
                            "Auto-edit completed in %.2fs via %s (%s)",
                            outcome.edit_latency_s,
                            self.app_config.llm_provider,
                            outcome.edit_model or "unknown",
                        )
                    self.bridge.hud_state.emit("done", "Pasted" if outcome.auto_edit_used else "Pasted (raw)")
                self._update_idle_status()
            except Exception as exc:
                logger.exception("Dictation pipeline failed: %s", exc)
                self._notifier.notify("pipeline_error", "LocalFlow Error", str(exc), severity="error", hud_state="error", hud_label="Error")
                self._update_idle_status()
            finally:
                with self._state_lock:
                    self._busy = False
                self._hotkey_sm.force_idle()

        def shutdown(self) -> None:
            with self._state_lock:
                if self._shutting_down:
                    return
                self._shutting_down = True
                stt = self._stt
                client = self._ollama_client

            self._telemetry_timer.stop()
            self._listener.stop()
            if self._settings_win is not None:
                try:
                    self._settings_win.close()
                except Exception:
                    pass
            if self._notetaker is not None:
                try:
                    self._notetaker.force_stop_for_shutdown()
                    self._notetaker.hide()
                except Exception:
                    pass
            if self._recorder.is_recording:
                try:
                    self._recorder.stop()
                except Exception:
                    pass
            try:
                stt.unload()
            except Exception:
                pass
            try:
                client.unload_model()
                client.close()
            except Exception:
                pass
            try:
                self._db.close()
            except Exception:
                pass
            self.mic_dock.hide()
            self.hud.hide()
            self.tray.hide()
            self.qt_app.quit()

    app = QApplication(sys.argv)
    app.setQuitOnLastWindowClosed(False)
    app.setApplicationName("LocalFlow")

    controller = _LocalFlowController(app)
    controller.start()

    # Allow clean Ctrl+C termination from terminal.
    sig_timer = QTimer()
    sig_timer.setInterval(250)
    sig_timer.timeout.connect(lambda: None)
    sig_timer.start()
    signal.signal(signal.SIGINT, lambda *_: controller.shutdown())

    return int(app.exec())


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="LocalFlow system-wide dictation app")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG_PATH, help="JSON config path")
    parser.add_argument("--db", type=Path, default=DEFAULT_DB_PATH, help="SQLite DB path")
    parser.add_argument("--hotkey", type=str, default=None, help="Override global hotkey (default: right_ctrl)")
    parser.add_argument(
        "--hotkey-mode",
        choices=("push_to_talk", "toggle"),
        default=None,
        help="Override Push-to-Talk or Toggle mode",
    )
    parser.add_argument(
        "--profile",
        choices=("eco", "fast_gpu", "zero_vram"),
        default=None,
        help="Override resource profile (default: eco ~1.0 GB peak VRAM)",
    )
    parser.add_argument(
        "--language",
        choices=("auto_en_fa", "en", "fa"),
        default=None,
        help="Override language mode restricted to EN/FA",
    )
    parser.add_argument("--stt-model", type=str, default=None)
    parser.add_argument("--llm-model", type=str, default=None)
    parser.add_argument("--ollama-url", type=str, default=None)
    parser.add_argument("--mic-name", type=str, default=None, help="Preferred mic name")
    parser.add_argument("--mic-hostapi", type=str, default=None, help="Preferred mic host API")
    parser.add_argument(
        "--restore-delay-ms",
        type=int,
        default=None,
        help="Override clipboard restore delay (default: 200ms for Electron apps)",
    )
    parser.add_argument(
        "--no-auto-edit",
        action="store_true",
        help="Start with Auto-Edit (LLM cleanup) disabled (fast raw dictation mode)",
    )
    parser.add_argument("--no-llm", action="store_true", help="Alias for --no-auto-edit")
    return parser


def main(argv: list[str] | None = None) -> int:
    # Ensure HKCU Startup launches (which start in System32) resolve repo data/ cleanly.
    if sys.platform == "win32" and Path.cwd().name.lower() == "system32":
        repo_root = Path(__file__).resolve().parents[2]
        if repo_root.is_dir():
            os.chdir(repo_root)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
    args = build_parser().parse_args(argv)
    return run_app(args)


if __name__ == "__main__":
    raise SystemExit(main())
