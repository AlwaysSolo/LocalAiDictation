"""LocalFlow Phase 3 desktop runner wiring tray, HUD, hotkeys, STT, LLM, and SendInput.

Example:
    .\\.venv\\Scripts\\python.exe -m src.ui.app
    .\\.venv\\Scripts\\python.exe -m src.ui.app --hotkey ctrl+alt+space --hotkey-mode toggle --profile eco
"""

from __future__ import annotations

import argparse
import logging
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
from src.llm.snippet_matcher import match_snippets, restore_placeholders
from src.storage.config import (
    DEFAULT_CONFIG_PATH,
    DEFAULT_DB_PATH,
    AppConfig,
    load_config,
    save_config,
)
from src.storage.database import Database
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
        stt_compute_type="int8",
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
        stt_compute_type="int8",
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
) -> tuple[WhisperConfig, OllamaConfig]:
    """Construct synchronized Whisper and Ollama configs for the given profile."""
    spec = RESOURCE_PROFILES[profile_key]
    whisper_cfg = WhisperConfig(
        model_name=stt_model,
        device=spec.stt_device,
        compute_type=spec.stt_compute_type,
        cpu_threads=spec.stt_cpu_threads,
        language_mode=language_mode,
        idle_unload_seconds=spec.stt_idle_unload_s,
    )
    ollama_cfg = OllamaConfig(
        base_url=ollama_base_url,
        model=llm_model,
        keep_alive=spec.llm_keep_alive,
        num_ctx=2048,
        num_gpu=spec.llm_num_gpu,
        timeout_s=spec.llm_timeout_s,
    )
    return whisper_cfg, ollama_cfg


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
) -> DictationOutcome:
    """Execute Transcribe (vocab) -> Snippet Match -> optional Auto-Edit -> Inject.

    Both custom vocabulary ``initial_prompt`` AND Voice Snippets run OUTSIDE
    ``auto_edit_enabled`` so they work identically in fast RAW mode and AI mode.
    Full-utterance (``exact``) snippets bypass ``AutoEditor`` completely; ``inline``
    snippets protect verbatim URLs/templates using ``__SNIPPET_N__`` placeholders.
    """
    if on_stage is not None:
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

    if stt_res.skipped or not stt_res.text:
        return DictationOutcome(
            skipped=True,
            injected_text="",
            tone=tone,
            tone_rule=tone_rule,
            whisper_prompt=whisper_prompt,
        )

    enabled_snippets = (
        snippets_repo.list_entries(enabled_only=True)
        if snippets_repo is not None
        else ()
    )
    snip_match = match_snippets(stt_res.text, enabled_snippets)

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
        )

    final_text = stt_res.text
    used_fallback = False
    fallback_reason: str | None = None
    auto_edit_used = False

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
        edit_res = editor.edit(stt_res.text, **edit_kwargs)
        final_text = edit_res.text
        used_fallback = edit_res.used_fallback
        fallback_reason = edit_res.fallback_reason
        auto_edit_used = True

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
    )


def _pretty_hotkey(spec: str) -> str:
    return " + ".join(part.replace("_", " ").title() for part in spec.split("+"))


def run_app(args: argparse.Namespace) -> int:
    """Launch the PySide6 tray app, floating HUD, and global dictation pipeline."""
    from PySide6.QtCore import QObject, QTimer, Signal
    from PySide6.QtWidgets import QApplication, QSystemTrayIcon

    from src.ui.hud import FloatingHUD
    from src.ui.tray import LocalFlowTray

    class _AppBridge(QObject):
        hud_state = Signal(str, str)
        audio_level = Signal(float)
        tray_status = Signal(str, str)
        toast = Signal(str, str)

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
            self._busy = False
            self._recording = False
            self._shutting_down = False

            self._config_path = args.config
            self.app_config = _resolve_initial_config(args)
            self._db = Database(args.db)
            self._vocab_repo = VocabularyRepository(self._db)
            self._tone_repo = ToneRulesRepository(self._db)
            self._snippets_repo = SnippetRepository(self._db)
            self._meetings_repo = MeetingRepository(self._db)
            self._notetaker: Any | None = None
            self._meeting_busy = False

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
            )
            self._stt = WhisperService(whisper_cfg)
            self._ollama_client = OllamaClient(ollama_cfg)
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
                )
            )

            self.hud = FloatingHUD()
            self.hud.set_language_mode(self.language_mode)
            self.hud.set_profile_label(RESOURCE_PROFILES[self.profile_key].short_label)
            self.hud.set_auto_edit_enabled(self.auto_edit_enabled)

            self.tray = LocalFlowTray(
                auto_edit_enabled=self.auto_edit_enabled,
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
            )
            self._listener = GlobalHotkeyListener(self._hotkey_sm)

            self._wire_signals()

        def _wire_signals(self) -> None:
            self.bridge.hud_state.connect(self.hud.set_state)
            self.bridge.audio_level.connect(self.hud.set_audio_level)
            self.bridge.tray_status.connect(self.tray.update_status)
            self.bridge.toast.connect(
                lambda title, body: self.tray.showMessage(
                    title, body, QSystemTrayIcon.MessageIcon.Warning, 3000
                )
            )

            self.tray.toggle_recording_requested.connect(self._toggle_from_tray)
            self.tray.open_notetaker_requested.connect(self.open_notetaker)
            self.tray.auto_edit_toggled.connect(self.set_auto_edit_enabled)
            self.tray.language_selected.connect(self.set_language_mode)
            self.tray.hotkey_mode_selected.connect(self.set_hotkey_mode)
            self.tray.profile_selected.connect(self.set_profile)
            self.tray.quit_requested.connect(self.shutdown)

        def start(self) -> None:
            self.tray.show()
            self._update_idle_status()
            self._listener.start()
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

        def _update_idle_status(self) -> None:
            prof = RESOURCE_PROFILES[self.profile_key].short_label
            mode_badge = "AI" if self.auto_edit_enabled else "RAW"
            if self._meeting_busy:
                self.bridge.tray_status.emit("recording", f"Meeting active • {prof}")
            else:
                self.bridge.tray_status.emit("idle", f"Ready • {prof} • {self.language_mode} • {mode_badge}")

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
                )
                self._notetaker.busy_changed.connect(self._on_meeting_busy_changed)
                self._notetaker.notify_requested.connect(
                    lambda title, body: self.bridge.toast.emit(title, body)
                )
            else:
                self._notetaker.refresh_meetings()
            self._notetaker.show()
            self._notetaker.raise_()
            self._notetaker.activateWindow()

        def _on_audio_level(self, rms: float) -> None:
            self.bridge.audio_level.emit(rms)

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
                    self._ollama_client = OllamaClient(ollama_cfg)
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
                if self._shutting_down or self._recording or self._busy:
                    return
                if self._meeting_busy:
                    meeting_paused = True
                else:
                    meeting_paused = False
                    self._recording = True
                    self._captured_window = window_info
                    self._captured_tone = tone_match
            if meeting_paused:
                self._hotkey_sm.force_idle()
                self.bridge.hud_state.emit("skipped", "Paused (meeting)")
                self.bridge.toast.emit(
                    "LocalFlow — Dictation Paused",
                    "Global dictation is paused while Meeting Notetaker is recording or processing.",
                )
                return
            logger.info(
                "Context captured at start: exe=%s | title=%r | tone=%s (rule=%s, by=%s)",
                window_info.exe_name or "(none)",
                window_info.window_title,
                tone_match.tone,
                tone_match.rule_name,
                tone_match.matched_by,
            )

            def _start_mic() -> None:
                try:
                    self._recorder.start()
                    self.bridge.hud_state.emit("recording", "Listening…")
                    self.bridge.tray_status.emit("recording", "Listening…")
                except AudioDeviceError as exc:
                    with self._state_lock:
                        self._recording = False
                    self._hotkey_sm.force_idle()
                    logger.error("Mic start failed: %s", exc)
                    self.bridge.hud_state.emit("error", "Mic error")
                    self.bridge.toast.emit("LocalFlow Mic Error", str(exc))
                    self._update_idle_status()

            threading.Thread(target=_start_mic, daemon=True, name="localflow-mic-start").start()

        def _on_hotkey_stop(self) -> None:
            with self._state_lock:
                if not self._recording:
                    return
                self._recording = False
                self._busy = True

            threading.Thread(target=self._process_pipeline, daemon=True, name="localflow-pipeline").start()

        def _process_pipeline(self) -> None:
            try:
                audio = self._recorder.stop()

                with self._state_lock:
                    stt = self._stt
                    editor = self._editor
                    lang_mode = self.language_mode
                    use_llm = self.auto_edit_enabled
                    tone_match = self._captured_tone

                def _emit_stage(stage: str, label: str) -> None:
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
                )
                if outcome.skipped:
                    self.bridge.hud_state.emit("skipped", "No speech")
                    self._update_idle_status()
                    return

                if outcome.used_fallback:
                    self.bridge.hud_state.emit("fallback", "Pasted (raw)")
                    self.bridge.toast.emit(
                        "LocalFlow — Fallback",
                        f"Pasted raw text ({outcome.fallback_reason or 'LLM unavailable'}).",
                    )
                elif outcome.snippet_mode == "exact":
                    logger.info("Voice snippet pasted (exact): %s", ", ".join(outcome.snippet_triggers))
                    self.bridge.hud_state.emit("done", "Snippet pasted")
                else:
                    self.bridge.hud_state.emit("done", "Pasted" if outcome.auto_edit_used else "Pasted (raw)")
                self._update_idle_status()
            except Exception as exc:
                logger.exception("Dictation pipeline failed: %s", exc)
                self.bridge.hud_state.emit("error", "Error")
                self.bridge.toast.emit("LocalFlow Error", str(exc))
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

            self._listener.stop()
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
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
    args = build_parser().parse_args(argv)
    return run_app(args)


if __name__ == "__main__":
    raise SystemExit(main())
