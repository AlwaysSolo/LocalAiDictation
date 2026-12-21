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
from typing import Any, Literal

from src.audio.devices import AudioDeviceError
from src.audio.recorder import MicRecorder, MicRecorderConfig
from src.llm.editor import AutoEditor
from src.llm.ollama_client import OllamaClient, OllamaConfig
from src.stt.language import LanguageMode
from src.stt.whisper_service import DEFAULT_MODEL_NAME, ComputeDevice, WhisperConfig, WhisperService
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


def run_dictation_pipeline(
    audio: Any,
    *,
    stt: Any,
    editor: Any,
    injector: Any,
    language_mode: LanguageMode,
    auto_edit_enabled: bool = True,
    on_stage: Callable[[str, str], None] | None = None,
) -> DictationOutcome:
    """Execute Transcribe -> optional Auto-Edit -> Inject without needing Qt.

    Note for Phases 4–5: custom vocabulary ``initial_prompt`` (Whisper) and exact
    Voice Snippets run outside the ``auto_edit_enabled`` guard so both still work
    in fast RAW mode.
    """
    if on_stage is not None:
        on_stage("transcribing", "Transcribing…")

    stt_res = stt.transcribe(audio, language_mode=language_mode)
    if stt_res.skipped or not stt_res.text:
        return DictationOutcome(skipped=True, injected_text="")

    final_text = stt_res.text
    used_fallback = False
    fallback_reason: str | None = None

    if auto_edit_enabled:
        if on_stage is not None:
            on_stage("editing", "Editing…")
        edit_res = editor.edit(stt_res.text, language=stt_res.language)
        final_text = edit_res.text
        used_fallback = edit_res.used_fallback
        fallback_reason = edit_res.fallback_reason

    injector.inject_text(final_text)
    return DictationOutcome(
        skipped=False,
        injected_text=final_text,
        auto_edit_used=auto_edit_enabled,
        used_fallback=used_fallback,
        fallback_reason=fallback_reason,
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

    class _LocalFlowController:
        def __init__(self, qt_app: QApplication) -> None:
            self.qt_app = qt_app
            self.bridge = _AppBridge()
            self._state_lock = threading.Lock()
            self._busy = False
            self._recording = False
            self._shutting_down = False

            self.language_mode: LanguageMode = args.language
            self.hotkey_mode: HotkeyMode = args.hotkey_mode
            self.profile_key: ResourceProfileKey = args.profile
            self.auto_edit_enabled: bool = not (args.no_llm or args.no_auto_edit)
            self.hotkey_spec: str = args.hotkey

            whisper_cfg, ollama_cfg = build_configs_for_profile(
                self.profile_key,
                language_mode=self.language_mode,
                stt_model=args.stt_model,
                llm_model=args.llm_model,
                ollama_base_url=args.ollama_url,
            )
            self._stt = WhisperService(whisper_cfg)
            self._ollama_client = OllamaClient(ollama_cfg)
            self._editor = AutoEditor(self._ollama_client)
            self._recorder = MicRecorder(
                MicRecorderConfig(
                    sample_rate=16000,
                    device_name=args.mic_name,
                    device_hostapi=args.mic_hostapi,
                ),
                on_level=self._on_audio_level,
            )
            self._injector = TextInjector(
                InjectorConfig(
                    clipboard_restore_delay_ms=args.restore_delay_ms,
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
                "LocalFlow ready | hotkey=%s (%s) | profile=%s | lang=%s | restore_delay=%dms",
                self.hotkey_spec,
                self.hotkey_mode,
                self.profile_key,
                self.language_mode,
                args.restore_delay_ms,
            )

        def _update_idle_status(self) -> None:
            prof = RESOURCE_PROFILES[self.profile_key].short_label
            mode_badge = "AI" if self.auto_edit_enabled else "RAW"
            self.bridge.tray_status.emit("idle", f"Ready • {prof} • {self.language_mode} • {mode_badge}")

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
            self.hud.set_auto_edit_enabled(self.auto_edit_enabled)
            self.tray.sync_auto_edit(self.auto_edit_enabled)
            self._update_idle_status()
            logger.info("Auto-Edit (AI Cleanup) set to %s.", "ON" if self.auto_edit_enabled else "OFF (RAW)")

        def set_language_mode(self, mode: str) -> None:
            self.language_mode = mode  # type: ignore[assignment]
            self.hud.set_language_mode(mode)
            self.tray.sync_language(mode)
            self._update_idle_status()

        def set_hotkey_mode(self, mode: str) -> None:
            self.hotkey_mode = mode  # type: ignore[assignment]
            self._hotkey_sm.set_mode(self.hotkey_mode)
            self.tray.sync_hotkey_mode(mode)

        def set_profile(self, profile_key: str) -> None:
            key: ResourceProfileKey = profile_key  # type: ignore[assignment]
            if key not in RESOURCE_PROFILES:
                return
            self.profile_key = key
            spec = RESOURCE_PROFILES[key]
            whisper_cfg, ollama_cfg = build_configs_for_profile(
                key,
                language_mode=self.language_mode,
                stt_model=args.stt_model,
                llm_model=args.llm_model,
                ollama_base_url=args.ollama_url,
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
            with self._state_lock:
                if self._shutting_down or self._recording or self._busy:
                    return
                self._recording = True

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

                def _emit_stage(stage: str, label: str) -> None:
                    self.bridge.hud_state.emit(stage, label)
                    self.bridge.tray_status.emit(stage, label)

                outcome = run_dictation_pipeline(
                    audio,
                    stt=stt,
                    editor=editor,
                    injector=self._injector,
                    language_mode=lang_mode,
                    auto_edit_enabled=use_llm,
                    on_stage=_emit_stage,
                )
                if outcome.skipped:
                    self.bridge.hud_state.emit("skipped", "No speech")
                    self._update_idle_status()
                    return

                if outcome.used_fallback:
                    self.bridge.hud_state.emit("fallback", "Pasted (raw)")
                    self.bridge.toast.emit(
                        "LocalFlow — Ollama Offline",
                        f"Pasted raw STT text ({outcome.fallback_reason or 'LLM unavailable'}).",
                    )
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
    parser = argparse.ArgumentParser(description="LocalFlow Phase 3 system-wide dictation app")
    parser.add_argument("--hotkey", type=str, default=DEFAULT_HOTKEY, help="Global hotkey (default: right_ctrl)")
    parser.add_argument(
        "--hotkey-mode",
        choices=("push_to_talk", "toggle"),
        default="push_to_talk",
        help="Push-to-Talk or Toggle mode",
    )
    parser.add_argument(
        "--profile",
        choices=("eco", "fast_gpu", "zero_vram"),
        default="eco",
        help="Resource profile (default: eco ~1.0 GB peak VRAM)",
    )
    parser.add_argument(
        "--language",
        choices=("auto_en_fa", "en", "fa"),
        default="auto_en_fa",
        help="Language mode restricted to EN/FA",
    )
    parser.add_argument("--stt-model", type=str, default=DEFAULT_MODEL_NAME)
    parser.add_argument("--llm-model", type=str, default="qwen3:1.7b")
    parser.add_argument("--ollama-url", type=str, default="http://localhost:11434")
    parser.add_argument("--mic-name", type=str, default=None, help="Preferred mic name")
    parser.add_argument("--mic-hostapi", type=str, default=None, help="Preferred mic host API")
    parser.add_argument(
        "--restore-delay-ms",
        type=int,
        default=200,
        help="Delay before restoring clipboard (default: 200ms for Electron apps)",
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
