"""Tabbed PySide6 Settings dashboard with live apply (no app restart required)."""

from __future__ import annotations

import logging
import threading
from collections.abc import Callable
from dataclasses import replace
from typing import Any

from PySide6.QtCore import QEvent, QObject, Qt, QTimer, Signal
from PySide6.QtGui import QCloseEvent, QKeyEvent
from PySide6.QtWidgets import (
    QAbstractItemView,
    QCheckBox,
    QComboBox,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPlainTextEdit,
    QProgressBar,
    QPushButton,
    QScrollArea,
    QSpinBox,
    QTableWidget,
    QTableWidgetItem,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from src.audio.devices import AudioDeviceInfo, list_input_devices
from src.audio.loopback import LoopbackDeviceInfo, list_loopback_devices
from src.audio.recorder import MicRecorder, MicRecorderConfig
from src.llm.ollama_client import OllamaClient, OllamaConfig, OllamaError
from src.llm.openrouter_client import (
    DEFAULT_OPENROUTER_BASE_URL,
    DEFAULT_OPENROUTER_MODEL,
    RECOMMENDED_FREE_MODELS,
    OpenRouterClient,
    OpenRouterConfig,
)
from src.storage.config import AppConfig
from src.storage.history import HistoryRepository
from src.storage.snippets import SnippetRepository
from src.storage.tone_rules import ToneRulesRepository
from src.storage.vocabulary import VocabularyRepository
from src.win32.hotkeys import parse_hotkey
from src.win32.startup import is_startup_enabled, set_startup_enabled

logger = logging.getLogger(__name__)

_HOTKEY_PRESETS = ("right_ctrl", "ctrl+alt+space", "right_alt", "f8", "f9")
_STT_MODEL_PRESETS = (
    "deepdml/whisper-large-v3-turbo-ct2",
    "Systran/faster-whisper-large-v3",
    "Systran/faster-whisper-medium",
    "Systran/faster-whisper-small",
)
_LLM_MODEL_PRESETS = ("qwen3:1.7b", "qwen3.5:2b")
_KEEP_ALIVE_PRESETS = ("30s", "2m", "5m", "10m", "0")

_WIN_VK_MAP: dict[int, str] = {
    0xA2: "left_ctrl",
    0xA3: "right_ctrl",
    0xA4: "left_alt",
    0xA5: "right_alt",
    0xA0: "left_shift",
    0xA1: "right_shift",
    0x5B: "left_cmd",
    0x5C: "right_cmd",
    0x20: "space",
    0x0D: "enter",
    0x09: "tab",
    0x08: "backspace",
    0x1B: "escape",
    0x14: "caps_lock",
    0x13: "pause",
    0x2C: "print_screen",
    0x2D: "insert",
    0x2E: "delete",
    0x24: "home",
    0x23: "end",
    0x21: "page_up",
    0x22: "page_down",
    0x25: "left",
    0x26: "up",
    0x27: "right",
    0x28: "down",
    0x90: "num_lock",
    0x91: "scroll_lock",
}

_MODIFIER_ORDER: dict[str, int] = {
    "left_ctrl": 0,
    "right_ctrl": 1,
    "ctrl": 2,
    "left_alt": 3,
    "right_alt": 4,
    "alt": 5,
    "left_shift": 6,
    "right_shift": 7,
    "shift": 8,
    "left_cmd": 9,
    "right_cmd": 10,
    "cmd": 11,
}

_QT_KEY_MAP: dict[int, str] = {
    int(Qt.Key.Key_Control): "ctrl",
    int(Qt.Key.Key_Alt): "alt",
    int(Qt.Key.Key_AltGr): "right_alt",
    int(Qt.Key.Key_Shift): "shift",
    int(Qt.Key.Key_Meta): "cmd",
    int(Qt.Key.Key_Space): "space",
    int(Qt.Key.Key_Return): "enter",
    int(Qt.Key.Key_Enter): "enter",
    int(Qt.Key.Key_Tab): "tab",
    int(Qt.Key.Key_Backspace): "backspace",
    int(Qt.Key.Key_Escape): "escape",
    int(Qt.Key.Key_CapsLock): "caps_lock",
    int(Qt.Key.Key_Pause): "pause",
    int(Qt.Key.Key_Print): "print_screen",
    int(Qt.Key.Key_Insert): "insert",
    int(Qt.Key.Key_Delete): "delete",
    int(Qt.Key.Key_Home): "home",
    int(Qt.Key.Key_End): "end",
    int(Qt.Key.Key_PageUp): "page_up",
    int(Qt.Key.Key_PageDown): "page_down",
    int(Qt.Key.Key_Left): "left",
    int(Qt.Key.Key_Up): "up",
    int(Qt.Key.Key_Right): "right",
    int(Qt.Key.Key_Down): "down",
    int(Qt.Key.Key_NumLock): "num_lock",
    int(Qt.Key.Key_ScrollLock): "scroll_lock",
}


def key_event_to_canonical_name(qt_key: int, native_vk: int = 0) -> str | None:
    """Map Qt key + Win32 native virtual key into a canonical LocalFlow hotkey token."""
    if native_vk in _WIN_VK_MAP:
        return _WIN_VK_MAP[native_vk]
    if 0x41 <= native_vk <= 0x5A:
        return chr(native_vk).lower()
    if 0x30 <= native_vk <= 0x39:
        return chr(native_vk)
    if 0x70 <= native_vk <= 0x87:
        return f"f{native_vk - 0x6F}"

    if qt_key in _QT_KEY_MAP:
        return _QT_KEY_MAP[qt_key]
    if int(Qt.Key.Key_F1) <= qt_key <= int(Qt.Key.Key_F24):
        return f"f{qt_key - int(Qt.Key.Key_F1) + 1}"
    if int(Qt.Key.Key_A) <= qt_key <= int(Qt.Key.Key_Z):
        return chr(ord("a") + (qt_key - int(Qt.Key.Key_A)))
    if int(Qt.Key.Key_0) <= qt_key <= int(Qt.Key.Key_9):
        return chr(ord("0") + (qt_key - int(Qt.Key.Key_0)))
    return None


def format_hotkey_combo(keys: set[str] | list[str]) -> str:
    """Sort modifiers before regular keys and join with ``+``."""
    unique = list(dict.fromkeys(k for k in keys if k))
    unique.sort(key=lambda k: (_MODIFIER_ORDER.get(k, 50), k))
    return "+".join(unique)


class HotkeyCaptureSession:
    """Tracks pressed keys until full release to record single keys or multi-key combos."""

    def __init__(self) -> None:
        self.active = False
        self._pressed: set[str] = set()
        self._captured: list[str] = []

    def start(self) -> None:
        self.active = True
        self._pressed.clear()
        self._captured.clear()

    def cancel(self) -> None:
        self.active = False
        self._pressed.clear()
        self._captured.clear()

    def preview(self) -> str:
        return format_hotkey_combo(self._captured)

    def on_key_press(self, key_name: str, *, is_repeat: bool = False) -> tuple[str, str | None]:
        """Return ``(status, value)`` where status is ``'ignore'``, ``'cancel'``, or ``'preview'``."""
        if not self.active or is_repeat or not key_name:
            return "ignore", None
        if key_name == "escape" and not self._captured:
            self.cancel()
            return "cancel", None
        self._pressed.add(key_name)
        if key_name not in self._captured:
            self._captured.append(key_name)
        return "preview", self.preview()

    def on_key_release(self, key_name: str) -> tuple[str, str | None]:
        """Finalize the captured combo once all held keys have been released."""
        if not self.active:
            return "ignore", None
        self._pressed.discard(key_name)
        if self._captured and not self._pressed:
            combo = self.preview()
            self.cancel()
            return "complete", combo
        return "preview", (self.preview() if self._captured else None)


class _SettingsBridge(QObject):
    ollama_checked = Signal(bool, str, list)
    openrouter_checked = Signal(bool, str, list)
    mic_test_level = Signal(float)
    mic_test_error = Signal(str)
    detected_key_event = Signal(str, bool)


class SettingsWindow(QWidget):
    """Unified tabbed configuration dashboard for LocalFlow."""

    config_applied = Signal(object)

    def __init__(
        self,
        *,
        config: AppConfig,
        tone_repo: ToneRulesRepository,
        vocab_repo: VocabularyRepository,
        snippets_repo: SnippetRepository,
        history_repo: HistoryRepository | None = None,
        get_telemetry: Callable[[], str] | None = None,
        mic_lister: Callable[[], list[AudioDeviceInfo]] = list_input_devices,
        loopback_lister: Callable[[], list[LoopbackDeviceInfo]] = list_loopback_devices,
        ollama_probe: Callable[[str], list[str]] | None = None,
        openrouter_probe: Callable[[str, str], list[str]] | None = None,
        startup_getter: Callable[[], bool] = is_startup_enabled,
        startup_setter: Callable[[bool], bool] = set_startup_enabled,
        on_detect_mode_changed: Callable[[bool], None] | None = None,
        use_global_hook_for_detect: bool = False,
    ) -> None:
        super().__init__(None)
        self._config = replace(config)
        self._tone_repo = tone_repo
        self._vocab_repo = vocab_repo
        self._snippets_repo = snippets_repo
        self._history_repo = history_repo
        self._get_telemetry = get_telemetry
        self._mic_lister = mic_lister
        self._loopback_lister = loopback_lister
        self._ollama_probe = ollama_probe or self._default_ollama_probe
        self._openrouter_probe = openrouter_probe or self._default_openrouter_probe
        self._startup_getter = startup_getter
        self._startup_setter = startup_setter
        self._on_detect_mode_changed = on_detect_mode_changed
        self._use_global_hook_for_detect = use_global_hook_for_detect
        self._hotkey_capture = HotkeyCaptureSession()

        self._bridge = _SettingsBridge()
        self._editing_rule_id: int | None = None
        self._editing_snippet_id: int | None = None
        self._mic_tester: MicRecorder | None = None
        self._mic_level_target = 0.0

        self.setWindowTitle("LocalFlow — Settings")
        self.resize(940, 680)
        self.setMinimumSize(760, 520)

        self._apply_style()
        self._build_ui()
        self._wire_signals()

        self._mic_timer = QTimer(self)
        self._mic_timer.setInterval(80)
        self._mic_timer.timeout.connect(self._tick_mic_bar)

        self._telemetry_timer = QTimer(self)
        self._telemetry_timer.setInterval(1500)
        self._telemetry_timer.timeout.connect(self.refresh_telemetry)

        self.load_from_config(self._config)
        self.refresh_audio_devices()
        self.refresh_tone_rules()
        self.refresh_vocabulary()
        self.refresh_snippets()
        self.refresh_history()
        self.refresh_telemetry()

    @staticmethod
    def _default_ollama_probe(base_url: str) -> list[str]:
        with OllamaClient(OllamaConfig(base_url=base_url, timeout_s=4.0)) as client:
            return client.list_models()

    @staticmethod
    def _default_openrouter_probe(base_url: str, api_key: str) -> list[str]:
        with OpenRouterClient(
            OpenRouterConfig(base_url=base_url, api_key=api_key, timeout_s=8.0)
        ) as client:
            return client.list_models(free_only=True)

    def _apply_style(self) -> None:
        self.setStyleSheet(
            """
            QWidget {
                background-color: #11131a;
                color: #e5e7eb;
                font-family: 'Segoe UI';
                font-size: 12px;
            }
            QGroupBox {
                border: 1px solid #2b3042;
                border-radius: 6px;
                margin-top: 10px;
                padding: 12px 10px 10px 10px;
                font-weight: 600;
            }
            QGroupBox::title {
                subcontrol-origin: margin;
                left: 10px;
                padding: 0 5px;
                color: #cbd5e1;
            }
            QLineEdit, QComboBox, QSpinBox, QPlainTextEdit, QTableWidget {
                background-color: #191c26;
                border: 1px solid #2b3042;
                border-radius: 5px;
                padding: 4px 7px;
                color: #f3f4f6;
            }
            QHeaderView::section {
                background-color: #1e2330;
                color: #cbd5e1;
                padding: 5px;
                border: 1px solid #2b3042;
                font-weight: 600;
            }
            QPushButton {
                background-color: #252a3b;
                border: 1px solid #343b52;
                border-radius: 6px;
                padding: 6px 12px;
                color: #f3f4f6;
                font-weight: 600;
            }
            QPushButton:hover { background-color: #2f354a; }
            QPushButton#primaryBtn {
                background-color: #4f46e5;
                border-color: #6366f1;
                color: #ffffff;
            }
            QPushButton#primaryBtn:hover { background-color: #5b54f0; }
            QPushButton#dangerBtn {
                background-color: #3f1d24;
                border-color: #7f1d1d;
                color: #fecaca;
            }
            QTabWidget::pane {
                border: 1px solid #2b3042;
                border-radius: 6px;
                background-color: #141720;
            }
            QTabBar::tab {
                background-color: #171a24;
                border: 1px solid #2b3042;
                padding: 7px 14px;
                margin-right: 3px;
                border-top-left-radius: 6px;
                border-top-right-radius: 6px;
            }
            QTabBar::tab:selected {
                background-color: #252a3b;
                color: #ffffff;
            }
            QProgressBar {
                background-color: #1f2433;
                border: 1px solid #2d3347;
                border-radius: 4px;
                height: 12px;
            }
            QProgressBar::chunk {
                background-color: #22c55e;
                border-radius: 3px;
            }
            QCheckBox {
                spacing: 8px;
            }
            QCheckBox::indicator {
                width: 15px;
                height: 15px;
                border-radius: 3px;
                border: 1px solid #4b5563;
                background-color: #191c26;
            }
            QCheckBox::indicator:hover {
                border-color: #818cf8;
            }
            QCheckBox::indicator:checked {
                border-color: #6366f1;
                background-color: #4f46e5;
            }
            """
        )

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(14, 14, 14, 14)
        root.setSpacing(10)

        self.tabs = QTabWidget()
        self.tabs.addTab(self._build_general_tab(), "General")
        self.tabs.addTab(self._build_models_tab(), "Models && Performance")
        self.tabs.addTab(self._build_audio_tab(), "Audio")
        self.tabs.addTab(self._build_tones_tab(), "Tone Rules")
        self.tabs.addTab(self._build_vocab_tab(), "Custom Dictionary")
        self.tabs.addTab(self._build_snippets_tab(), "Voice Snippets")
        self.tabs.addTab(self._build_history_tab(), "History")
        root.addWidget(self.tabs, stretch=1)

        footer = QHBoxLayout()
        self.footer_status = QLabel("Ready")
        self.footer_status.setStyleSheet("color: #94a3b8;")
        footer.addWidget(self.footer_status, stretch=1)

        self.apply_btn = QPushButton("Apply && Save")
        self.apply_btn.setObjectName("primaryBtn")
        footer.addWidget(self.apply_btn)

        self.close_btn = QPushButton("Close")
        footer.addWidget(self.close_btn)
        root.addLayout(footer)

    def _build_general_tab(self) -> QWidget:
        tab = QWidget()
        layout = QVBoxLayout(tab)
        layout.setContentsMargins(14, 14, 14, 14)

        grp = QGroupBox("Dictation && Windows Integration")
        form = QFormLayout(grp)
        form.setSpacing(10)

        hk_row = QHBoxLayout()
        self.hotkey_combo = QComboBox()
        self.hotkey_combo.setEditable(True)
        for preset in _HOTKEY_PRESETS:
            self.hotkey_combo.addItem(preset)
        hk_row.addWidget(self.hotkey_combo, stretch=1)
        self.detect_hotkey_btn = QPushButton("Detect Hotkey")
        self.detect_hotkey_btn.setCheckable(True)
        self.detect_hotkey_btn.setToolTip("Enable detection mode, press any key or combo, then release to save.")
        hk_row.addWidget(self.detect_hotkey_btn)
        form.addRow("Global Hotkey:", hk_row)

        self.detect_hotkey_hint = QLabel(
            "Tip: Click 'Detect Hotkey', press any key or combination (e.g. Right Ctrl or Ctrl+Alt+Space), "
            "and release to save automatically. Press Esc alone to cancel."
        )
        self.detect_hotkey_hint.setWordWrap(True)
        self.detect_hotkey_hint.setStyleSheet("color: #94a3b8; font-size: 11px;")
        form.addRow("", self.detect_hotkey_hint)

        self.hotkey_mode_combo = QComboBox()
        self.hotkey_mode_combo.addItem("Push-to-Talk (hold to record)", "push_to_talk")
        self.hotkey_mode_combo.addItem("Toggle (press to start/stop)", "toggle")
        form.addRow("Hotkey Mode:", self.hotkey_mode_combo)

        self.auto_edit_cb = QCheckBox("Enable Auto-Edit (AI Cleanup) by default")
        self.auto_edit_cb.setToolTip("Uncheck for instant RAW mode (zero LLM latency/RAM).")
        form.addRow("", self.auto_edit_cb)

        self.floating_mic_cb = QCheckBox("Show floating mouse Hold-to-Talk mic button on screen edge")
        self.floating_mic_cb.setToolTip(
            "Hover the small edge tab to pop it open, hold left-click to speak, release to transcribe & paste."
        )
        form.addRow("", self.floating_mic_cb)

        self.restore_delay_spin = QSpinBox()
        self.restore_delay_spin.setRange(0, 5000)
        self.restore_delay_spin.setSingleStep(50)
        self.restore_delay_spin.setSuffix(" ms")
        self.restore_delay_spin.setToolTip("Delay before restoring original clipboard (200 ms recommended for Electron apps).")
        form.addRow("Clipboard Restore Delay:", self.restore_delay_spin)

        self.startup_cb = QCheckBox("Start LocalFlow automatically when I sign in to Windows")
        self.startup_cb.setToolTip("Registers a per-user HKCU Run entry using pythonw.exe (no admin needed).")
        form.addRow("", self.startup_cb)

        layout.addWidget(grp)
        layout.addStretch(1)
        return tab

    def _build_models_tab(self) -> QWidget:
        content = QWidget()
        layout = QVBoxLayout(content)
        layout.setContentsMargins(14, 14, 14, 14)

        perf_grp = QGroupBox("Resource Profile && Language")
        perf_form = QFormLayout(perf_grp)
        perf_form.setSpacing(8)

        self.profile_combo = QComboBox()
        self.profile_combo.addItem("Eco (~1.0 GB peak VRAM, 0 GB idle)", "eco")
        self.profile_combo.addItem("Fast GPU (~2.5 GB peak VRAM, 0 GB idle)", "fast_gpu")
        self.profile_combo.addItem("Zero-VRAM / Gaming (0 MB VRAM always)", "zero_vram")
        perf_form.addRow("Resource Profile:", self.profile_combo)

        self.language_combo = QComboBox()
        self.language_combo.addItem("Auto EN / FA (strictly English & Farsi)", "auto_en_fa")
        self.language_combo.addItem("English Only (en)", "en")
        self.language_combo.addItem("Farsi Only (fa)", "fa")
        perf_form.addRow("Language Mode:", self.language_combo)

        self.stt_model_combo = QComboBox()
        self.stt_model_combo.setEditable(True)
        for m in _STT_MODEL_PRESETS:
            self.stt_model_combo.addItem(m)
        perf_form.addRow("STT Model (faster-whisper):", self.stt_model_combo)

        self.stt_unload_spin = QSpinBox()
        self.stt_unload_spin.setRange(0, 3600)
        self.stt_unload_spin.setSingleStep(30)
        self.stt_unload_spin.setSuffix(" s (0 = never)")
        perf_form.addRow("Whisper Idle Unload:", self.stt_unload_spin)

        self.llm_provider_combo = QComboBox()
        self.llm_provider_combo.addItem("Local Ollama (100% Offline — Default)", "ollama")
        self.llm_provider_combo.addItem("OpenRouter.ai (Optional Cloud / Free Models)", "openrouter")
        perf_form.addRow("LLM Provider:", self.llm_provider_combo)
        layout.addWidget(perf_grp)

        self.ollama_grp = QGroupBox("Local Ollama Auto-Editor && Summarizer")
        llm_form = QFormLayout(self.ollama_grp)
        llm_form.setSpacing(8)

        self.ollama_url_input = QLineEdit()
        self.ollama_url_input.setPlaceholderText("http://localhost:11434")
        llm_form.addRow("Ollama Base URL:", self.ollama_url_input)

        llm_row = QHBoxLayout()
        self.llm_model_combo = QComboBox()
        self.llm_model_combo.setEditable(True)
        for m in _LLM_MODEL_PRESETS:
            self.llm_model_combo.addItem(m)
        llm_row.addWidget(self.llm_model_combo, stretch=1)
        self.test_ollama_btn = QPushButton("Test Connection / Refresh Models")
        llm_row.addWidget(self.test_ollama_btn)
        llm_form.addRow("LLM Model:", llm_row)

        self.ollama_status_label = QLabel("Not checked yet")
        self.ollama_status_label.setStyleSheet("color: #94a3b8;")
        llm_form.addRow("Ollama Status:", self.ollama_status_label)

        self.keep_alive_combo = QComboBox()
        self.keep_alive_combo.setEditable(True)
        for val in _KEEP_ALIVE_PRESETS:
            self.keep_alive_combo.addItem(val)
        llm_form.addRow("LLM keep_alive:", self.keep_alive_combo)
        layout.addWidget(self.ollama_grp)

        self.openrouter_grp = QGroupBox("OpenRouter.ai (Optional Cloud — Free Models)")
        or_form = QFormLayout(self.openrouter_grp)
        or_form.setSpacing(8)

        key_row = QHBoxLayout()
        self.openrouter_key_input = QLineEdit()
        self.openrouter_key_input.setEchoMode(QLineEdit.EchoMode.Password)
        self.openrouter_key_input.setPlaceholderText("sk-or-v1-… (or leave blank to use OPENROUTER_API_KEY)")
        key_row.addWidget(self.openrouter_key_input, stretch=1)
        self.show_or_key_btn = QPushButton("Show")
        self.show_or_key_btn.setCheckable(True)
        key_row.addWidget(self.show_or_key_btn)
        or_form.addRow("API Key:", key_row)

        self.openrouter_url_input = QLineEdit()
        self.openrouter_url_input.setPlaceholderText(DEFAULT_OPENROUTER_BASE_URL)
        or_form.addRow("Base URL:", self.openrouter_url_input)

        or_model_row = QHBoxLayout()
        self.openrouter_model_combo = QComboBox()
        self.openrouter_model_combo.setEditable(True)
        for m in RECOMMENDED_FREE_MODELS:
            self.openrouter_model_combo.addItem(m)
        or_model_row.addWidget(self.openrouter_model_combo, stretch=1)
        self.test_openrouter_btn = QPushButton("Fetch Free Models / Test")
        or_model_row.addWidget(self.test_openrouter_btn)
        or_form.addRow("Free Model:", or_model_row)

        self.openrouter_status_label = QLabel("Not checked yet")
        self.openrouter_status_label.setStyleSheet("color: #94a3b8;")
        or_form.addRow("OpenRouter Status:", self.openrouter_status_label)

        privacy_note = QLabel(
            "Stored locally in gitignored data/config.json. When OpenRouter is selected, dictation "
            "transcripts are sent to OpenRouter.ai (0 MB local LLM VRAM/RAM)."
        )
        privacy_note.setWordWrap(True)
        privacy_note.setStyleSheet("color: #94a3b8; font-size: 11px;")
        or_form.addRow("", privacy_note)
        layout.addWidget(self.openrouter_grp)

        tel_grp = QGroupBox("Live Telemetry")
        tel_layout = QVBoxLayout(tel_grp)
        self.telemetry_label = QLabel("—")
        self.telemetry_label.setStyleSheet("color: #a5b4fc; font-weight: 600;")
        tel_layout.addWidget(self.telemetry_label)
        layout.addWidget(tel_grp)

        layout.addStretch(1)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QScrollArea.Shape.NoFrame)
        scroll.setWidget(content)
        return scroll

    def _build_audio_tab(self) -> QWidget:
        tab = QWidget()
        layout = QVBoxLayout(tab)
        layout.setContentsMargins(14, 14, 14, 14)

        grp = QGroupBox("Microphone && WASAPI Loopback")
        form = QFormLayout(grp)
        form.setSpacing(10)

        mic_row = QHBoxLayout()
        self.mic_combo = QComboBox()
        mic_row.addWidget(self.mic_combo, stretch=1)
        self.refresh_audio_btn = QPushButton("Refresh Devices")
        mic_row.addWidget(self.refresh_audio_btn)
        form.addRow("Preferred Microphone:", mic_row)

        test_row = QHBoxLayout()
        self.mic_test_btn = QPushButton("Start Mic Test")
        test_row.addWidget(self.mic_test_btn)
        self.mic_test_bar = QProgressBar()
        self.mic_test_bar.setRange(0, 100)
        self.mic_test_bar.setTextVisible(False)
        test_row.addWidget(self.mic_test_bar, stretch=1)
        form.addRow("Mic Level Test:", test_row)

        self.loopback_combo = QComboBox()
        form.addRow("Default Meeting Loopback:", self.loopback_combo)

        hint = QLabel(
            "Tip: Prefer a USB mic with A2DP Headphones (e.g. WH-XB900N) and avoid [BT-HFP] endpoints "
            "to keep stereo audio quality."
        )
        hint.setWordWrap(True)
        hint.setStyleSheet("color: #94a3b8; font-size: 11px;")
        form.addRow("", hint)

        layout.addWidget(grp)
        layout.addStretch(1)
        return tab

    def _build_tones_tab(self) -> QWidget:
        tab = QWidget()
        layout = QVBoxLayout(tab)
        layout.setContentsMargins(12, 12, 12, 12)
        layout.setSpacing(8)

        self.tone_table = QTableWidget(0, 6)
        self.tone_table.setHorizontalHeaderLabels(["On", "Priority", "Name", "Tone", "Exe Pattern", "Title Pattern"])
        self.tone_table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.tone_table.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.tone_table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.tone_table.horizontalHeader().setSectionResizeMode(2, QHeaderView.ResizeMode.Stretch)
        self.tone_table.horizontalHeader().setSectionResizeMode(4, QHeaderView.ResizeMode.Stretch)
        self.tone_table.horizontalHeader().setSectionResizeMode(5, QHeaderView.ResizeMode.Stretch)
        self.tone_table.setColumnWidth(0, 44)
        self.tone_table.setColumnWidth(1, 64)
        self.tone_table.setColumnWidth(3, 96)
        layout.addWidget(self.tone_table, stretch=1)

        form_grp = QGroupBox("Add / Edit Tone Rule (Lower priority runs first)")
        form_layout = QVBoxLayout(form_grp)
        row1 = QHBoxLayout()
        self.rule_name_input = QLineEdit()
        self.rule_name_input.setPlaceholderText("Rule name (e.g., Notion Web)")
        row1.addWidget(self.rule_name_input, stretch=2)

        self.rule_tone_combo = QComboBox()
        for t in ("casual", "professional", "technical", "default"):
            self.rule_tone_combo.addItem(t.capitalize(), t)
        row1.addWidget(self.rule_tone_combo)

        self.rule_priority_spin = QSpinBox()
        self.rule_priority_spin.setRange(1, 999)
        self.rule_priority_spin.setValue(15)
        self.rule_priority_spin.setPrefix("p=")
        row1.addWidget(self.rule_priority_spin)

        self.rule_enabled_cb = QCheckBox("Enabled")
        self.rule_enabled_cb.setChecked(True)
        row1.addWidget(self.rule_enabled_cb)
        form_layout.addLayout(row1)

        row2 = QHBoxLayout()
        self.rule_exe_input = QLineEdit()
        self.rule_exe_input.setPlaceholderText("Exe(s), comma-separated (e.g., code.exe)")
        row2.addWidget(self.rule_exe_input, stretch=1)
        self.rule_title_input = QLineEdit()
        self.rule_title_input.setPlaceholderText("Browser title pattern (e.g., notion)")
        row2.addWidget(self.rule_title_input, stretch=1)
        form_layout.addLayout(row2)

        btns = QHBoxLayout()
        self.rule_new_btn = QPushButton("New / Clear")
        self.rule_save_btn = QPushButton("Save Rule")
        self.rule_save_btn.setObjectName("primaryBtn")
        self.rule_delete_btn = QPushButton("Delete Selected")
        self.rule_delete_btn.setObjectName("dangerBtn")
        btns.addWidget(self.rule_new_btn)
        btns.addStretch(1)
        btns.addWidget(self.rule_delete_btn)
        btns.addWidget(self.rule_save_btn)
        form_layout.addLayout(btns)
        layout.addWidget(form_grp)
        return tab

    def _build_vocab_tab(self) -> QWidget:
        tab = QWidget()
        layout = QVBoxLayout(tab)
        layout.setContentsMargins(12, 12, 12, 12)
        layout.setSpacing(8)

        self.vocab_table = QTableWidget(0, 4)
        self.vocab_table.setHorizontalHeaderLabels(["On", "Lang", "Term", "Notes"])
        self.vocab_table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.vocab_table.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.vocab_table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.vocab_table.horizontalHeader().setSectionResizeMode(2, QHeaderView.ResizeMode.Stretch)
        self.vocab_table.horizontalHeader().setSectionResizeMode(3, QHeaderView.ResizeMode.Stretch)
        self.vocab_table.setColumnWidth(0, 44)
        self.vocab_table.setColumnWidth(1, 64)
        layout.addWidget(self.vocab_table, stretch=1)

        add_grp = QGroupBox("Add Custom Dictionary Term (EN / FA)")
        row = QHBoxLayout(add_grp)
        self.vocab_term_input = QLineEdit()
        self.vocab_term_input.setPlaceholderText("Exact term or Farsi spelling (e.g., LocalFlow, می‌خواهم)")
        row.addWidget(self.vocab_term_input, stretch=2)

        self.vocab_lang_combo = QComboBox()
        for lang in ("both", "en", "fa"):
            self.vocab_lang_combo.addItem(lang, lang)
        row.addWidget(self.vocab_lang_combo)

        self.vocab_notes_input = QLineEdit()
        self.vocab_notes_input.setPlaceholderText("Optional note")
        row.addWidget(self.vocab_notes_input, stretch=1)

        self.vocab_add_btn = QPushButton("Add")
        self.vocab_add_btn.setObjectName("primaryBtn")
        row.addWidget(self.vocab_add_btn)

        self.vocab_delete_btn = QPushButton("Delete Selected")
        self.vocab_delete_btn.setObjectName("dangerBtn")
        row.addWidget(self.vocab_delete_btn)
        layout.addWidget(add_grp)
        return tab

    def _build_snippets_tab(self) -> QWidget:
        tab = QWidget()
        layout = QVBoxLayout(tab)
        layout.setContentsMargins(12, 12, 12, 12)
        layout.setSpacing(8)

        self.snippet_table = QTableWidget(0, 4)
        self.snippet_table.setHorizontalHeaderLabels(["On", "Mode", "Trigger", "Expansion"])
        self.snippet_table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.snippet_table.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.snippet_table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.snippet_table.horizontalHeader().setSectionResizeMode(2, QHeaderView.ResizeMode.Stretch)
        self.snippet_table.horizontalHeader().setSectionResizeMode(3, QHeaderView.ResizeMode.Stretch)
        self.snippet_table.setColumnWidth(0, 44)
        self.snippet_table.setColumnWidth(1, 68)
        layout.addWidget(self.snippet_table, stretch=1)

        form_grp = QGroupBox("Add / Edit Voice Snippet")
        form_layout = QVBoxLayout(form_grp)
        top_row = QHBoxLayout()
        self.snip_trigger_input = QLineEdit()
        self.snip_trigger_input.setPlaceholderText("Spoken trigger phrase (e.g., insert my calendar link)")
        top_row.addWidget(self.snip_trigger_input, stretch=2)

        self.snip_mode_combo = QComboBox()
        self.snip_mode_combo.addItem("exact (bypass AI)", "exact")
        self.snip_mode_combo.addItem("inline (placeholder protected)", "inline")
        top_row.addWidget(self.snip_mode_combo)

        self.snip_enabled_cb = QCheckBox("Enabled")
        self.snip_enabled_cb.setChecked(True)
        top_row.addWidget(self.snip_enabled_cb)
        form_layout.addLayout(top_row)

        self.snip_expansion_input = QPlainTextEdit()
        self.snip_expansion_input.setPlaceholderText("Verbatim expansion text, URL, email, or multi-line template…")
        self.snip_expansion_input.setFixedHeight(78)
        form_layout.addWidget(self.snip_expansion_input)

        btns = QHBoxLayout()
        self.snip_new_btn = QPushButton("New / Clear")
        self.snip_save_btn = QPushButton("Save Snippet")
        self.snip_save_btn.setObjectName("primaryBtn")
        self.snip_delete_btn = QPushButton("Delete Selected")
        self.snip_delete_btn.setObjectName("dangerBtn")
        btns.addWidget(self.snip_new_btn)
        btns.addStretch(1)
        btns.addWidget(self.snip_delete_btn)
        btns.addWidget(self.snip_save_btn)
        form_layout.addLayout(btns)
        layout.addWidget(form_grp)
        return tab

    def _wire_signals(self) -> None:
        self.apply_btn.clicked.connect(self.apply_and_save)
        self.close_btn.clicked.connect(self.close)
        self.detect_hotkey_btn.clicked.connect(self._on_detect_hotkey_toggled)
        self.test_ollama_btn.clicked.connect(self.check_ollama_connection)
        self.llm_provider_combo.currentIndexChanged.connect(self._sync_provider_panels)
        self.test_openrouter_btn.clicked.connect(self.check_openrouter_connection)
        self.show_or_key_btn.toggled.connect(self._toggle_openrouter_key_visibility)
        self.refresh_audio_btn.clicked.connect(self.refresh_audio_devices)
        self.mic_test_btn.clicked.connect(self._toggle_mic_test)

        self.tone_table.itemSelectionChanged.connect(self._on_tone_row_selected)
        self.tone_table.itemChanged.connect(self._on_tone_check_changed)
        self.rule_new_btn.clicked.connect(self._clear_tone_form)
        self.rule_save_btn.clicked.connect(self._save_tone_rule)
        self.rule_delete_btn.clicked.connect(self._delete_tone_rule)

        self.vocab_table.itemChanged.connect(self._on_vocab_check_changed)
        self.vocab_add_btn.clicked.connect(self._add_vocab_term)
        self.vocab_delete_btn.clicked.connect(self._delete_vocab_term)

        self.snippet_table.itemSelectionChanged.connect(self._on_snippet_row_selected)
        self.snippet_table.itemChanged.connect(self._on_snippet_check_changed)
        self.snip_new_btn.clicked.connect(self._clear_snippet_form)
        self.snip_save_btn.clicked.connect(self._save_snippet)
        self.snip_delete_btn.clicked.connect(self._delete_snippet)

        self._bridge.ollama_checked.connect(self._on_ollama_checked)
        self._bridge.openrouter_checked.connect(self._on_openrouter_checked)
        self._bridge.mic_test_level.connect(self._on_mic_test_level)
        self._bridge.mic_test_error.connect(self._on_mic_test_error)
        self._bridge.detected_key_event.connect(self._on_detected_key_event)

    def _set_combo_value(self, combo: QComboBox, value: str) -> None:
        idx = combo.findData(value)
        if idx >= 0:
            combo.setCurrentIndex(idx)
            return
        idx = combo.findText(value)
        if idx >= 0:
            combo.setCurrentIndex(idx)
        elif combo.isEditable():
            combo.setEditText(value)

    def load_from_config(self, config: AppConfig) -> None:
        self._config = replace(config)
        self._set_combo_value(self.hotkey_combo, config.hotkey)
        self._set_combo_value(self.hotkey_mode_combo, config.hotkey_mode)
        self.auto_edit_cb.setChecked(config.auto_edit_enabled)
        self.floating_mic_cb.setChecked(config.show_floating_mic)
        self.restore_delay_spin.setValue(config.clipboard_restore_delay_ms)
        self.startup_cb.setChecked(self._startup_getter())

        self._set_combo_value(self.profile_combo, config.profile)
        self._set_combo_value(self.language_combo, config.language_mode)
        self._set_combo_value(self.stt_model_combo, config.stt_model)
        self.stt_unload_spin.setValue(int(round(config.stt_idle_unload_seconds)))
        self._set_combo_value(self.llm_provider_combo, config.llm_provider)
        self.ollama_url_input.setText(config.ollama_base_url)
        self._set_combo_value(self.llm_model_combo, config.llm_model)
        self._set_combo_value(self.keep_alive_combo, config.llm_keep_alive)
        self.openrouter_key_input.setText(config.openrouter_api_key)
        self.openrouter_url_input.setText(config.openrouter_base_url)
        self._set_combo_value(self.openrouter_model_combo, config.openrouter_model)
        self._sync_provider_panels()

    def collect_config(self) -> AppConfig:
        """Build an ``AppConfig`` from the current UI controls (raises ValueError if invalid)."""
        hotkey = self.hotkey_combo.currentText().strip()
        parse_hotkey(hotkey)  # validates non-empty/parseable hotkey spec
        mic_data = self.mic_combo.currentData()
        if isinstance(mic_data, tuple) and len(mic_data) == 2:
            mic_name, mic_hostapi = mic_data
        else:
            mic_name, mic_hostapi = None, None
        loopback_name = self.loopback_combo.currentData()
        return AppConfig(
            profile=str(self.profile_combo.currentData() or "eco"),
            language_mode=str(self.language_combo.currentData() or "auto_en_fa"),
            hotkey=hotkey,
            hotkey_mode=str(self.hotkey_mode_combo.currentData() or "push_to_talk"),
            auto_edit_enabled=self.auto_edit_cb.isChecked(),
            stt_model=self.stt_model_combo.currentText().strip() or "deepdml/whisper-large-v3-turbo-ct2",
            llm_provider=str(self.llm_provider_combo.currentData() or "ollama"),
            llm_model=self.llm_model_combo.currentText().strip() or "qwen3:1.7b",
            ollama_base_url=self.ollama_url_input.text().strip() or "http://localhost:11434",
            openrouter_api_key=self.openrouter_key_input.text().strip(),
            openrouter_model=self.openrouter_model_combo.currentText().strip() or DEFAULT_OPENROUTER_MODEL,
            openrouter_base_url=self.openrouter_url_input.text().strip() or DEFAULT_OPENROUTER_BASE_URL,
            mic_name=mic_name,
            mic_hostapi=mic_hostapi,
            loopback_device_name=(str(loopback_name) if loopback_name else None),
            clipboard_restore_delay_ms=self.restore_delay_spin.value(),
            stt_idle_unload_seconds=float(self.stt_unload_spin.value()),
            llm_keep_alive=self.keep_alive_combo.currentText().strip() or "2m",
            show_floating_mic=self.floating_mic_cb.isChecked(),
        )

    def apply_and_save(self) -> bool:
        try:
            new_cfg = self.collect_config()
        except ValueError as exc:
            QMessageBox.warning(self, "Invalid Setting", str(exc))
            return False

        desired_startup = self.startup_cb.isChecked()
        current_startup = self._startup_getter()
        if desired_startup != current_startup:
            ok = self._startup_setter(desired_startup)
            if not ok:
                self.startup_cb.setChecked(current_startup)
                self.footer_status.setText("Settings saved, but failed to update Windows Startup registry.")

        self._config = replace(new_cfg)
        self.config_applied.emit(new_cfg)
        self.footer_status.setText("Settings saved & applied live.")
        self.refresh_telemetry()
        return True

    def refresh_telemetry(self) -> None:
        if self._get_telemetry is not None:
            self.telemetry_label.setText(self._get_telemetry())

    def check_ollama_connection(self) -> None:
        url = self.ollama_url_input.text().strip() or "http://localhost:11434"
        self.ollama_status_label.setText("Checking…")
        self.ollama_status_label.setStyleSheet("color: #f59e0b;")
        self.test_ollama_btn.setEnabled(False)

        def _worker() -> None:
            try:
                models = self._ollama_probe(url)
                self._bridge.ollama_checked.emit(True, f"Online ({len(models)} models)", models)
            except (OllamaError, Exception) as exc:
                self._bridge.ollama_checked.emit(False, f"Offline: {exc}", [])

        threading.Thread(target=_worker, daemon=True, name="localflow-ollama-probe").start()

    def _on_ollama_checked(self, ok: bool, message: str, models: list[Any]) -> None:
        self.test_ollama_btn.setEnabled(True)
        self.ollama_status_label.setText(message)
        self.ollama_status_label.setStyleSheet("color: #22c55e;" if ok else "color: #f87171;")
        if ok and models:
            current_text = self.llm_model_combo.currentText()
            seen = {self.llm_model_combo.itemText(i) for i in range(self.llm_model_combo.count())}
            for name in models:
                s = str(name)
                if s and s not in seen:
                    self.llm_model_combo.addItem(s)
                    seen.add(s)
            self.llm_model_combo.setEditText(current_text)

    def _sync_provider_panels(self) -> None:
        is_openrouter = self.llm_provider_combo.currentData() == "openrouter"
        # Keep both provider sections interactive so users can paste keys and test
        # connectivity before switching the live provider.
        self.ollama_grp.setEnabled(True)
        self.openrouter_grp.setEnabled(True)
        active_style = "QGroupBox { border: 1.5px solid #6366f1; } QGroupBox::title { color: #a5b4fc; }"
        inactive_style = "QGroupBox { border: 1px solid #2b3042; } QGroupBox::title { color: #94a3b8; }"
        if is_openrouter:
            self.ollama_grp.setTitle("Local Ollama Auto-Editor && Summarizer")
            self.ollama_grp.setStyleSheet(inactive_style)
            self.openrouter_grp.setTitle("OpenRouter.ai — Active Provider (Free Models)")
            self.openrouter_grp.setStyleSheet(active_style)
        else:
            self.ollama_grp.setTitle("Local Ollama — Active Provider (100% Offline)")
            self.ollama_grp.setStyleSheet(active_style)
            self.openrouter_grp.setTitle("OpenRouter.ai (Optional Cloud — Free Models)")
            self.openrouter_grp.setStyleSheet(inactive_style)

    def _toggle_openrouter_key_visibility(self, visible: bool) -> None:
        self.openrouter_key_input.setEchoMode(
            QLineEdit.EchoMode.Normal if visible else QLineEdit.EchoMode.Password
        )
        self.show_or_key_btn.setText("Hide" if visible else "Show")

    def check_openrouter_connection(self) -> None:
        url = self.openrouter_url_input.text().strip() or DEFAULT_OPENROUTER_BASE_URL
        key = self.openrouter_key_input.text().strip()
        self.openrouter_status_label.setText("Checking…")
        self.openrouter_status_label.setStyleSheet("color: #f59e0b;")
        self.test_openrouter_btn.setEnabled(False)

        def _worker() -> None:
            try:
                models = self._openrouter_probe(url, key)
                self._bridge.openrouter_checked.emit(True, f"Online ({len(models)} free models)", models)
            except (OllamaError, Exception) as exc:
                self._bridge.openrouter_checked.emit(False, f"Error: {exc}", [])

        threading.Thread(target=_worker, daemon=True, name="localflow-openrouter-probe").start()

    def _on_openrouter_checked(self, ok: bool, message: str, models: list[Any]) -> None:
        self.test_openrouter_btn.setEnabled(True)
        self.openrouter_status_label.setText(message)
        self.openrouter_status_label.setStyleSheet("color: #22c55e;" if ok else "color: #f87171;")
        if ok and models:
            current_text = self.openrouter_model_combo.currentText()
            seen = {
                self.openrouter_model_combo.itemText(i)
                for i in range(self.openrouter_model_combo.count())
            }
            for name in models:
                s = str(name)
                if s and s not in seen:
                    self.openrouter_model_combo.addItem(s)
                    seen.add(s)
            self.openrouter_model_combo.setEditText(current_text)

    def refresh_audio_devices(self) -> None:
        # Microphones
        self.mic_combo.clear()
        self.mic_combo.addItem("Auto-select best hardware microphone (prefer USB)", None)
        try:
            mics = [d for d in self._mic_lister() if not d.is_mapper]
        except Exception:
            mics = []
        selected_mic_idx = 0
        for i, dev in enumerate(mics, start=1):
            tags: list[str] = []
            if dev.is_default:
                tags.append("Default")
            if dev.is_bluetooth_hfp:
                tags.append("BT-HFP")
            if dev.is_virtual:
                tags.append("VIRTUAL")
            tag_str = f" [{' | '.join(tags)}]" if tags else ""
            label = f"{dev.name} ({dev.hostapi}){tag_str}"
            self.mic_combo.addItem(label, (dev.name, dev.hostapi))
            if (
                self._config.mic_name
                and dev.name.lower() == self._config.mic_name.lower()
                and (not self._config.mic_hostapi or dev.hostapi.lower() == self._config.mic_hostapi.lower())
            ):
                selected_mic_idx = i
        self.mic_combo.setCurrentIndex(selected_mic_idx)

        # WASAPI Loopback outputs
        self.loopback_combo.clear()
        self.loopback_combo.addItem("Active Windows default output", None)
        try:
            loopbacks = self._loopback_lister()
        except Exception:
            loopbacks = []
        selected_lb_idx = 0
        for i, dev in enumerate(loopbacks, start=1):
            self.loopback_combo.addItem(dev.display_label, dev.name)
            if self._config.loopback_device_name and dev.name == self._config.loopback_device_name:
                selected_lb_idx = i
        self.loopback_combo.setCurrentIndex(selected_lb_idx)

    def _toggle_mic_test(self) -> None:
        if self._mic_tester is not None:
            self._stop_mic_test()
            return
        mic_data = self.mic_combo.currentData()
        mic_name, mic_hostapi = mic_data if isinstance(mic_data, tuple) else (None, None)
        tester = MicRecorder(
            MicRecorderConfig(sample_rate=16000, device_name=mic_name, device_hostapi=mic_hostapi),
            on_level=self._bridge.mic_test_level.emit,
        )
        try:
            tester.start()
        except Exception as exc:
            self._on_mic_test_error(str(exc))
            return
        self._mic_tester = tester
        self._mic_level_target = 0.0
        self.mic_test_btn.setText("Stop Mic Test")
        self._mic_timer.start()

    def _stop_mic_test(self) -> None:
        self._mic_timer.stop()
        tester = self._mic_tester
        self._mic_tester = None
        if tester is not None:
            try:
                tester.stop()
            except Exception:
                pass
        self._mic_level_target = 0.0
        self.mic_test_bar.setValue(0)
        self.mic_test_btn.setText("Start Mic Test")

    def _on_mic_test_level(self, rms: float) -> None:
        self._mic_level_target = max(min(100.0, rms * 350.0), self._mic_level_target * 0.6)

    def _tick_mic_bar(self) -> None:
        self._mic_level_target *= 0.72
        self.mic_test_bar.setValue(int(round(self._mic_level_target)))

    def _on_mic_test_error(self, message: str) -> None:
        self._stop_mic_test()
        QMessageBox.warning(self, "Mic Test Failed", message)

    # --- Tone Rules tab ---
    def refresh_tone_rules(self) -> None:
        rules = self._tone_repo.list_rules()
        self.tone_table.blockSignals(True)
        try:
            self.tone_table.setRowCount(len(rules))
            for row, rule in enumerate(rules):
                chk = QTableWidgetItem()
                chk.setFlags(Qt.ItemFlag.ItemIsUserCheckable | Qt.ItemFlag.ItemIsEnabled | Qt.ItemFlag.ItemIsSelectable)
                chk.setCheckState(Qt.CheckState.Checked if rule.enabled else Qt.CheckState.Unchecked)
                chk.setData(Qt.ItemDataRole.UserRole, rule.id)
                self.tone_table.setItem(row, 0, chk)
                self.tone_table.setItem(row, 1, QTableWidgetItem(str(rule.priority)))
                self.tone_table.setItem(row, 2, QTableWidgetItem(rule.name))
                self.tone_table.setItem(row, 3, QTableWidgetItem(rule.tone))
                self.tone_table.setItem(row, 4, QTableWidgetItem(rule.exe_pattern))
                self.tone_table.setItem(row, 5, QTableWidgetItem(rule.title_pattern))
        finally:
            self.tone_table.blockSignals(False)

    def _on_tone_row_selected(self) -> None:
        row = self.tone_table.currentRow()
        if row < 0:
            return
        item0 = self.tone_table.item(row, 0)
        if item0 is None:
            return
        self._editing_rule_id = int(item0.data(Qt.ItemDataRole.UserRole))
        self.rule_enabled_cb.setChecked(item0.checkState() == Qt.CheckState.Checked)
        self.rule_priority_spin.setValue(int(self.tone_table.item(row, 1).text()))
        self.rule_name_input.setText(self.tone_table.item(row, 2).text())
        self._set_combo_value(self.rule_tone_combo, self.tone_table.item(row, 3).text())
        self.rule_exe_input.setText(self.tone_table.item(row, 4).text())
        self.rule_title_input.setText(self.tone_table.item(row, 5).text())

    def _on_tone_check_changed(self, item: QTableWidgetItem) -> None:
        if item.column() != 0:
            return
        rule_id = item.data(Qt.ItemDataRole.UserRole)
        if rule_id is not None:
            self._tone_repo.set_enabled(int(rule_id), item.checkState() == Qt.CheckState.Checked)

    def _clear_tone_form(self) -> None:
        self._editing_rule_id = None
        self.tone_table.clearSelection()
        self.rule_name_input.clear()
        self.rule_exe_input.clear()
        self.rule_title_input.clear()
        self.rule_priority_spin.setValue(15)
        self.rule_enabled_cb.setChecked(True)

    def _save_tone_rule(self) -> None:
        try:
            if self._editing_rule_id is not None:
                self._tone_repo.update_rule(
                    self._editing_rule_id,
                    name=self.rule_name_input.text(),
                    tone=str(self.rule_tone_combo.currentData()),
                    exe_pattern=self.rule_exe_input.text(),
                    title_pattern=self.rule_title_input.text(),
                    priority=self.rule_priority_spin.value(),
                    enabled=self.rule_enabled_cb.isChecked(),
                )
            else:
                self._tone_repo.add_rule(
                    self.rule_name_input.text(),
                    tone=str(self.rule_tone_combo.currentData()),
                    exe_pattern=self.rule_exe_input.text(),
                    title_pattern=self.rule_title_input.text(),
                    priority=self.rule_priority_spin.value(),
                    enabled=self.rule_enabled_cb.isChecked(),
                )
        except ValueError as exc:
            QMessageBox.warning(self, "Invalid Tone Rule", str(exc))
            return
        self._clear_tone_form()
        self.refresh_tone_rules()
        self.footer_status.setText("Tone rule saved (active immediately).")

    def _delete_tone_rule(self) -> None:
        row = self.tone_table.currentRow()
        if row < 0:
            return
        item0 = self.tone_table.item(row, 0)
        if item0 is None:
            return
        self._tone_repo.remove_rule(int(item0.data(Qt.ItemDataRole.UserRole)))
        self._clear_tone_form()
        self.refresh_tone_rules()
        self.footer_status.setText("Tone rule deleted.")

    # --- Custom Dictionary tab ---
    def refresh_vocabulary(self) -> None:
        entries = self._vocab_repo.list_entries()
        self.vocab_table.blockSignals(True)
        try:
            self.vocab_table.setRowCount(len(entries))
            for row, entry in enumerate(entries):
                chk = QTableWidgetItem()
                chk.setFlags(Qt.ItemFlag.ItemIsUserCheckable | Qt.ItemFlag.ItemIsEnabled | Qt.ItemFlag.ItemIsSelectable)
                chk.setCheckState(Qt.CheckState.Checked if entry.enabled else Qt.CheckState.Unchecked)
                chk.setData(Qt.ItemDataRole.UserRole, entry.id)
                self.vocab_table.setItem(row, 0, chk)
                self.vocab_table.setItem(row, 1, QTableWidgetItem(entry.language))
                self.vocab_table.setItem(row, 2, QTableWidgetItem(entry.term))
                self.vocab_table.setItem(row, 3, QTableWidgetItem(entry.notes))
        finally:
            self.vocab_table.blockSignals(False)

    def _on_vocab_check_changed(self, item: QTableWidgetItem) -> None:
        if item.column() != 0:
            return
        entry_id = item.data(Qt.ItemDataRole.UserRole)
        if entry_id is not None:
            self._vocab_repo.set_enabled(int(entry_id), item.checkState() == Qt.CheckState.Checked)

    def _add_vocab_term(self) -> None:
        try:
            self._vocab_repo.add(
                self.vocab_term_input.text(),
                language=str(self.vocab_lang_combo.currentData()),
                notes=self.vocab_notes_input.text(),
            )
        except ValueError as exc:
            QMessageBox.warning(self, "Invalid Vocabulary Term", str(exc))
            return
        self.vocab_term_input.clear()
        self.vocab_notes_input.clear()
        self.refresh_vocabulary()
        self.footer_status.setText("Dictionary term added (active immediately).")

    def _delete_vocab_term(self) -> None:
        row = self.vocab_table.currentRow()
        if row < 0:
            return
        item0 = self.vocab_table.item(row, 0)
        if item0 is None:
            return
        self._vocab_repo.remove(int(item0.data(Qt.ItemDataRole.UserRole)))
        self.refresh_vocabulary()
        self.footer_status.setText("Dictionary term deleted.")

    # --- Voice Snippets tab ---
    def refresh_snippets(self) -> None:
        entries = self._snippets_repo.list_entries()
        self.snippet_table.blockSignals(True)
        try:
            self.snippet_table.setRowCount(len(entries))
            for row, entry in enumerate(entries):
                chk = QTableWidgetItem()
                chk.setFlags(Qt.ItemFlag.ItemIsUserCheckable | Qt.ItemFlag.ItemIsEnabled | Qt.ItemFlag.ItemIsSelectable)
                chk.setCheckState(Qt.CheckState.Checked if entry.enabled else Qt.CheckState.Unchecked)
                chk.setData(Qt.ItemDataRole.UserRole, entry.id)
                self.snippet_table.setItem(row, 0, chk)
                self.snippet_table.setItem(row, 1, QTableWidgetItem(entry.match_mode))
                self.snippet_table.setItem(row, 2, QTableWidgetItem(entry.trigger))
                exp_item = QTableWidgetItem(entry.expansion.replace("\n", " ↵ "))
                exp_item.setData(Qt.ItemDataRole.UserRole, entry.expansion)
                self.snippet_table.setItem(row, 3, exp_item)
        finally:
            self.snippet_table.blockSignals(False)

    def _on_snippet_row_selected(self) -> None:
        row = self.snippet_table.currentRow()
        if row < 0:
            return
        item0 = self.snippet_table.item(row, 0)
        if item0 is None:
            return
        self._editing_snippet_id = int(item0.data(Qt.ItemDataRole.UserRole))
        self.snip_enabled_cb.setChecked(item0.checkState() == Qt.CheckState.Checked)
        self._set_combo_value(self.snip_mode_combo, self.snippet_table.item(row, 1).text())
        self.snip_trigger_input.setText(self.snippet_table.item(row, 2).text())
        raw_exp = self.snippet_table.item(row, 3).data(Qt.ItemDataRole.UserRole)
        self.snip_expansion_input.setPlainText(str(raw_exp or ""))

    def _on_snippet_check_changed(self, item: QTableWidgetItem) -> None:
        if item.column() != 0:
            return
        snip_id = item.data(Qt.ItemDataRole.UserRole)
        if snip_id is not None:
            self._snippets_repo.set_enabled(int(snip_id), item.checkState() == Qt.CheckState.Checked)

    def _clear_snippet_form(self) -> None:
        self._editing_snippet_id = None
        self.snippet_table.clearSelection()
        self.snip_trigger_input.clear()
        self.snip_expansion_input.clear()
        self.snip_mode_combo.setCurrentIndex(0)
        self.snip_enabled_cb.setChecked(True)

    def _save_snippet(self) -> None:
        try:
            if self._editing_snippet_id is not None:
                self._snippets_repo.update(
                    self._editing_snippet_id,
                    trigger=self.snip_trigger_input.text(),
                    expansion=self.snip_expansion_input.toPlainText(),
                    match_mode=str(self.snip_mode_combo.currentData()),
                    enabled=self.snip_enabled_cb.isChecked(),
                )
            else:
                self._snippets_repo.add(
                    self.snip_trigger_input.text(),
                    self.snip_expansion_input.toPlainText(),
                    match_mode=str(self.snip_mode_combo.currentData()),
                    enabled=self.snip_enabled_cb.isChecked(),
                )
        except ValueError as exc:
            QMessageBox.warning(self, "Invalid Voice Snippet", str(exc))
            return
        self._clear_snippet_form()
        self.refresh_snippets()
        self.footer_status.setText("Voice snippet saved (active immediately).")

    def _delete_snippet(self) -> None:
        row = self.snippet_table.currentRow()
        if row < 0:
            return
        item0 = self.snippet_table.item(row, 0)
        if item0 is None:
            return
        self._snippets_repo.remove(int(item0.data(Qt.ItemDataRole.UserRole)))
        self._clear_snippet_form()
        self.refresh_snippets()
        self.footer_status.setText("Voice snippet deleted.")

    def _build_history_tab(self) -> QWidget:
        tab = QWidget()
        layout = QVBoxLayout(tab)
        layout.setContentsMargins(14, 14, 14, 14)
        layout.setSpacing(10)

        # Stats summary row (derived from dictation_stats so clearing history keeps lifetime totals).
        stats_row = QHBoxLayout()
        stats_row.setSpacing(10)
        self.hist_words_label = QLabel("0 words")
        self.hist_count_label = QLabel("0 dictations")
        self.hist_saved_label = QLabel("0m saved")
        for lbl in (self.hist_words_label, self.hist_count_label, self.hist_saved_label):
            lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
            lbl.setStyleSheet(
                "background-color: #191c26; border: 1px solid #2b3042; border-radius: 6px;"
                "padding: 8px 12px; font-weight: 700; color: #e0e7ff;"
            )
            stats_row.addWidget(lbl, stretch=1)
        layout.addLayout(stats_row)

        bar = QHBoxLayout()
        self.hist_search_input = QLineEdit()
        self.hist_search_input.setPlaceholderText("Search transcript, app, language, or mode…")
        self.hist_search_input.textChanged.connect(lambda _t: self.refresh_history())
        bar.addWidget(self.hist_search_input, stretch=1)

        refresh_btn = QPushButton("Refresh")
        refresh_btn.clicked.connect(self.refresh_history)
        bar.addWidget(refresh_btn)

        copy_btn = QPushButton("Copy")
        copy_btn.clicked.connect(self._copy_selected_history)
        bar.addWidget(copy_btn)

        del_btn = QPushButton("Delete")
        del_btn.setObjectName("dangerBtn")
        del_btn.clicked.connect(self._delete_selected_history)
        bar.addWidget(del_btn)

        clear_btn = QPushButton("Clear All")
        clear_btn.setObjectName("dangerBtn")
        clear_btn.clicked.connect(self._clear_history)
        bar.addWidget(clear_btn)
        layout.addLayout(bar)

        self.history_table = QTableWidget(0, 6)
        self.history_table.setHorizontalHeaderLabels(["Time", "Lang", "Mode", "Words", "App", "Transcript"])
        self.history_table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.history_table.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.history_table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        hdr = self.history_table.horizontalHeader()
        hdr.setSectionResizeMode(5, QHeaderView.ResizeMode.Stretch)
        for col in range(5):
            hdr.setSectionResizeMode(col, QHeaderView.ResizeMode.ResizeToContents)
        self.history_table.itemSelectionChanged.connect(self._on_history_selection_changed)
        layout.addWidget(self.history_table, stretch=1)

        self.hist_preview = QPlainTextEdit()
        self.hist_preview.setReadOnly(True)
        self.hist_preview.setMaximumHeight(92)
        self.hist_preview.setPlaceholderText("Select a row to inspect full transcript (RTL supported for Farsi).")
        layout.addWidget(self.hist_preview)

        note = QLabel("Privacy-first: text transcripts only — dictation audio is never saved to disk.")
        note.setStyleSheet("color: #94a3b8; font-size: 11px;")
        layout.addWidget(note)
        return tab

    @staticmethod
    def _contains_rtl(text: str) -> bool:
        return any("\u0600" <= ch <= "\u06ff" or "\u0750" <= ch <= "\u077f" or "\ufb50" <= ch <= "\ufdff" for ch in text)

    def refresh_history(self) -> None:
        if self._history_repo is None:
            self.hist_words_label.setText("0 words")
            self.hist_count_label.setText("0 dictations")
            self.hist_saved_label.setText("0m saved")
            self.history_table.setRowCount(0)
            return
        stats = self._history_repo.get_stats()
        self.hist_words_label.setText(f"{stats.total_words:,} words")
        self.hist_count_label.setText(f"{stats.total_dictations:,} dictations")
        saved_mins = stats.estimated_time_saved_s / 60.0
        if saved_mins >= 60:
            self.hist_saved_label.setText(f"{saved_mins / 60.0:.1f}h saved (est.)")
        else:
            self.hist_saved_label.setText(f"{saved_mins:.1f}m saved (est.)")

        query = self.hist_search_input.text()
        entries = self._history_repo.list_entries(query=query, limit=200)
        self.history_table.setRowCount(len(entries))
        for row, entry in enumerate(entries):
            ts_short = entry.created_at.replace("T", " ")[:19]
            preview = " ".join(entry.transcript.splitlines())
            if len(preview) > 100:
                preview = preview[:99] + "…"
            item0 = QTableWidgetItem(ts_short)
            item0.setData(Qt.ItemDataRole.UserRole, entry.id)
            item0.setData(Qt.ItemDataRole.UserRole + 1, entry.transcript)
            self.history_table.setItem(row, 0, item0)
            self.history_table.setItem(row, 1, QTableWidgetItem(entry.language.upper()))
            self.history_table.setItem(row, 2, QTableWidgetItem(entry.mode.upper()))
            self.history_table.setItem(row, 3, QTableWidgetItem(str(entry.word_count)))
            self.history_table.setItem(row, 4, QTableWidgetItem(entry.app_exe or "—"))
            self.history_table.setItem(row, 5, QTableWidgetItem(preview))

    def _on_history_selection_changed(self) -> None:
        row = self.history_table.currentRow()
        if row < 0:
            self.hist_preview.clear()
            return
        item0 = self.history_table.item(row, 0)
        if item0 is None:
            return
        text = str(item0.data(Qt.ItemDataRole.UserRole + 1) or "")
        self.hist_preview.setLayoutDirection(
            Qt.LayoutDirection.RightToLeft if self._contains_rtl(text) else Qt.LayoutDirection.LeftToRight
        )
        self.hist_preview.setPlainText(text)

    def _copy_selected_history(self) -> None:
        row = self.history_table.currentRow()
        if row < 0:
            return
        item0 = self.history_table.item(row, 0)
        if item0 is None:
            return
        text = str(item0.data(Qt.ItemDataRole.UserRole + 1) or "")
        from PySide6.QtWidgets import QApplication

        clipboard = QApplication.clipboard()
        if clipboard is not None:
            clipboard.setText(text)
            self.footer_status.setText("Transcript copied to clipboard.")

    def _delete_selected_history(self) -> None:
        if self._history_repo is None:
            return
        row = self.history_table.currentRow()
        if row < 0:
            return
        item0 = self.history_table.item(row, 0)
        if item0 is None:
            return
        self._history_repo.delete(int(item0.data(Qt.ItemDataRole.UserRole)))
        self.hist_preview.clear()
        self.refresh_history()
        self.footer_status.setText("History entry deleted (lifetime stats kept).")

    def _clear_history(self) -> None:
        if self._history_repo is None:
            return
        removed = self._history_repo.clear()
        self.hist_preview.clear()
        self.refresh_history()
        self.footer_status.setText(f"Cleared {removed} history entries (lifetime stats kept).")

    def showEvent(self, event: Any) -> None:  # noqa: N802
        super().showEvent(event)
        self.refresh_telemetry()
        self._telemetry_timer.start()

    def _on_detect_hotkey_toggled(self, checked: bool) -> None:
        if checked:
            self.start_hotkey_detection()
        else:
            self.cancel_hotkey_detection()

    def enqueue_detected_key(self, key_name: str, is_press: bool) -> None:
        """Thread-safe entry point fed by ``GlobalHotkeyListener`` during detect mode."""
        self._bridge.detected_key_event.emit(key_name, is_press)

    def _on_detected_key_event(self, key_name: str, is_press: bool) -> None:
        if not self._hotkey_capture.active:
            return
        if is_press:
            # pynput fires repeated press events while held; HotkeyCaptureSession tracks _pressed.
            is_repeat = key_name in self._hotkey_capture._pressed
            status, value = self._hotkey_capture.on_key_press(key_name, is_repeat=is_repeat)
            if status == "cancel":
                self._finish_hotkey_detection()
                self.footer_status.setText("Hotkey detection cancelled.")
            elif status == "preview" and value:
                self.detect_hotkey_hint.setText(f"Detected: {value} — release to save.")
        else:
            status, value = self._hotkey_capture.on_key_release(key_name)
            if status == "complete" and value:
                self._finish_hotkey_detection()
                self.hotkey_combo.setEditText(value)
                if self.apply_and_save():
                    self.footer_status.setText(f"Hotkey saved & applied: {value}")

    def start_hotkey_detection(self) -> None:
        if self._hotkey_capture.active:
            return
        self._hotkey_capture.start()
        self.detect_hotkey_btn.setChecked(True)
        self.detect_hotkey_btn.setText("Press keys… (Esc cancels)")
        self.detect_hotkey_btn.setStyleSheet(
            "background-color: #b45309; border-color: #f59e0b; color: #ffffff;"
        )
        self.detect_hotkey_hint.setText("Listening for hotkey… hold your key(s), then release to save.")
        self.detect_hotkey_hint.setStyleSheet("color: #fbbf24; font-size: 11px; font-weight: 600;")
        self.footer_status.setText("Hotkey detection active — press your desired key or combo.")
        if self._on_detect_mode_changed is not None:
            self._on_detect_mode_changed(True)
        if not self._use_global_hook_for_detect:
            self.installEventFilter(self)
            self.setFocus(Qt.FocusReason.ActiveWindowFocusReason)
            try:
                self.grabKeyboard()
            except Exception:
                pass

    def _finish_hotkey_detection(self) -> None:
        if not self._use_global_hook_for_detect:
            try:
                self.releaseKeyboard()
            except Exception:
                pass
            self.removeEventFilter(self)
        self.detect_hotkey_btn.setChecked(False)
        self.detect_hotkey_btn.setText("Detect Hotkey")
        self.detect_hotkey_btn.setStyleSheet("")
        self.detect_hotkey_hint.setText(
            "Tip: Click 'Detect Hotkey', press any key or combination (e.g. Right Ctrl or Ctrl+Alt+Space), "
            "and release to save automatically. Press Esc alone to cancel."
        )
        self.detect_hotkey_hint.setStyleSheet("color: #94a3b8; font-size: 11px;")
        if self._on_detect_mode_changed is not None:
            self._on_detect_mode_changed(False)

    def cancel_hotkey_detection(self) -> None:
        if not self._hotkey_capture.active:
            return
        self._hotkey_capture.cancel()
        self._finish_hotkey_detection()
        self.footer_status.setText("Hotkey detection cancelled.")

    def _handle_hotkey_capture_event(self, event: QKeyEvent) -> bool:
        key_name = key_event_to_canonical_name(int(event.key()), int(event.nativeVirtualKey()))
        if key_name is None:
            return True
        if event.type() == QEvent.Type.KeyPress:
            status, value = self._hotkey_capture.on_key_press(key_name, is_repeat=event.isAutoRepeat())
            if status == "cancel":
                self._finish_hotkey_detection()
                self.footer_status.setText("Hotkey detection cancelled.")
            elif status == "preview" and value:
                self.detect_hotkey_hint.setText(f"Detected: {value} — release to save.")
            return True
        if event.type() == QEvent.Type.KeyRelease:
            if event.isAutoRepeat():
                return True
            status, value = self._hotkey_capture.on_key_release(key_name)
            if status == "complete" and value:
                self._finish_hotkey_detection()
                self.hotkey_combo.setEditText(value)
                if self.apply_and_save():
                    self.footer_status.setText(f"Hotkey saved & applied: {value}")
            return True
        return False

    def eventFilter(self, watched: QObject, event: QEvent) -> bool:  # noqa: N802
        if self._hotkey_capture.active and event.type() in (QEvent.Type.KeyPress, QEvent.Type.KeyRelease):
            if isinstance(event, QKeyEvent):
                return self._handle_hotkey_capture_event(event)
        return super().eventFilter(watched, event)

    def closeEvent(self, event: QCloseEvent) -> None:  # noqa: N802
        if self._hotkey_capture.active:
            self.cancel_hotkey_detection()
        self._telemetry_timer.stop()
        self._stop_mic_test()
        event.accept()
