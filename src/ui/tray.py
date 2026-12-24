"""System tray icon and quick-switch menu for LocalFlow (PySide6)."""

from __future__ import annotations

from collections.abc import Sequence

from PySide6.QtCore import Signal
from PySide6.QtGui import QAction, QActionGroup, QColor, QIcon, QPainter, QPen, QPixmap
from PySide6.QtWidgets import QMenu, QSystemTrayIcon

_ICON_COLORS: dict[str, str] = {
    "idle": "#6366f1",
    "recording": "#ef4444",
    "transcribing": "#f59e0b",
    "editing": "#38bdf8",
    "done": "#22c55e",
    "fallback": "#f97316",
    "skipped": "#64748b",
    "error": "#dc2626",
}


def create_tray_icon(state: str = "idle") -> QIcon:
    """Paint a crisp microphone badge icon dynamically (no external asset files)."""
    size = 64
    pixmap = QPixmap(size, size)
    pixmap.fill(QColor(0, 0, 0, 0))

    painter = QPainter(pixmap)
    painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)

    accent = QColor(_ICON_COLORS.get(state, "#6366f1"))
    painter.setPen(QPen(accent, 4.0))
    painter.setBrush(QColor(22, 24, 34, 245))
    painter.drawEllipse(6, 6, size - 12, size - 12)

    # Microphone capsule.
    painter.setPen(QColor(0, 0, 0, 0))
    painter.setBrush(QColor(244, 245, 250))
    painter.drawRoundedRect(24, 16, 16, 22, 8, 8)

    # Mic cradle & stem.
    pen = QPen(QColor(244, 245, 250), 3.5)
    painter.setPen(pen)
    painter.setBrush(QColor(0, 0, 0, 0))
    painter.drawArc(18, 22, 28, 22, 180 * 16, 180 * 16)
    painter.drawLine(32, 44, 32, 50)
    painter.drawLine(25, 50, 39, 50)

    painter.end()
    return QIcon(pixmap)


class LocalFlowTray(QSystemTrayIcon):
    """System tray controller exposing language, hotkey mode, and resource profile toggles."""

    toggle_recording_requested = Signal()
    open_notetaker_requested = Signal()
    open_settings_requested = Signal()
    auto_edit_toggled = Signal(bool)
    floating_mic_toggled = Signal(bool)
    language_selected = Signal(str)
    hotkey_mode_selected = Signal(str)
    profile_selected = Signal(str)
    quit_requested = Signal()

    def __init__(
        self,
        *,
        auto_edit_enabled: bool = True,
        show_floating_mic: bool = True,
        language_mode: str = "auto_en_fa",
        hotkey_mode: str = "push_to_talk",
        profile_key: str = "eco",
        profile_items: Sequence[tuple[str, str]] = (
            ("eco", "Eco (~1GB peak, 0GB idle)"),
            ("fast_gpu", "Fast GPU (~2.5GB peak, 0GB idle)"),
            ("zero_vram", "Zero-VRAM / Gaming (0MB VRAM)"),
        ),
        hotkey_label: str = "Right Ctrl",
    ) -> None:
        super().__init__(create_tray_icon("idle"))
        self.setToolTip(f"LocalFlow — Ready ({hotkey_label})")

        self._menu = QMenu()
        self._status_action = QAction("Status: Ready", self._menu)
        self._status_action.setEnabled(False)
        self._menu.addAction(self._status_action)

        self._telemetry_action = QAction("Models: STT idle (0 MB VRAM)", self._menu)
        self._telemetry_action.setEnabled(False)
        self._menu.addAction(self._telemetry_action)

        self._toggle_action = QAction("Start / Stop Recording", self._menu)
        self._toggle_action.triggered.connect(self.toggle_recording_requested.emit)
        self._menu.addAction(self._toggle_action)

        self._notetaker_action = QAction("Open Meeting Notetaker", self._menu)
        self._notetaker_action.triggered.connect(self.open_notetaker_requested.emit)
        self._menu.addAction(self._notetaker_action)

        self._settings_action = QAction("Settings…", self._menu)
        self._settings_action.triggered.connect(self.open_settings_requested.emit)
        self._menu.addAction(self._settings_action)
        self._menu.addSeparator()

        # Prominent Auto-Edit (LLM cleanup) toggle: checked = AI cleanup, unchecked = Raw/Fast mode.
        self._auto_edit_action = QAction("Auto-Edit (AI Cleanup)", self._menu, checkable=True)
        self._auto_edit_action.setChecked(bool(auto_edit_enabled))
        self._auto_edit_action.toggled.connect(self.auto_edit_toggled.emit)
        self._menu.addAction(self._auto_edit_action)

        self._floating_mic_action = QAction("Floating Mic Button (Mouse)", self._menu, checkable=True)
        self._floating_mic_action.setChecked(bool(show_floating_mic))
        self._floating_mic_action.toggled.connect(self.floating_mic_toggled.emit)
        self._menu.addAction(self._floating_mic_action)
        self._menu.addSeparator()

        # Language submenu.
        self._lang_actions: dict[str, QAction] = {}
        lang_menu = self._menu.addMenu("Language")
        lang_group = QActionGroup(lang_menu)
        lang_group.setExclusive(True)
        for key, label in (
            ("auto_en_fa", "Auto EN / FA"),
            ("en", "English Only (EN)"),
            ("fa", "Farsi Only (FA)"),
        ):
            action = QAction(label, lang_menu, checkable=True)
            action.setChecked(key == language_mode)
            action.triggered.connect(lambda checked, k=key: checked and self.language_selected.emit(k))
            lang_group.addAction(action)
            lang_menu.addAction(action)
            self._lang_actions[key] = action

        # Hotkey mode submenu.
        self._hotkey_actions: dict[str, QAction] = {}
        self._hk_menu = self._menu.addMenu(f"Hotkey Mode ({hotkey_label})")
        hk_group = QActionGroup(self._hk_menu)
        hk_group.setExclusive(True)
        for key, label in (
            ("push_to_talk", "Push-to-Talk (hold)"),
            ("toggle", "Toggle (press start/stop)"),
        ):
            action = QAction(label, self._hk_menu, checkable=True)
            action.setChecked(key == hotkey_mode)
            action.triggered.connect(lambda checked, k=key: checked and self.hotkey_mode_selected.emit(k))
            hk_group.addAction(action)
            self._hk_menu.addAction(action)
            self._hotkey_actions[key] = action

        # Resource profile submenu.
        self._profile_actions: dict[str, QAction] = {}
        prof_menu = self._menu.addMenu("Resource Profile")
        prof_group = QActionGroup(prof_menu)
        prof_group.setExclusive(True)
        for key, label in profile_items:
            action = QAction(label, prof_menu, checkable=True)
            action.setChecked(key == profile_key)
            action.triggered.connect(lambda checked, k=key: checked and self.profile_selected.emit(k))
            prof_group.addAction(action)
            prof_menu.addAction(action)
            self._profile_actions[key] = action

        self._menu.addSeparator()
        quit_action = QAction("Exit LocalFlow", self._menu)
        quit_action.triggered.connect(self.quit_requested.emit)
        self._menu.addAction(quit_action)

        self.setContextMenu(self._menu)

    def update_status(self, state: str, summary: str) -> None:
        self.setIcon(create_tray_icon(state))
        self._status_action.setText(f"Status: {summary}")
        self.setToolTip(f"LocalFlow — {summary}")

    def update_telemetry(self, telemetry: str) -> None:
        self._telemetry_action.setText(f"Models: {telemetry}")

    def sync_hotkey_label(self, hotkey_label: str) -> None:
        self._hk_menu.setTitle(f"Hotkey Mode ({hotkey_label})")

    def sync_language(self, mode: str) -> None:
        action = self._lang_actions.get(mode)
        if action is not None:
            action.setChecked(True)

    def sync_auto_edit(self, enabled: bool) -> None:
        prev = self._auto_edit_action.blockSignals(True)
        try:
            self._auto_edit_action.setChecked(bool(enabled))
        finally:
            self._auto_edit_action.blockSignals(prev)

    def sync_floating_mic(self, enabled: bool) -> None:
        prev = self._floating_mic_action.blockSignals(True)
        try:
            self._floating_mic_action.setChecked(bool(enabled))
        finally:
            self._floating_mic_action.blockSignals(prev)

    def sync_hotkey_mode(self, mode: str) -> None:
        action = self._hotkey_actions.get(mode)
        if action is not None:
            action.setChecked(True)

    def sync_profile(self, profile_key: str) -> None:
        action = self._profile_actions.get(profile_key)
        if action is not None:
            action.setChecked(True)
