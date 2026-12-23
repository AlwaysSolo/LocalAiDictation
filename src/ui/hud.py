"""Frameless, always-on-top, non-focus-stealing floating HUD overlay (PySide6)."""

from __future__ import annotations

import ctypes
import math
import sys
from typing import Any

from PySide6.QtCore import Qt, QTimer
from PySide6.QtGui import QColor, QCursor, QFont, QGuiApplication, QPainter, QPainterPath, QPen
from PySide6.QtWidgets import QWidget

GWL_EXSTYLE = -20
WS_EX_TOOLWINDOW = 0x00000080
WS_EX_NOACTIVATE = 0x08000000

_STATE_COLORS: dict[str, str] = {
    "idle": "#6366f1",
    "recording": "#ef4444",
    "warming": "#a78bfa",
    "transcribing": "#f59e0b",
    "editing": "#38bdf8",
    "done": "#22c55e",
    "fallback": "#f97316",
    "skipped": "#94a3b8",
    "error": "#ef4444",
}

_STATE_LABELS: dict[str, str] = {
    "idle": "Ready",
    "recording": "Listening…",
    "warming": "Loading model…",
    "transcribing": "Transcribing…",
    "editing": "Editing…",
    "done": "Pasted",
    "fallback": "Pasted (raw)",
    "skipped": "No speech",
    "error": "Error",
}

_LANG_LABELS: dict[str, str] = {
    "auto_en_fa": "Auto EN/FA",
    "en": "EN",
    "fa": "FA",
}


def apply_no_activate_style(hwnd: int, user32: Any | None = None) -> int:
    """Reinforce ``WS_EX_NOACTIVATE | WS_EX_TOOLWINDOW`` on a Windows HWND."""
    if hwnd <= 0:
        return 0
    if user32 is None:
        if sys.platform != "win32":
            return 0
        user32 = ctypes.windll.user32

    get_long = getattr(user32, "GetWindowLongPtrW", None) or user32.GetWindowLongW
    set_long = getattr(user32, "SetWindowLongPtrW", None) or user32.SetWindowLongW
    current = int(get_long(hwnd, GWL_EXSTYLE))
    updated = current | WS_EX_NOACTIVATE | WS_EX_TOOLWINDOW
    if updated != current:
        set_long(hwnd, GWL_EXSTYLE, updated)
    return updated


_METER_FLOOR_DB = -58.0
_METER_NOISE_GATE = 0.25
_METER_RISE = 0.55
_METER_FALL = 0.18


def rms_to_display_level(rms: float) -> float:
    """Map linear RMS amplitude to a gated logarithmic 0..1 level for smooth bars."""
    if not math.isfinite(rms) or rms <= 0.0:
        return 0.0
    db = 20.0 * math.log10(max(rms, 1e-5))
    normalized = max(0.0, min(1.0, (db - _METER_FLOOR_DB) / (-_METER_FLOOR_DB)))
    gated = (normalized - _METER_NOISE_GATE) / (1.0 - _METER_NOISE_GATE)
    return max(0.0, min(1.0, gated))


class FloatingHUD(QWidget):
    """Sleek floating pill showing live audio bars, state, language, and profile."""

    _BAR_COUNT = 12

    def __init__(self) -> None:
        super().__init__(None)
        self.setWindowTitle("LocalFlow HUD")
        self.setWindowFlags(
            Qt.WindowType.FramelessWindowHint
            | Qt.WindowType.WindowStaysOnTopHint
            | Qt.WindowType.Tool
            | Qt.WindowType.WindowDoesNotAcceptFocus
        )
        self.setAttribute(Qt.WidgetAttribute.WA_ShowWithoutActivating, True)
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)
        self.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents, True)
        self.setFocusPolicy(Qt.FocusPolicy.NoFocus)

        self._state = "idle"
        self._message = _STATE_LABELS["idle"]
        self._language_mode = "auto_en_fa"
        self._profile_label = "Eco ~1GB"
        self._auto_edit_enabled = True
        self._target_level = 0.0
        self._bars = [0.08] * self._BAR_COUNT
        self._phase = 0.0

        self.setFixedSize(476, 54)

        self._anim_timer = QTimer(self)
        self._anim_timer.setInterval(16)  # ~60 fps only while active/visible
        self._anim_timer.timeout.connect(self._tick_animation)

        self._hide_timer = QTimer(self)
        self._hide_timer.setSingleShot(True)
        self._hide_timer.timeout.connect(self._hide_hud)

    def showEvent(self, event: Any) -> None:  # noqa: N802
        super().showEvent(event)
        try:
            apply_no_activate_style(int(self.winId()))
        except Exception:
            pass
        self._position_bottom_center()

    def _position_bottom_center(self) -> None:
        # Place on the monitor under the mouse cursor, falling back to primary screen.
        screen = None
        try:
            screen = QGuiApplication.screenAt(QCursor.pos())
        except Exception:
            screen = None
        if screen is None:
            screen = QGuiApplication.primaryScreen()
        if screen is None:
            return
        geo = screen.availableGeometry()
        x = geo.x() + (geo.width() - self.width()) // 2
        y = geo.y() + geo.height() - self.height() - 28
        self.move(x, y)

    def set_language_mode(self, mode: str) -> None:
        self._language_mode = mode
        self.update()

    def set_profile_label(self, label: str) -> None:
        self._profile_label = label
        self.update()

    def set_auto_edit_enabled(self, enabled: bool) -> None:
        self._auto_edit_enabled = bool(enabled)
        self.update()

    def set_audio_level(self, rms: float) -> None:
        """Accept raw RMS amplitude and apply dBFS noise-gated fast-rise/slow-fall smoothing."""
        level = rms_to_display_level(rms)
        rate = _METER_RISE if level > self._target_level else _METER_FALL
        self._target_level = max(0.0, min(1.0, self._target_level + (level - self._target_level) * rate))

    def set_state(self, state: str, message: str | None = None) -> None:
        """Update HUD state, show without activating, and manage timers."""
        self._state = state
        self._message = message if message else _STATE_LABELS.get(state, state.capitalize())
        self._hide_timer.stop()

        if state == "idle":
            self._hide_hud()
            return

        if state in ("recording", "warming", "transcribing", "editing"):
            if not self._anim_timer.isActive():
                self._anim_timer.start()
            self._position_bottom_center()
            if not self.isVisible():
                self.show()
        else:
            self._anim_timer.stop()
            self._target_level = 0.0
            self._bars = [0.08] * self._BAR_COUNT
            self._position_bottom_center()
            if not self.isVisible():
                self.show()
            auto_hide_ms = 2400 if state in ("error", "fallback") else 1200
            self._hide_timer.start(auto_hide_ms)

        self.update()

    def _hide_hud(self) -> None:
        self._anim_timer.stop()
        self._target_level = 0.0
        self.hide()

    def _tick_animation(self) -> None:
        self._phase += 0.14
        if self._state == "recording":
            # Shift bars left-to-right feel with gentle center emphasis.
            center = (self._BAR_COUNT - 1) / 2.0
            level = self._target_level
            for i in range(self._BAR_COUNT):
                dist = abs(i - center) / max(1.0, center)
                envelope = 1.0 - 0.55 * dist
                ripple = 0.78 + 0.22 * math.sin(self._phase + i * 0.7)
                desired = max(0.10, min(1.0, level * envelope * ripple + 0.06 * (1.0 - dist)))
                self._bars[i] = self._bars[i] * 0.45 + desired * 0.55
            self._target_level *= 0.88
        else:
            # Crisp traveling pulse wave so transcribing/editing is unmistakably alive.
            for i in range(self._BAR_COUNT):
                phase = self._phase * 1.9 - i * 0.52
                pulse = 0.5 + 0.5 * math.sin(phase)
                self._bars[i] = 0.18 + 0.72 * (pulse ** 1.6)
        self.update()

    def paintEvent(self, event: Any) -> None:  # noqa: N802
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)

        rect = self.rect().adjusted(4, 4, -4, -4)
        radius = rect.height() / 2.0

        # Dark translucent pill with crisp subtle border.
        bg_path = QPainterPath()
        bg_path.addRoundedRect(rect.toRectF(), radius, radius)
        painter.fillPath(bg_path, QColor(18, 20, 28, 232))
        painter.setPen(QPen(QColor(255, 255, 255, 36), 1.0))
        painter.drawPath(bg_path)

        accent = QColor(_STATE_COLORS.get(self._state, "#6366f1"))

        # Status dot.
        dot_x = rect.left() + 18
        dot_y = rect.center().y()
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(accent)
        painter.drawEllipse(int(dot_x - 5), int(dot_y - 5), 10, 10)

        # Mini waveform bars.
        bar_start_x = dot_x + 14
        bar_w = 3
        bar_gap = 2
        max_bar_h = 20
        for i, level in enumerate(self._bars):
            bh = max(3, int(round(level * max_bar_h)))
            bx = int(bar_start_x + i * (bar_w + bar_gap))
            by = int(dot_y - bh / 2)
            bar_color = QColor(accent)
            bar_color.setAlpha(
                210 if self._state in ("recording", "warming", "transcribing", "editing") else 110
            )
            painter.setBrush(bar_color)
            painter.drawRoundedRect(bx, by, bar_w, bh, 1.5, 1.5)

        # Compute right-side badges FIRST so status text never overlaps them.
        badge_font = QFont("Segoe UI", 7, QFont.Weight.DemiBold)
        painter.setFont(badge_font)
        fm = painter.fontMetrics()

        profile_text = self._profile_label
        lang_text = _LANG_LABELS.get(self._language_mode, self._language_mode.upper())
        mode_text = "AI" if self._auto_edit_enabled else "RAW"
        mode_bg = QColor(99, 102, 241, 75) if self._auto_edit_enabled else QColor(71, 85, 105, 180)
        mode_fg = QColor(224, 231, 255) if self._auto_edit_enabled else QColor(203, 213, 225)

        right_cursor = rect.right() - 12
        for badge_text, bg_col, fg_col in (
            (profile_text, QColor(42, 46, 62, 220), QColor(196, 204, 224)),
            (lang_text, QColor(accent.red(), accent.green(), accent.blue(), 55), QColor(240, 244, 255)),
            (mode_text, mode_bg, mode_fg),
        ):
            bw = fm.horizontalAdvance(badge_text) + 14
            bh = 22
            bx = right_cursor - bw
            by = int(rect.center().y() - bh / 2)
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(bg_col)
            painter.drawRoundedRect(bx, by, bw, bh, 10, 10)
            painter.setPen(fg_col)
            painter.drawText(bx, by, bw, bh, Qt.AlignmentFlag.AlignCenter, badge_text)
            right_cursor = bx - 6

        # State label occupies the exact remaining space between waveform bars and badges.
        text_x = int(bar_start_x + self._BAR_COUNT * (bar_w + bar_gap) + 10)
        available_w = max(60, int(right_cursor - text_x - 4))
        painter.setPen(QColor(244, 245, 248))
        font = QFont("Segoe UI", 9, QFont.Weight.DemiBold)
        painter.setFont(font)
        label_fm = painter.fontMetrics()
        elided = label_fm.elidedText(self._message, Qt.TextElideMode.ElideRight, available_w)
        painter.drawText(
            text_x,
            rect.top(),
            available_w,
            rect.height(),
            Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft,
            elided,
        )

        painter.end()
