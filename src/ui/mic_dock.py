"""Hover-to-expand, non-focus-stealing floating mic button for mouse Hold-to-Talk.

Docks as a tiny translucent handle flush against the right screen edge. Hovering
with the mouse smoothly pops it open into a Hold-to-Talk button; pressing and
holding records speech, and releasing transcribes and pastes into whatever app
is focused without ever stealing keyboard focus.
"""

from __future__ import annotations

import ctypes
import math
import sys
from typing import Any

from PySide6.QtCore import QEasingCurve, QRectF, Qt, QTimer, QVariantAnimation, Signal
from PySide6.QtGui import QColor, QFont, QGuiApplication, QPainter, QPainterPath, QPen
from PySide6.QtWidgets import QWidget

from src.ui.hud import apply_no_activate_style, rms_to_display_level

WM_MOUSEACTIVATE = 0x0021
MA_NOACTIVATE = 3

COLLAPSED_W = 20
COLLAPSED_H = 62
EXPANDED_W = 172
EXPANDED_H = 56
_COLLAPSE_DELAY_MS = 380
_ANIM_DURATION_MS = 140

_DOCK_COLORS: dict[str, str] = {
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

_DOCK_LABELS: dict[str, str] = {
    "idle": "Hold to Talk",
    "recording": "Release to Send",
    "warming": "Loading…",
    "transcribing": "Transcribing…",
    "editing": "Editing…",
    "done": "Pasted",
    "fallback": "Pasted (raw)",
    "skipped": "Cancelled",
    "error": "Error",
}


class _MSG(ctypes.Structure):
    """Minimal Win32 MSG header for reading ``WM_MOUSEACTIVATE`` safely."""

    _fields_ = [
        ("hwnd", ctypes.c_void_p),
        ("message", ctypes.c_uint32),
        ("wParam", ctypes.c_size_t),
        ("lParam", ctypes.c_ssize_t),
    ]


class FloatingMicDock(QWidget):
    """Always-on-top edge handle that expands on hover for mouse Push-to-Talk."""

    hold_started = Signal()
    hold_released = Signal()

    def __init__(self) -> None:
        super().__init__(None)
        self.setWindowTitle("LocalFlow Mic Button")
        self.setWindowFlags(
            Qt.WindowType.FramelessWindowHint
            | Qt.WindowType.WindowStaysOnTopHint
            | Qt.WindowType.Tool
            | Qt.WindowType.WindowDoesNotAcceptFocus
        )
        self.setAttribute(Qt.WidgetAttribute.WA_ShowWithoutActivating, True)
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)
        self.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setMouseTracking(True)

        self._state = "idle"
        self._label_override: str | None = None
        self._expand_progress = 0.0  # 0.0 collapsed -> 1.0 expanded
        self._expanded_target = False
        self._pressed = False
        self._hovered = False
        self._target_level = 0.0
        self._pulse_phase = 0.0
        self._drag_origin_y: int | None = None
        self._drag_start_cy: int = 0
        self._anchor_ratio_y = 0.68
        self._anchor_cy: int | None = None

        self._anim = QVariantAnimation(self)
        self._anim.setDuration(_ANIM_DURATION_MS)
        self._anim.setEasingCurve(QEasingCurve.Type.OutCubic)
        self._anim.valueChanged.connect(self._on_anim_value)

        self._collapse_timer = QTimer(self)
        self._collapse_timer.setSingleShot(True)
        self._collapse_timer.setInterval(_COLLAPSE_DELAY_MS)
        self._collapse_timer.timeout.connect(self._maybe_collapse)

        self._reset_timer = QTimer(self)
        self._reset_timer.setSingleShot(True)
        self._reset_timer.timeout.connect(self._return_to_idle)

        self._pulse_timer = QTimer(self)
        self._pulse_timer.setInterval(25)
        self._pulse_timer.timeout.connect(self._tick_pulse)

        self._apply_geometry()

    @property
    def is_expanded(self) -> bool:
        return self._expanded_target

    @property
    def is_holding(self) -> bool:
        return self._pressed

    def _screen_geometry(self) -> tuple[int, int, int, int]:
        screen = QGuiApplication.primaryScreen()
        if screen is None:
            return (0, 0, 1280, 720)
        geo = screen.availableGeometry()
        return (geo.x(), geo.y(), geo.width(), geo.height())

    def _ensure_anchor_cy(self) -> int:
        _gx, gy, _gw, gh = self._screen_geometry()
        if self._anchor_cy is None:
            self._anchor_cy = gy + int(round(gh * self._anchor_ratio_y))
        margin = max(COLLAPSED_H, EXPANDED_H) // 2 + 12
        self._anchor_cy = max(gy + margin, min(gy + gh - margin, self._anchor_cy))
        return self._anchor_cy

    def _apply_geometry(self) -> None:
        gx, _gy, gw, _gh = self._screen_geometry()
        cy = self._ensure_anchor_cy()
        t = max(0.0, min(1.0, self._expand_progress))
        w = int(round(COLLAPSED_W + (EXPANDED_W - COLLAPSED_W) * t))
        h = int(round(COLLAPSED_H + (EXPANDED_H - COLLAPSED_H) * t))
        x = gx + gw - w
        y = cy - h // 2
        self.setGeometry(x, y, w, h)
        self.update()

    def _on_anim_value(self, value: Any) -> None:
        try:
            self._expand_progress = float(value)
        except (TypeError, ValueError):
            return
        self._apply_geometry()

    def _set_expanded(self, expanded: bool, *, animate: bool = True) -> None:
        self._expanded_target = bool(expanded)
        target = 1.0 if expanded else 0.0
        self._anim.stop()
        if not animate or abs(self._expand_progress - target) < 0.01:
            self._expand_progress = target
            self._apply_geometry()
            return
        self._anim.setStartValue(self._expand_progress)
        self._anim.setEndValue(target)
        self._anim.start()

    def _maybe_collapse(self) -> None:
        if self._hovered or self._pressed or self._state != "idle":
            return
        self._set_expanded(False)

    def _return_to_idle(self) -> None:
        self._state = "idle"
        self._label_override = None
        self._pulse_timer.stop()
        self._target_level = 0.0
        if not self._hovered and not self._pressed:
            self._collapse_timer.start()
        self.update()

    def _tick_pulse(self) -> None:
        self._pulse_phase += 0.16
        if self._state == "recording":
            self._target_level *= 0.88
        self.update()

    def showEvent(self, event: Any) -> None:  # noqa: N802
        super().showEvent(event)
        try:
            apply_no_activate_style(int(self.winId()))
        except Exception:
            pass
        self._apply_geometry()

    def nativeEvent(self, event_type: Any, message: Any) -> tuple[bool, int]:  # noqa: N802
        # Return MA_NOACTIVATE on Windows so mouse press/hold NEVER steals keyboard focus.
        if sys.platform == "win32" and message is not None:
            try:
                raw_type = bytes(event_type) if not isinstance(event_type, bytes) else event_type
                if raw_type == b"windows_generic_MSG":
                    msg = ctypes.cast(int(message), ctypes.POINTER(_MSG)).contents
                    if msg.message == WM_MOUSEACTIVATE:
                        return True, MA_NOACTIVATE
            except Exception:
                pass
        return super().nativeEvent(event_type, message)

    def enterEvent(self, event: Any) -> None:  # noqa: N802
        self._hovered = True
        self._collapse_timer.stop()
        self._set_expanded(True)
        super().enterEvent(event)

    def leaveEvent(self, event: Any) -> None:  # noqa: N802
        self._hovered = False
        if not self._pressed and self._state == "idle":
            self._collapse_timer.start()
        super().leaveEvent(event)

    def mousePressEvent(self, event: Any) -> None:  # noqa: N802
        if event.button() == Qt.MouseButton.RightButton:
            self._drag_origin_y = int(round(event.globalPosition().y()))
            self._drag_start_cy = self._ensure_anchor_cy()
            event.accept()
            return
        if event.button() == Qt.MouseButton.LeftButton:
            self._collapse_timer.stop()
            if not self._expanded_target:
                self._set_expanded(True)
            if self._state in ("warming", "transcribing", "editing"):
                event.accept()
                return
            if not self._pressed:
                self._pressed = True
                self._state = "recording"
                self._label_override = None
                self._reset_timer.stop()
                if not self._pulse_timer.isActive():
                    self._pulse_timer.start()
                self.hold_started.emit()
                self.update()
            event.accept()
            return
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event: Any) -> None:  # noqa: N802
        if self._drag_origin_y is not None and (event.buttons() & Qt.MouseButton.RightButton):
            delta = int(round(event.globalPosition().y())) - self._drag_origin_y
            self._anchor_cy = self._drag_start_cy + delta
            self._apply_geometry()
            event.accept()
            return
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event: Any) -> None:  # noqa: N802
        if event.button() == Qt.MouseButton.RightButton:
            self._drag_origin_y = None
            event.accept()
            return
        if event.button() == Qt.MouseButton.LeftButton and self._pressed:
            self._pressed = False
            self.hold_released.emit()
            if not self._hovered and self._state == "idle":
                self._collapse_timer.start()
            self.update()
            event.accept()
            return
        super().mouseReleaseEvent(event)

    def reset_hold(self) -> None:
        """Clear any stuck mouse-hold state (e.g. if cancelled via Escape or mic error)."""
        self._pressed = False
        self._pulse_timer.stop()
        self._target_level = 0.0
        self._state = "idle"
        self._label_override = None
        if not self._hovered:
            self._collapse_timer.start()
        self.update()

    def set_audio_level(self, rms: float) -> None:
        level = rms_to_display_level(rms)
        rate = 0.55 if level > self._target_level else 0.18
        self._target_level = max(0.0, min(1.0, self._target_level + (level - self._target_level) * rate))

    def set_state(self, state: str, message: str | None = None) -> None:
        """Mirror pipeline state so the popped-open button gives clear live feedback."""
        self._state = state
        self._label_override = message
        self._reset_timer.stop()

        if state == "idle":
            self._pressed = False
            self._pulse_timer.stop()
            self._target_level = 0.0
            if not self._hovered:
                self._collapse_timer.start()
        elif state in ("recording", "warming", "transcribing", "editing"):
            self._collapse_timer.stop()
            if not self._pulse_timer.isActive():
                self._pulse_timer.start()
            if state == "recording":
                self._set_expanded(True)
        else:
            # Brief completion/cancel/error flash before returning to idle edge handle.
            self._pressed = False
            self._pulse_timer.stop()
            self._target_level = 0.0
            delay_ms = 2000 if state in ("error", "fallback") else 1100
            self._reset_timer.start(delay_ms)

        self.update()

    def paintEvent(self, event: Any) -> None:  # noqa: N802
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)

        w = float(self.width())
        h = float(self.height())
        accent = QColor(_DOCK_COLORS.get(self._state, "#6366f1"))
        t = self._expand_progress

        # Flush-right rounded tab/pill (flat on right edge so it hugs the monitor edge cleanly).
        radius = h / 2.0 if t > 0.35 else 10.0
        bg_rect = QRectF(1.0, 2.0, w + radius, h - 4.0)
        bg_path = QPainterPath()
        bg_path.addRoundedRect(bg_rect, radius, radius)

        bg_alpha = 185 if t < 0.1 else 236
        painter.fillPath(bg_path, QColor(18, 20, 28, bg_alpha))
        border_col = QColor(accent.red(), accent.green(), accent.blue(), 150 if self._state == "recording" else 70)
        painter.setPen(QPen(border_col, 1.25))
        painter.drawPath(bg_path)

        if t < 0.25:
            # Collapsed slim edge tab: subtle accent bar + center dot.
            bar_col = QColor(accent)
            bar_col.setAlpha(210)
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(bar_col)
            painter.drawRoundedRect(QRectF(7.0, h * 0.26, 4.0, h * 0.48), 2.0, 2.0)
            painter.end()
            return

        # Expanded Hold-to-Talk button content.
        painter.setOpacity(min(1.0, (t - 0.25) / 0.55))
        cy = h / 2.0
        btn_r = 18.0
        cx = 28.0

        # Live pulsing halo while recording or processing.
        if self._state in ("recording", "warming", "transcribing", "editing"):
            pulse = 0.5 + 0.5 * math.sin(self._pulse_phase * (1.8 if self._state == "recording" else 1.3))
            extra = (self._target_level * 6.0 if self._state == "recording" else 3.0) + pulse * 3.0
            halo = QColor(accent)
            halo.setAlpha(int(65 + 65 * pulse))
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(halo)
            painter.drawEllipse(QRectF(cx - btn_r - extra, cy - btn_r - extra, (btn_r + extra) * 2, (btn_r + extra) * 2))

        # Circular mic button.
        circle_fill = QColor(accent) if self._state == "recording" else QColor(accent.red(), accent.green(), accent.blue(), 58)
        painter.setPen(QPen(accent, 1.6))
        painter.setBrush(circle_fill)
        painter.drawEllipse(QRectF(cx - btn_r, cy - btn_r, btn_r * 2, btn_r * 2))

        # Crisp vector mic glyph.
        icon_col = QColor(255, 255, 255)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(icon_col)
        painter.drawRoundedRect(QRectF(cx - 3.6, cy - 8.5, 7.2, 11.2), 3.6, 3.6)

        pen = QPen(icon_col, 1.8, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap)
        painter.setPen(pen)
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.drawArc(QRectF(cx - 6.8, cy - 4.2, 13.6, 10.6), 180 * 16, 180 * 16)
        painter.drawLine(int(round(cx)), int(round(cy + 6.4)), int(round(cx)), int(round(cy + 9.4)))
        painter.drawLine(int(round(cx - 3.8)), int(round(cy + 9.4)), int(round(cx + 3.8)), int(round(cy + 9.4)))

        # Action text.
        text_x = 54
        text_w = max(40, int(w) - text_x - 10)
        label = self._label_override or _DOCK_LABELS.get(self._state, "Hold to Talk")
        if self._state == "recording":
            label = "Release to Send"
        painter.setPen(QColor(244, 245, 248))
        font = QFont("Segoe UI", 9, QFont.Weight.DemiBold)
        painter.setFont(font)
        elided = painter.fontMetrics().elidedText(label, Qt.TextElideMode.ElideRight, text_w)
        painter.drawText(
            text_x,
            0,
            text_w,
            int(h),
            Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft,
            elided,
        )
        painter.end()
