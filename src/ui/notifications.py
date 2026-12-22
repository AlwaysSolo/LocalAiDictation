"""Throttled, non-blocking error and status notification dispatcher for LocalFlow."""

from __future__ import annotations

import logging
import threading
import time
from collections.abc import Callable
from typing import Literal

logger = logging.getLogger(__name__)

Severity = Literal["info", "warning", "error"]
ToastEmitter = Callable[[str, str, Severity], None]
HudEmitter = Callable[[str, str], None]

DEFAULT_COOLDOWN_SECONDS = 30.0


class NotificationManager:
    """Rate-limits repeated tray/HUD alerts so transient failures never spam the user."""

    def __init__(
        self,
        *,
        emit_toast: ToastEmitter | None = None,
        emit_hud: HudEmitter | None = None,
        cooldown_s: float = DEFAULT_COOLDOWN_SECONDS,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._emit_toast = emit_toast
        self._emit_hud = emit_hud
        self._cooldown_s = max(0.0, float(cooldown_s))
        self._clock = clock
        self._lock = threading.Lock()
        self._last_sent: dict[str, float] = {}

    def _should_emit(self, category: str) -> bool:
        now = self._clock()
        with self._lock:
            prev = self._last_sent.get(category)
            if prev is not None and (now - prev) < self._cooldown_s:
                return False
            self._last_sent[category] = now
            return True

    def reset(self, category: str | None = None) -> None:
        with self._lock:
            if category is None:
                self._last_sent.clear()
            else:
                self._last_sent.pop(category, None)

    def notify(
        self,
        category: str,
        title: str,
        body: str,
        *,
        severity: Severity = "warning",
        hud_state: str | None = None,
        hud_label: str | None = None,
        force: bool = False,
    ) -> bool:
        """Emit a non-blocking toast (and optional HUD pill update) if not throttled."""
        if not force and not self._should_emit(category):
            logger.debug("Throttled duplicate notification [%s]: %s", category, body)
            return False

        if hud_state and self._emit_hud is not None:
            try:
                self._emit_hud(hud_state, hud_label or title)
            except Exception:
                pass

        if self._emit_toast is not None:
            try:
                self._emit_toast(title, body, severity)
            except Exception:
                pass
        return True

    def notify_ollama_offline(self, reason: str = "") -> bool:
        detail = f" ({reason})" if reason else ""
        return self.notify(
            "ollama_offline",
            "LocalFlow — Ollama Offline",
            f"Auto-Edit fell back to raw text because Ollama is unreachable{detail}.",
            severity="warning",
            hud_state="fallback",
            hud_label="Pasted (raw)",
        )

    def notify_mic_error(self, detail: str) -> bool:
        return self.notify(
            "mic_error",
            "LocalFlow — Microphone Error",
            f"Check that your microphone is plugged in and not muted: {detail}",
            severity="error",
            hud_state="error",
            hud_label="Mic error",
        )

    def notify_cuda_fallback(self, detail: str) -> bool:
        return self.notify(
            "cuda_fallback",
            "LocalFlow — GPU Fallback",
            f"Switched Whisper to CPU mode because CUDA failed: {detail}",
            severity="warning",
        )

    def notify_hotkey_error(self, detail: str) -> bool:
        return self.notify(
            "hotkey_error",
            "LocalFlow — Hotkey Error",
            f"Could not register global hotkey: {detail}",
            severity="error",
            hud_state="error",
            hud_label="Hotkey error",
        )

    def notify_meeting_paused(self) -> bool:
        return self.notify(
            "meeting_paused",
            "LocalFlow — Dictation Paused",
            "Global dictation is paused while Meeting Notetaker is recording or processing.",
            severity="info",
            hud_state="skipped",
            hud_label="Paused (meeting)",
        )
