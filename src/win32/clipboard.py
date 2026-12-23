"""Clipboard-preserving UTF-16 writer with Windows 11 Win+V history exclusion flags."""

from __future__ import annotations

import logging
import struct
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Protocol

logger = logging.getLogger(__name__)

CLIPBOARD_EXCLUDE_MONITOR = "ExcludeClipboardContentFromMonitorProcessing"
CLIPBOARD_INCLUDE_HISTORY = "CanIncludeInClipboardHistory"
DWORD_ZERO = struct.pack("<I", 0)

CF_TEXT = 1
CF_UNICODETEXT = 13


@dataclass(frozen=True)
class ClipboardSnapshot:
    """Captured clipboard payload safe to restore after temporary text injection."""

    formats: dict[int, bytes] = field(default_factory=dict)
    was_empty: bool = False
    had_unsupported_formats: bool = False


class ClipboardBackend(Protocol):
    """Abstract Win32 clipboard operations for deterministic offline unit testing."""

    def open(self) -> None: ...
    def close(self) -> None: ...
    def empty(self) -> None: ...
    def enum_formats(self) -> list[int]: ...
    def get_data(self, fmt: int) -> bytes | str | None: ...
    def set_data(self, fmt: int, data: bytes | str) -> None: ...
    def register_format(self, name: str) -> int: ...


class Win32ClipboardBackend:
    """Real ``pywin32`` clipboard backend backed by ``win32clipboard``."""

    def __init__(self) -> None:
        import win32clipboard

        self._cb = win32clipboard

    def open(self) -> None:
        self._cb.OpenClipboard()

    def close(self) -> None:
        self._cb.CloseClipboard()

    def empty(self) -> None:
        self._cb.EmptyClipboard()

    def enum_formats(self) -> list[int]:
        formats: list[int] = []
        fmt = 0
        while True:
            fmt = self._cb.EnumClipboardFormats(fmt)
            if fmt == 0:
                break
            formats.append(fmt)
        return formats

    def get_data(self, fmt: int) -> bytes | str | None:
        if not self._cb.IsClipboardFormatAvailable(fmt):
            return None
        return self._cb.GetClipboardData(fmt)

    def set_data(self, fmt: int, data: bytes | str) -> None:
        self._cb.SetClipboardData(fmt, data)

    def register_format(self, name: str) -> int:
        return int(self._cb.RegisterClipboardFormat(name))


class ClipboardManager:
    """Safely backs up, temporarily replaces (excluded from Win+V), and restores clipboard."""

    _SAFE_STD_FORMATS: tuple[int, ...] = (CF_UNICODETEXT, CF_TEXT)
    _SAFE_REGISTERED_NAMES: tuple[str, ...] = ("HTML Format", "Rich Text Format")

    def __init__(
        self,
        backend: ClipboardBackend | None = None,
        *,
        open_retries: int = 12,
        retry_delay_s: float = 0.01,
        sleep_fn: Callable[[float], None] = time.sleep,
    ) -> None:
        self._backend = backend
        self._open_retries = max(1, open_retries)
        self._retry_delay_s = max(0.0, retry_delay_s)
        self._sleep = sleep_fn
        self._registered_cache: dict[str, int] = {}

    def _get_backend(self) -> ClipboardBackend:
        if self._backend is None:
            self._backend = Win32ClipboardBackend()
        return self._backend

    def _register(self, backend: ClipboardBackend, name: str) -> int:
        if name not in self._registered_cache:
            self._registered_cache[name] = backend.register_format(name)
        return self._registered_cache[name]

    def _open_with_retry(self, backend: ClipboardBackend) -> None:
        last_exc: Exception | None = None
        for attempt in range(self._open_retries):
            try:
                backend.open()
                return
            except Exception as exc:
                last_exc = exc
                if attempt + 1 < self._open_retries and self._retry_delay_s > 0:
                    self._sleep(self._retry_delay_s)
        raise RuntimeError(f"Failed to open Windows clipboard after {self._open_retries} tries: {last_exc}")

    def backup(self) -> ClipboardSnapshot:
        """Snapshot safe text/rich formats from the clipboard without mutating it."""
        backend = self._get_backend()
        safe_formats = set(self._SAFE_STD_FORMATS)
        for name in self._SAFE_REGISTERED_NAMES:
            try:
                safe_formats.add(self._register(backend, name))
            except Exception:
                continue

        self._open_with_retry(backend)
        try:
            present = backend.enum_formats()
            if not present:
                return ClipboardSnapshot(formats={}, was_empty=True, had_unsupported_formats=False)

            saved: dict[int, bytes] = {}
            had_unsupported = False
            for fmt in present:
                if fmt not in safe_formats:
                    had_unsupported = True
                    continue
                try:
                    data = backend.get_data(fmt)
                except Exception:
                    had_unsupported = True
                    continue
                if isinstance(data, str):
                    saved[fmt] = (data + "\0").encode("utf-16-le") if fmt == CF_UNICODETEXT else data.encode("mbcs", errors="replace")
                elif isinstance(data, (bytes, bytearray)):
                    saved[fmt] = bytes(data)
            return ClipboardSnapshot(
                formats=saved,
                was_empty=False,
                had_unsupported_formats=had_unsupported,
            )
        finally:
            try:
                backend.close()
            except Exception:
                pass

    def set_excluded_text(self, text: str) -> None:
        """Write Unicode text while marking it excluded from Win+V clipboard history & cloud sync."""
        backend = self._get_backend()
        exclude_monitor_fmt = self._register(backend, CLIPBOARD_EXCLUDE_MONITOR)
        include_history_fmt = self._register(backend, CLIPBOARD_INCLUDE_HISTORY)

        self._open_with_retry(backend)
        try:
            backend.empty()
            backend.set_data(CF_UNICODETEXT, text)
            backend.set_data(exclude_monitor_fmt, DWORD_ZERO)
            backend.set_data(include_history_fmt, DWORD_ZERO)
        finally:
            try:
                backend.close()
            except Exception:
                pass

    def read_text(self) -> str | None:
        """Read current ``CF_UNICODETEXT`` safely without mutating the clipboard."""
        backend = self._get_backend()
        self._open_with_retry(backend)
        try:
            data = backend.get_data(CF_UNICODETEXT)
        except Exception:
            return None
        finally:
            try:
                backend.close()
            except Exception:
                pass
        if isinstance(data, str):
            return data
        if isinstance(data, (bytes, bytearray)):
            return bytes(data).decode("utf-16-le", errors="replace").rstrip("\0")
        return None

    def restore(
        self,
        snapshot: ClipboardSnapshot,
        *,
        expected_text: str | None = None,
    ) -> bool:
        """Restore previously snapshotted clipboard contents safely.

        When ``expected_text`` is provided, checks that the clipboard still holds
        that exact temporary string so a manual user copy made during the
        restore delay is never overwritten. Returns True if restored.
        """
        if snapshot.had_unsupported_formats and not snapshot.formats:
            # Avoid wiping non-text clipboard items (e.g. images/files) we could not clone.
            logger.debug("Skipping empty overwrite because original clipboard had non-text formats.")
            return False

        backend = self._get_backend()
        self._open_with_retry(backend)
        try:
            if expected_text is not None:
                try:
                    current = backend.get_data(CF_UNICODETEXT)
                except Exception:
                    current = None
                if isinstance(current, (bytes, bytearray)):
                    current = bytes(current).decode("utf-16-le", errors="replace").rstrip("\0")
                if isinstance(current, str) and current != expected_text:
                    logger.debug("Skipping clipboard restore because user copied new content.")
                    return False

            backend.empty()
            if snapshot.was_empty:
                return True
            for fmt, raw in snapshot.formats.items():
                try:
                    if fmt == CF_UNICODETEXT:
                        decoded = raw.decode("utf-16-le", errors="replace").rstrip("\0")
                        backend.set_data(fmt, decoded)
                    else:
                        backend.set_data(fmt, raw)
                except Exception as exc:
                    logger.warning("Failed to restore clipboard format %s: %s", fmt, exc)
            return True
        finally:
            try:
                backend.close()
            except Exception:
                pass
