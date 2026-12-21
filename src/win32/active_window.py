"""Foreground Windows application & tab-title capture (win32gui + win32process + psutil)."""

from __future__ import annotations

import logging
import sys
from collections.abc import Callable
from dataclasses import dataclass

logger = logging.getLogger(__name__)

BROWSER_EXES: frozenset[str] = frozenset(
    {
        "chrome.exe",
        "msedge.exe",
        "brave.exe",
        "firefox.exe",
        "opera.exe",
        "vivaldi.exe",
        "arc.exe",
        "zen.exe",
    }
)


@dataclass(frozen=True)
class ActiveWindowInfo:
    """Snapshot of the active foreground window captured at recording start."""

    hwnd: int = 0
    pid: int = 0
    exe_name: str = ""
    window_title: str = ""
    is_browser: bool = False


def is_browser_exe(exe_name: str) -> bool:
    """Return True when ``exe_name`` corresponds to a supported desktop browser."""
    return exe_name.strip().lower() in BROWSER_EXES


def _default_get_hwnd() -> int:
    import win32gui

    return int(win32gui.GetForegroundWindow() or 0)


def _default_get_title(hwnd: int) -> str:
    import win32gui

    return str(win32gui.GetWindowText(hwnd) or "").strip()


def _default_get_pid(hwnd: int) -> int:
    import win32process

    _tid, pid = win32process.GetWindowThreadProcessId(hwnd)
    return int(pid or 0)


def _default_get_exe_name(pid: int) -> str:
    import psutil

    return str(psutil.Process(pid).name() or "").strip()


def capture_active_window(
    *,
    get_hwnd: Callable[[], int] | None = None,
    get_title: Callable[[int], str] | None = None,
    get_pid: Callable[[int], int] | None = None,
    get_exe_name: Callable[[int], str] | None = None,
) -> ActiveWindowInfo:
    """Capture active window metadata safely; never raises into the dictation pipeline."""
    if sys.platform != "win32" and get_hwnd is None:
        return ActiveWindowInfo()

    hwnd_fn = get_hwnd or _default_get_hwnd
    title_fn = get_title or _default_get_title
    pid_fn = get_pid or _default_get_pid
    exe_fn = get_exe_name or _default_get_exe_name

    try:
        hwnd = int(hwnd_fn() or 0)
    except Exception as exc:
        logger.debug("Failed to read foreground HWND: %s", exc)
        return ActiveWindowInfo()

    if hwnd <= 0:
        return ActiveWindowInfo()

    title = ""
    try:
        title = str(title_fn(hwnd) or "").strip()
    except Exception as exc:
        logger.debug("Failed to read window title for hwnd=%s: %s", hwnd, exc)

    pid = 0
    try:
        pid = int(pid_fn(hwnd) or 0)
    except Exception as exc:
        logger.debug("Failed to read PID for hwnd=%s: %s", hwnd, exc)

    exe_name = ""
    if pid > 0:
        try:
            exe_name = str(exe_fn(pid) or "").strip()
        except Exception as exc:
            logger.debug("Failed to read process name for pid=%s: %s", pid, exc)

    return ActiveWindowInfo(
        hwnd=hwnd,
        pid=pid,
        exe_name=exe_name,
        window_title=title,
        is_browser=is_browser_exe(exe_name),
    )
