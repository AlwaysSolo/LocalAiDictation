"""Per-user Windows Startup registry toggle (HKCU\\...\\Run, no admin needed)."""

from __future__ import annotations

import logging
import sys
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

RUN_KEY_PATH = r"Software\Microsoft\Windows\CurrentVersion\Run"
APP_VALUE_NAME = "LocalFlow"


def get_repo_root() -> Path:
    """Return the LocalFlow repository root directory."""
    return Path(__file__).resolve().parents[2]


def build_startup_command(repo_root: Path | None = None) -> str:
    """Build the command registered under ``HKCU\\...\\Run`` using ``pythonw.exe``."""
    root = repo_root if repo_root is not None else get_repo_root()
    pythonw = root / ".venv" / "Scripts" / "pythonw.exe"
    if not pythonw.is_file():
        exe = Path(sys.executable)
        candidate = exe.with_name("pythonw.exe")
        pythonw = candidate if candidate.is_file() else exe
    return f'"{pythonw}" -m src.ui.app'


def _import_winreg() -> Any | None:
    if sys.platform != "win32":
        return None
    try:
        import winreg

        return winreg
    except Exception:
        return None


def get_startup_command(*, winreg_module: Any | None = None, value_name: str = APP_VALUE_NAME) -> str | None:
    """Read the currently registered startup command, or ``None`` if absent."""
    wr = winreg_module if winreg_module is not None else _import_winreg()
    if wr is None:
        return None
    try:
        with wr.OpenKey(wr.HKEY_CURRENT_USER, RUN_KEY_PATH, 0, wr.KEY_READ) as key:
            value, _reg_type = wr.QueryValueEx(key, value_name)
            return str(value) if value else None
    except FileNotFoundError:
        return None
    except OSError as exc:
        logger.debug("Unable to read startup registry value '%s': %s", value_name, exc)
        return None


def is_startup_enabled(*, winreg_module: Any | None = None, value_name: str = APP_VALUE_NAME) -> bool:
    """Return True if LocalFlow is currently registered to launch at Windows sign-in."""
    return bool(get_startup_command(winreg_module=winreg_module, value_name=value_name))


def set_startup_enabled(
    enabled: bool,
    *,
    repo_root: Path | None = None,
    winreg_module: Any | None = None,
    value_name: str = APP_VALUE_NAME,
) -> bool:
    """Enable or disable per-user Windows Startup launch; returns True on success."""
    wr = winreg_module if winreg_module is not None else _import_winreg()
    if wr is None:
        logger.warning("Windows registry unavailable; cannot update startup setting.")
        return False
    try:
        with wr.OpenKey(wr.HKEY_CURRENT_USER, RUN_KEY_PATH, 0, wr.KEY_SET_VALUE) as key:
            if enabled:
                cmd = build_startup_command(repo_root)
                wr.SetValueEx(key, value_name, 0, wr.REG_SZ, cmd)
            else:
                try:
                    wr.DeleteValue(key, value_name)
                except FileNotFoundError:
                    pass
        return True
    except OSError as exc:
        logger.warning("Failed to update Windows startup entry '%s': %s", value_name, exc)
        return False
