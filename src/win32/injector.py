"""Universal Win32 SendInput (Ctrl+V) Unicode/Farsi text injector."""

from __future__ import annotations

import ctypes
import sys
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass

from src.win32.clipboard import ClipboardManager

INPUT_KEYBOARD = 1
KEYEVENTF_EXTENDEDKEY = 0x0001
KEYEVENTF_KEYUP = 0x0002

VK_CONTROL = 0x11
VK_V = 0x56

MODIFIER_VKS: tuple[int, ...] = (
    0xA2,  # VK_LCONTROL
    0xA3,  # VK_RCONTROL
    0xA0,  # VK_LSHIFT
    0xA1,  # VK_RSHIFT
    0xA4,  # VK_LMENU (Left Alt)
    0xA5,  # VK_RMENU (Right Alt)
    0x5B,  # VK_LWIN
    0x5C,  # VK_RWIN
)

EXTENDED_VKS: frozenset[int] = frozenset({0xA3, 0xA5, 0x5B, 0x5C})

ULONG_PTR = ctypes.c_uint64 if ctypes.sizeof(ctypes.c_void_p) == 8 else ctypes.c_uint32


class MOUSEINPUT(ctypes.Structure):
    _fields_ = [
        ("dx", ctypes.c_long),
        ("dy", ctypes.c_long),
        ("mouseData", ctypes.c_uint32),
        ("dwFlags", ctypes.c_uint32),
        ("time", ctypes.c_uint32),
        ("dwExtraInfo", ULONG_PTR),
    ]


class KEYBDINPUT(ctypes.Structure):
    _fields_ = [
        ("wVk", ctypes.c_uint16),
        ("wScan", ctypes.c_uint16),
        ("dwFlags", ctypes.c_uint32),
        ("time", ctypes.c_uint32),
        ("dwExtraInfo", ULONG_PTR),
    ]


class HARDWAREINPUT(ctypes.Structure):
    _fields_ = [
        ("uMsg", ctypes.c_uint32),
        ("wParamL", ctypes.c_uint16),
        ("wParamH", ctypes.c_uint16),
    ]


class _INPUT_UNION(ctypes.Union):
    _fields_ = [
        ("mi", MOUSEINPUT),
        ("ki", KEYBDINPUT),
        ("hi", HARDWAREINPUT),
    ]


class INPUT(ctypes.Structure):
    """64-bit-safe Win32 ``INPUT`` struct (40 bytes on x64 Windows)."""

    _anonymous_ = ("_union",)
    _fields_ = [
        ("type", ctypes.c_uint32),
        ("_union", _INPUT_UNION),
    ]


@dataclass(frozen=True)
class KeyEvent:
    """Logical keyboard event emitted to ``SendInput``."""

    vk: int
    key_up: bool = False
    extended: bool = False


@dataclass(frozen=True)
class InjectorConfig:
    """Timing and safety configuration for clipboard-preserving paste injection."""

    pre_paste_delay_ms: int = 30
    clipboard_restore_delay_ms: int = 200  # Electron-safe default (VS Code, Slack, Discord).
    release_modifiers: bool = True


def _default_get_pressed_modifiers() -> list[int]:
    if sys.platform != "win32":
        return []
    user32 = ctypes.windll.user32
    pressed: list[int] = []
    for vk in MODIFIER_VKS:
        if user32.GetAsyncKeyState(vk) & 0x8000:
            pressed.append(vk)
    return pressed


def _default_send_events(events: Sequence[KeyEvent]) -> int:
    if sys.platform != "win32" or not events:
        return 0
    arr_type = INPUT * len(events)
    inputs = arr_type()
    for idx, evt in enumerate(events):
        flags = 0
        if evt.extended:
            flags |= KEYEVENTF_EXTENDEDKEY
        if evt.key_up:
            flags |= KEYEVENTF_KEYUP
        inputs[idx].type = INPUT_KEYBOARD
        inputs[idx].ki = KEYBDINPUT(
            wVk=evt.vk,
            wScan=0,
            dwFlags=flags,
            time=0,
            dwExtraInfo=0,
        )
    sent = int(ctypes.windll.user32.SendInput(len(events), ctypes.byref(inputs), ctypes.sizeof(INPUT)))
    if sent != len(events):
        raise RuntimeError(f"Win32 SendInput dispatched {sent}/{len(events)} keyboard events.")
    return sent


class TextInjector:
    """Injects arbitrary UTF-8/Farsi text at the active Windows cursor without losing clipboard."""

    def __init__(
        self,
        config: InjectorConfig | None = None,
        *,
        clipboard: ClipboardManager | None = None,
        send_events: Callable[[Sequence[KeyEvent]], int] | None = None,
        get_pressed_modifiers: Callable[[], list[int]] | None = None,
        sleep_fn: Callable[[float], None] = time.sleep,
    ) -> None:
        self.config = config or InjectorConfig()
        self.clipboard = clipboard or ClipboardManager()
        self._send_events = send_events or _default_send_events
        self._get_pressed_modifiers = get_pressed_modifiers or _default_get_pressed_modifiers
        self._sleep = sleep_fn

    def build_paste_events(self) -> list[KeyEvent]:
        """Return KEYUP events for held modifiers (if enabled) followed by Ctrl+V."""
        events: list[KeyEvent] = []
        if self.config.release_modifiers:
            for vk in self._get_pressed_modifiers():
                events.append(KeyEvent(vk=vk, key_up=True, extended=(vk in EXTENDED_VKS)))
        events.extend(
            [
                KeyEvent(vk=VK_CONTROL, key_up=False),
                KeyEvent(vk=VK_V, key_up=False),
                KeyEvent(vk=VK_V, key_up=True),
                KeyEvent(vk=VK_CONTROL, key_up=True),
            ]
        )
        return events

    def inject_text(self, text: str) -> bool:
        """Paste ``text`` into the currently focused window and restore prior clipboard."""
        if not text:
            return False

        snapshot = self.clipboard.backup()
        try:
            self.clipboard.set_excluded_text(text)
            if self.config.pre_paste_delay_ms > 0:
                self._sleep(self.config.pre_paste_delay_ms / 1000.0)
            self._send_events(self.build_paste_events())
            if self.config.clipboard_restore_delay_ms > 0:
                self._sleep(self.config.clipboard_restore_delay_ms / 1000.0)
            return True
        finally:
            self.clipboard.restore(snapshot)
