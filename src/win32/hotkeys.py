"""Deduplicated global hotkey state machine (Push-to-Talk & Toggle) via pynput."""

from __future__ import annotations

import logging
import threading
from collections.abc import Callable
from typing import Any, Literal

logger = logging.getLogger(__name__)

HotkeyMode = Literal["push_to_talk", "toggle"]
DEFAULT_HOTKEY = "right_ctrl"

_ALIASES: dict[str, str] = {
    "rctrl": "right_ctrl",
    "ctrl_r": "right_ctrl",
    "control_r": "right_ctrl",
    "rightctrl": "right_ctrl",
    "right_control": "right_ctrl",
    "lctrl": "left_ctrl",
    "ctrl_l": "left_ctrl",
    "control_l": "left_ctrl",
    "leftctrl": "left_ctrl",
    "left_control": "left_ctrl",
    "control": "ctrl",
    "ralt": "right_alt",
    "alt_r": "right_alt",
    "alt_gr": "right_alt",
    "rightalt": "right_alt",
    "lalt": "left_alt",
    "alt_l": "left_alt",
    "leftalt": "left_alt",
    "rshift": "right_shift",
    "shift_r": "right_shift",
    "lshift": "left_shift",
    "shift_l": "left_shift",
    "win": "cmd",
    "super": "cmd",
    "lwin": "left_cmd",
    "cmd_l": "left_cmd",
    "rwin": "right_cmd",
    "cmd_r": "right_cmd",
    "esc": "escape",
    "return": "enter",
}

_GENERIC_GROUPS: dict[str, frozenset[str]] = {
    "ctrl": frozenset({"left_ctrl", "right_ctrl", "ctrl"}),
    "alt": frozenset({"left_alt", "right_alt", "alt"}),
    "shift": frozenset({"left_shift", "right_shift", "shift"}),
    # On Windows, pynput emits Key.shift (VK_LSHIFT=160) and Key.cmd (VK_LWIN=91)
    # without separate *_l members, so left_shift / left_cmd must accept them.
    "left_shift": frozenset({"left_shift", "shift"}),
    "cmd": frozenset({"left_cmd", "right_cmd", "cmd"}),
    "left_cmd": frozenset({"left_cmd", "cmd"}),
}


def normalize_key_name(key: Any) -> str:
    """Normalize a string alias or ``pynput`` key object into a canonical key name."""
    if isinstance(key, str):
        token = key.strip().lower().replace("-", "_").replace(" ", "_")
        return _ALIASES.get(token, token)

    # pynput Key enum (has .name) or KeyCode (has .char / .vk).
    name = getattr(key, "name", None)
    if isinstance(name, str) and name:
        return _ALIASES.get(name.lower(), name.lower())

    char = getattr(key, "char", None)
    if isinstance(char, str) and char:
        # Handle Ctrl+<letter> control chars (e.g., '\x01'..'\x1a').
        if len(char) == 1 and 1 <= ord(char) <= 26:
            return chr(ord(char) + 96)
        return _ALIASES.get(char.lower(), char.lower())

    vk = getattr(key, "vk", None)
    if isinstance(vk, int):
        if vk == 0x20:
            return "space"
        if 0x41 <= vk <= 0x5A:
            return chr(vk).lower()
        if 0x30 <= vk <= 0x39:
            return chr(vk)
        if 0x70 <= vk <= 0x87:
            return f"f{vk - 0x6F}"
        return f"vk_{vk}"

    return str(key).strip().lower()


def parse_hotkey(spec: str) -> frozenset[str]:
    """Parse a hotkey specification like ``'right_ctrl'`` or ``'ctrl+alt+space'``."""
    parts = [normalize_key_name(p) for p in spec.split("+") if p.strip()]
    if not parts:
        raise ValueError(f"Invalid empty hotkey specification: {spec!r}")
    return frozenset(parts)


def _combo_satisfied(required: frozenset[str], pressed: set[str]) -> bool:
    for token in required:
        accepted = _GENERIC_GROUPS.get(token)
        if accepted is not None:
            if not (pressed & accepted):
                return False
        elif token not in pressed:
            return False
    return True


def _token_matches_key(required: frozenset[str], key_name: str) -> bool:
    for token in required:
        accepted = _GENERIC_GROUPS.get(token)
        if accepted is not None:
            if key_name in accepted:
                return True
        elif key_name == token:
            return True
    return False


class HotkeyStateMachine:
    """Thread-safe PTT/Toggle state machine that deduplicates Windows OS key-repeat events."""

    def __init__(
        self,
        hotkey: str = DEFAULT_HOTKEY,
        mode: HotkeyMode = "push_to_talk",
        *,
        on_start: Callable[[], None] | None = None,
        on_stop: Callable[[], None] | None = None,
        on_cancel: Callable[[], None] | None = None,
    ) -> None:
        self._lock = threading.Lock()
        self._required = parse_hotkey(hotkey)
        self._hotkey_spec = hotkey
        self._mode: HotkeyMode = mode
        self._on_start = on_start
        self._on_stop = on_stop
        self._on_cancel = on_cancel
        self._pressed: set[str] = set()
        self._combo_held = False
        self._is_active = False

    @property
    def hotkey(self) -> str:
        with self._lock:
            return self._hotkey_spec

    @property
    def mode(self) -> HotkeyMode:
        with self._lock:
            return self._mode

    @property
    def is_active(self) -> bool:
        with self._lock:
            return self._is_active

    def set_mode(self, mode: HotkeyMode) -> None:
        """Switch between ``push_to_talk`` and ``toggle`` cleanly without stuck state."""
        if mode not in ("push_to_talk", "toggle"):
            raise ValueError(f"Unsupported hotkey mode: {mode!r}")
        callback: Callable[[], None] | None = None
        with self._lock:
            if self._mode == mode:
                return
            self._mode = mode
            self._combo_held = False
            if self._is_active:
                self._is_active = False
                callback = self._on_stop
        if callback is not None:
            callback()

    def set_hotkey(self, spec: str) -> None:
        """Rebind the trigger key/combo cleanly."""
        parsed = parse_hotkey(spec)
        with self._lock:
            self._hotkey_spec = spec
            self._required = parsed
            self._pressed.clear()
            self._combo_held = False

    def force_idle(self) -> None:
        """Reset active recording state (e.g., when mic stops externally or on error)."""
        with self._lock:
            self._is_active = False

    def handle_press(self, key: Any) -> str | None:
        """Process a key press event; returns ``'start'``, ``'stop'``, ``'cancel'``, or ``None``."""
        key_name = normalize_key_name(key)
        action: str | None = None
        callback: Callable[[], None] | None = None

        with self._lock:
            # Escape cancels only while a dictation is active and only if Escape isn't the hotkey.
            if (
                key_name == "escape"
                and self._is_active
                and not _token_matches_key(self._required, "escape")
                and self._on_cancel is not None
            ):
                self._pressed.add(key_name)
                self._is_active = False
                self._combo_held = False
                action = "cancel"
                callback = self._on_cancel
            elif not _token_matches_key(self._required, key_name):
                self._pressed.add(key_name)
                return None
            else:
                self._pressed.add(key_name)
                combo_now = _combo_satisfied(self._required, self._pressed)
                if not combo_now or self._combo_held:
                    # Deduplicate Windows key-repeat on_press events while held.
                    return None

                self._combo_held = True
                if self._mode == "push_to_talk":
                    if not self._is_active:
                        self._is_active = True
                        action = "start"
                        callback = self._on_start
                else:
                    if self._is_active:
                        self._is_active = False
                        action = "stop"
                        callback = self._on_stop
                    else:
                        self._is_active = True
                        action = "start"
                        callback = self._on_start

        if callback is not None:
            callback()
        return action

    def handle_release(self, key: Any) -> str | None:
        """Process a key release event; returns ``'stop'`` in PTT mode when released."""
        key_name = normalize_key_name(key)
        action: str | None = None
        callback: Callable[[], None] | None = None

        with self._lock:
            self._pressed.discard(key_name)
            combo_now = _combo_satisfied(self._required, self._pressed)
            if self._combo_held and not combo_now:
                self._combo_held = False
                if self._mode == "push_to_talk" and self._is_active:
                    self._is_active = False
                    action = "stop"
                    callback = self._on_stop

        if callback is not None:
            callback()
        return action


class GlobalHotkeyListener:
    """Runs a background ``pynput`` keyboard hook feeding ``HotkeyStateMachine``."""

    def __init__(self, state_machine: HotkeyStateMachine) -> None:
        self.state_machine = state_machine
        self._listener: Any | None = None
        self._lock = threading.Lock()
        self._interceptor: Callable[[str, bool], None] | None = None

    def set_key_interceptor(self, callback: Callable[[str, bool], None] | None) -> None:
        """Temporarily route raw normalized key events to ``callback(key_name, is_press)``.

        Used by Settings → Detect Hotkey so captured key tokens match the runtime
        Windows ``pynput`` hook exactly (even for Win/Ctrl/Right-Alt keys).
        """
        with self._lock:
            self._interceptor = callback
        if callback is not None:
            self.state_machine.force_idle()

    def _dispatch_press(self, key: Any) -> None:
        with self._lock:
            interceptor = self._interceptor
        if interceptor is not None:
            interceptor(normalize_key_name(key), True)
            return
        self.state_machine.handle_press(key)

    def _dispatch_release(self, key: Any) -> None:
        with self._lock:
            interceptor = self._interceptor
        if interceptor is not None:
            interceptor(normalize_key_name(key), False)
            return
        self.state_machine.handle_release(key)

    def start(self) -> None:
        if self._listener is not None:
            return
        from pynput import keyboard

        self._listener = keyboard.Listener(
            on_press=self._dispatch_press,
            on_release=self._dispatch_release,
        )
        self._listener.start()
        logger.info(
            "Global hotkey listener started (hotkey=%s, mode=%s).",
            self.state_machine.hotkey,
            self.state_machine.mode,
        )

    def stop(self) -> None:
        listener = self._listener
        self._listener = None
        with self._lock:
            self._interceptor = None
        if listener is not None:
            try:
                listener.stop()
            except Exception:
                pass
