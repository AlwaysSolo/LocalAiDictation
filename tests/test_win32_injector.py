"""Unit tests for Phase 3 Win32 clipboard, SendInput injector, and HUD focus flags."""

from __future__ import annotations

import ctypes
from collections.abc import Sequence

import pytest

from src.ui.hud import GWL_EXSTYLE, WS_EX_NOACTIVATE, WS_EX_TOOLWINDOW, apply_no_activate_style
from src.win32.clipboard import (
    CF_TEXT,
    CF_UNICODETEXT,
    CLIPBOARD_EXCLUDE_MONITOR,
    CLIPBOARD_INCLUDE_HISTORY,
    DWORD_ZERO,
    ClipboardManager,
)
from src.win32.injector import (
    INPUT,
    VK_CONTROL,
    VK_V,
    InjectorConfig,
    KeyEvent,
    TextInjector,
)


class _FakeClipboardBackend:
    def __init__(self, initial: dict[int, bytes | str] | None = None, *, lock_failures: int = 0) -> None:
        self.store: dict[int, bytes | str] = dict(initial or {})
        self.registered: dict[str, int] = {
            "HTML Format": 49001,
            "Rich Text Format": 49002,
            CLIPBOARD_EXCLUDE_MONITOR: 49010,
            CLIPBOARD_INCLUDE_HISTORY: 49011,
        }
        self.lock_failures = lock_failures
        self.open_count = 0
        self.is_open = False
        self.history_snapshots: list[dict[int, bytes | str]] = []

    def open(self) -> None:
        self.open_count += 1
        if self.open_count <= self.lock_failures:
            raise OSError("clipboard locked by another app")
        self.is_open = True

    def close(self) -> None:
        self.is_open = False
        self.history_snapshots.append(dict(self.store))

    def empty(self) -> None:
        self.store.clear()

    def enum_formats(self) -> list[int]:
        return list(self.store.keys())

    def get_data(self, fmt: int) -> bytes | str | None:
        return self.store.get(fmt)

    def set_data(self, fmt: int, data: bytes | str) -> None:
        self.store[fmt] = data

    def register_format(self, name: str) -> int:
        if name not in self.registered:
            self.registered[name] = 49100 + len(self.registered)
        return self.registered[name]


def test_win32_input_struct_size_64bit_safe() -> None:
    expected_size = 40 if ctypes.sizeof(ctypes.c_void_p) == 8 else 28
    assert ctypes.sizeof(INPUT) == expected_size


def test_clipboard_sets_win_v_exclusion_flags_and_restores_unicode() -> None:
    original = "Original clipboard متن فارسی می\u200cماند"
    backend = _FakeClipboardBackend(
        initial={CF_UNICODETEXT: original, CF_TEXT: b"ascii"},
        lock_failures=2,
    )
    sleeps: list[float] = []
    mgr = ClipboardManager(backend, open_retries=5, retry_delay_s=0.01, sleep_fn=sleeps.append)

    snap = mgr.backup()
    assert len(sleeps) == 2
    assert snap.was_empty is False
    assert CF_UNICODETEXT in snap.formats

    mgr.set_excluded_text("سلام، تست تزریق متن.")
    assert backend.store[CF_UNICODETEXT] == "سلام، تست تزریق متن."
    assert backend.store[49010] == DWORD_ZERO
    assert backend.store[49011] == DWORD_ZERO

    mgr.restore(snap)
    assert backend.store[CF_UNICODETEXT] == original
    assert backend.store[CF_TEXT] == b"ascii"
    assert 49010 not in backend.store
    assert 49011 not in backend.store


def test_clipboard_preserves_non_text_snapshot_without_wiping() -> None:
    cf_dib = 8
    backend = _FakeClipboardBackend(initial={cf_dib: b"\x01\x02\x03"})
    mgr = ClipboardManager(backend)
    snap = mgr.backup()
    assert snap.had_unsupported_formats is True
    assert not snap.formats

    mgr.set_excluded_text("temp paste")
    # restore() skips empty overwrite when original clipboard held non-text binary handle.
    mgr.restore(snap)
    assert backend.store[CF_UNICODETEXT] == "temp paste"


def test_injector_releases_modifiers_uses_200ms_delay_and_restores() -> None:
    backend = _FakeClipboardBackend(initial={CF_UNICODETEXT: "Keep me!"})
    cb = ClipboardManager(backend, sleep_fn=lambda _: None)
    sent_batches: list[list[KeyEvent]] = []
    sleeps: list[float] = []

    def _fake_send(events: Sequence[KeyEvent]) -> int:
        # While SendInput fires, clipboard must contain Farsi text + exclusion DWORD(0) flags.
        assert backend.store[CF_UNICODETEXT] == "سلام، می\u200cخوام برم."
        assert backend.store[49010] == DWORD_ZERO
        assert backend.store[49011] == DWORD_ZERO
        sent_batches.append(list(events))
        return len(events)

    injector = TextInjector(
        InjectorConfig(),  # Verifies default 200ms restore delay for Electron apps.
        clipboard=cb,
        send_events=_fake_send,
        get_pressed_modifiers=lambda: [0xA3, 0xA0],  # Right Ctrl + Left Shift held
        sleep_fn=sleeps.append,
    )
    assert injector.config.clipboard_restore_delay_ms == 200

    assert injector.inject_text("سلام، می\u200cخوام برم.") is True
    assert len(sent_batches) == 1
    events = sent_batches[0]
    # First 2 events release held Right Ctrl (extended) and Left Shift.
    assert events[0] == KeyEvent(vk=0xA3, key_up=True, extended=True)
    assert events[1] == KeyEvent(vk=0xA0, key_up=True, extended=False)
    # Next 4 events send Ctrl+V.
    assert events[2:] == [
        KeyEvent(vk=VK_CONTROL, key_up=False),
        KeyEvent(vk=VK_V, key_up=False),
        KeyEvent(vk=VK_V, key_up=True),
        KeyEvent(vk=VK_CONTROL, key_up=True),
    ]
    assert sleeps == [0.03, 0.2]
    # After injection, original clipboard is fully restored.
    assert backend.store[CF_UNICODETEXT] == "Keep me!"


def test_injector_empty_noop_and_restores_on_send_error() -> None:
    backend = _FakeClipboardBackend(initial={CF_UNICODETEXT: "Safe!"})
    cb = ClipboardManager(backend, sleep_fn=lambda _: None)
    called = False

    def _boom(events: Sequence[KeyEvent]) -> int:
        nonlocal called
        called = True
        raise RuntimeError("SendInput blocked")

    injector = TextInjector(clipboard=cb, send_events=_boom, get_pressed_modifiers=list, sleep_fn=lambda _: None)
    assert injector.inject_text("") is False
    assert called is False

    with pytest.raises(RuntimeError, match="SendInput blocked"):
        injector.inject_text("temporary")
    # Clipboard MUST still be restored via finally block.
    assert backend.store[CF_UNICODETEXT] == "Safe!"


def test_apply_no_activate_style_sets_required_ex_flags() -> None:
    state = {"style": 0x00000100}

    class _FakeUser32:
        def GetWindowLongPtrW(self, hwnd: int, idx: int) -> int:  # noqa: N802
            assert hwnd == 12345
            assert idx == GWL_EXSTYLE
            return state["style"]

        def SetWindowLongPtrW(self, hwnd: int, idx: int, val: int) -> int:  # noqa: N802
            assert hwnd == 12345
            assert idx == GWL_EXSTYLE
            state["style"] = val
            return val

    updated = apply_no_activate_style(12345, user32=_FakeUser32())
    assert updated & WS_EX_NOACTIVATE
    assert updated & WS_EX_TOOLWINDOW
    assert updated & 0x00000100


def test_injector_async_restore_preserves_original_clipboard_across_rapid_pastes() -> None:
    import time

    backend = _FakeClipboardBackend(initial={CF_UNICODETEXT: "Original user text"})
    cb = ClipboardManager(backend, sleep_fn=lambda _: None)
    injector = TextInjector(
        InjectorConfig(pre_paste_delay_ms=0, clipboard_restore_delay_ms=80, async_restore=True),
        clipboard=cb,
        send_events=lambda events: len(events),
        get_pressed_modifiers=list,
        sleep_fn=lambda _: None,
    )

    t0 = time.perf_counter()
    assert injector.inject_text("first paste") is True
    assert (time.perf_counter() - t0) < 0.05  # Does NOT block on 80ms restore delay.
    # Rapid second paste before 80ms timer fires must preserve 'Original user text'.
    assert injector.inject_text("second paste") is True
    assert backend.store[CF_UNICODETEXT] == "second paste"

    time.sleep(0.18)
    assert backend.store[CF_UNICODETEXT] == "Original user text"
