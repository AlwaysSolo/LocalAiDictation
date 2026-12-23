"""Unit tests for Phase 3 deduplicated global hotkeys and resource profiles."""

from __future__ import annotations

from dataclasses import dataclass
from types import SimpleNamespace

import pytest

from src.ui.app import (
    RESOURCE_PROFILES,
    build_configs_for_profile,
    build_parser,
    run_dictation_pipeline,
)
from src.win32.hotkeys import GlobalHotkeyListener, HotkeyStateMachine, normalize_key_name, parse_hotkey


@dataclass
class _FakeKey:
    name: str | None = None
    char: str | None = None
    vk: int | None = None


def test_normalize_and_parse_hotkey_aliases() -> None:
    assert normalize_key_name(_FakeKey(name="ctrl_r")) == "right_ctrl"
    assert normalize_key_name(_FakeKey(name="alt_gr")) == "right_alt"
    assert normalize_key_name(_FakeKey(char="\x01")) == "a"
    assert normalize_key_name(_FakeKey(vk=0x20)) == "space"
    assert normalize_key_name(_FakeKey(vk=0x78)) == "f9"
    assert parse_hotkey("Ctrl + Alt + Space") == frozenset({"ctrl", "alt", "space"})
    with pytest.raises(ValueError):
        parse_hotkey("  +  ")


def test_ptt_deduplicates_windows_key_repeat_events() -> None:
    events: list[str] = []
    sm = HotkeyStateMachine(
        hotkey="right_ctrl",
        mode="push_to_talk",
        on_start=lambda: events.append("start"),
        on_stop=lambda: events.append("stop"),
    )

    rctrl = _FakeKey(name="ctrl_r")
    assert sm.handle_press(rctrl) == "start"
    # Simulate 10 OS key-repeat on_press events while held.
    for _ in range(10):
        assert sm.handle_press(rctrl) is None
    assert sm.is_active is True
    assert events == ["start"]

    assert sm.handle_release(rctrl) == "stop"
    assert sm.handle_release(rctrl) is None
    assert sm.is_active is False
    assert events == ["start", "stop"]


def test_combo_hotkey_and_generic_modifiers() -> None:
    events: list[str] = []
    sm = HotkeyStateMachine(
        hotkey="ctrl+alt+space",
        mode="push_to_talk",
        on_start=lambda: events.append("start"),
        on_stop=lambda: events.append("stop"),
    )

    assert sm.handle_press(_FakeKey(name="ctrl_l")) is None
    assert sm.handle_press(_FakeKey(name="alt_l")) is None
    assert sm.handle_press(_FakeKey(name="space")) == "start"
    # Repeated space press while held must be ignored.
    assert sm.handle_press(_FakeKey(name="space")) is None
    # Releasing any key in the combo stops recording.
    assert sm.handle_release(_FakeKey(name="space")) == "stop"
    assert events == ["start", "stop"]


def test_toggle_mode_ignores_hold_repeat_and_mode_switch_resets() -> None:
    events: list[str] = []
    sm = HotkeyStateMachine(
        hotkey="right_ctrl",
        mode="toggle",
        on_start=lambda: events.append("start"),
        on_stop=lambda: events.append("stop"),
    )
    rctrl = _FakeKey(name="ctrl_r")

    assert sm.handle_press(rctrl) == "start"
    assert sm.handle_press(rctrl) is None  # repeat while held ignored
    assert sm.handle_release(rctrl) is None  # release does NOT stop in toggle mode
    assert sm.is_active is True

    # Second press stops recording.
    assert sm.handle_press(rctrl) == "stop"
    assert sm.handle_release(rctrl) is None
    assert sm.is_active is False
    assert events == ["start", "stop"]

    # Switching mode while active fires stop cleanly.
    sm.handle_press(rctrl)
    assert sm.is_active is True
    sm.set_mode("push_to_talk")
    assert sm.is_active is False
    assert events == ["start", "stop", "start", "stop"]


def test_resource_profiles_match_locked_phase1_phase2_defaults() -> None:
    assert set(RESOURCE_PROFILES.keys()) == {"eco", "fast_gpu", "zero_vram"}

    eco_stt, eco_llm = build_configs_for_profile("eco", language_mode="auto_en_fa")
    assert eco_stt.device == "cuda"
    assert eco_stt.compute_type == "int8_float16"
    assert eco_stt.idle_unload_seconds == 300.0
    assert eco_llm.model == "qwen3:1.7b"
    assert eco_llm.num_gpu == 0
    assert eco_llm.keep_alive == "2m"
    assert eco_llm.timeout_s == 45.0

    fast_stt, fast_llm = build_configs_for_profile("fast_gpu")
    assert fast_stt.device == "cuda"
    assert fast_stt.compute_type == "int8_float16"
    assert fast_llm.num_gpu is None

    zero_stt, zero_llm = build_configs_for_profile("zero_vram")
    assert zero_stt.device == "cpu"
    assert zero_stt.compute_type == "int8"
    assert zero_llm.num_gpu == 0

    args = build_parser().parse_args(["--profile", "eco", "--hotkey", "right_ctrl", "--restore-delay-ms", "200", "--no-auto-edit"])
    assert args.profile == "eco"
    assert args.restore_delay_ms == 200
    assert args.no_auto_edit is True


def test_pipeline_auto_edit_off_bypasses_editor_and_injects_raw() -> None:
    stages: list[tuple[str, str]] = []
    injected: list[str] = []
    editor_calls = 0

    class _FakeSTT:
        def transcribe(self, audio: object, *, language_mode: str) -> SimpleNamespace:
            return SimpleNamespace(
                skipped=False,
                text="سلام امم من می\u200cخوام فردا برم",
                language="fa",
            )

    class _FakeEditor:
        def edit(self, raw_text: str, *, language: str) -> SimpleNamespace:
            nonlocal editor_calls
            editor_calls += 1
            return SimpleNamespace(text="cleaned", used_fallback=False, fallback_reason=None)

    class _FakeInjector:
        def inject_text(self, text: str) -> bool:
            injected.append(text)
            return True

    outcome = run_dictation_pipeline(
        b"audio",
        stt=_FakeSTT(),
        editor=_FakeEditor(),
        injector=_FakeInjector(),
        language_mode="auto_en_fa",
        auto_edit_enabled=False,
        on_stage=lambda s, label: stages.append((s, label)),
    )

    assert editor_calls == 0
    assert injected == ["سلام امم من می\u200cخوام فردا برم"]
    assert [s for s, _ in stages] == ["transcribing"]
    assert outcome.skipped is False
    assert outcome.auto_edit_used is False
    assert outcome.used_fallback is False


def test_pipeline_auto_edit_on_calls_editor_and_emits_editing_stage() -> None:
    stages: list[tuple[str, str]] = []
    injected: list[str] = []
    editor_calls = 0

    class _FakeSTT:
        def transcribe(self, audio: object, *, language_mode: str) -> SimpleNamespace:
            return SimpleNamespace(skipped=False, text="um meet at 5 actually 6pm", language="en")

    class _FakeEditor:
        def edit(self, raw_text: str, *, language: str) -> SimpleNamespace:
            nonlocal editor_calls
            editor_calls += 1
            assert raw_text == "um meet at 5 actually 6pm"
            assert language == "en"
            return SimpleNamespace(text="Meet at 6pm.", used_fallback=False, fallback_reason=None)

    class _FakeInjector:
        def inject_text(self, text: str) -> bool:
            injected.append(text)
            return True

    outcome = run_dictation_pipeline(
        b"audio",
        stt=_FakeSTT(),
        editor=_FakeEditor(),
        injector=_FakeInjector(),
        language_mode="auto_en_fa",
        auto_edit_enabled=True,
        on_stage=lambda s, label: stages.append((s, label)),
    )

    assert editor_calls == 1
    assert injected == ["Meet at 6pm."]
    assert [s for s, _ in stages] == ["transcribing", "editing"]
    assert outcome.auto_edit_used is True


def test_pipeline_skipped_speech_bypasses_editor_and_injector() -> None:
    editor_called = False
    injected_called = False

    class _SilentSTT:
        def transcribe(self, audio: object, *, language_mode: str) -> SimpleNamespace:
            return SimpleNamespace(skipped=True, text="", language="en")

    class _FakeEditor:
        def edit(self, raw_text: str, *, language: str) -> SimpleNamespace:
            nonlocal editor_called
            editor_called = True
            return SimpleNamespace(text="", used_fallback=False, fallback_reason=None)

    class _FakeInjector:
        def inject_text(self, text: str) -> bool:
            nonlocal injected_called
            injected_called = True
            return True

    outcome = run_dictation_pipeline(
        b"silence",
        stt=_SilentSTT(),
        editor=_FakeEditor(),
        injector=_FakeInjector(),
        language_mode="auto_en_fa",
        auto_edit_enabled=True,
    )

    assert outcome.skipped is True
    assert editor_called is False
    assert injected_called is False


def test_tray_and_hud_auto_edit_toggle_controls() -> None:
    import os

    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication

    from src.ui.hud import FloatingHUD
    from src.ui.tray import LocalFlowTray

    app = QApplication.instance() or QApplication([])
    assert app is not None

    tray = LocalFlowTray(auto_edit_enabled=True)
    emitted: list[bool] = []
    tray.auto_edit_toggled.connect(emitted.append)

    assert tray._auto_edit_action.text() == "Auto-Edit (AI Cleanup)"
    assert tray._auto_edit_action.isChecked() is True
    tray._auto_edit_action.setChecked(False)
    assert emitted == [False]

    tray.sync_auto_edit(True)
    assert tray._auto_edit_action.isChecked() is True
    # sync_auto_edit blocks feedback signals.
    assert emitted == [False]

    hud = FloatingHUD()
    assert hud._auto_edit_enabled is True
    hud.set_auto_edit_enabled(False)
    assert hud._auto_edit_enabled is False
    hud.close()
    tray.hide()


def test_pynput_windows_left_cmd_and_left_shift_matching_and_interceptor() -> None:
    events: list[str] = []
    sm = HotkeyStateMachine(
        hotkey="ctrl+left_cmd",
        mode="push_to_talk",
        on_start=lambda: events.append("start"),
        on_stop=lambda: events.append("stop"),
    )
    # On Windows, pynput emits Key.cmd (VK_LWIN=91) with no cmd_l enum member.
    assert sm.handle_press(_FakeKey(name="ctrl_l")) is None
    assert sm.handle_press(_FakeKey(name="cmd")) == "start"
    assert sm.handle_release(_FakeKey(name="cmd")) == "stop"
    assert sm.handle_release(_FakeKey(name="ctrl_l")) is None
    assert events == ["start", "stop"]

    # Right Win (cmd_r -> right_cmd) must NOT trigger left_cmd.
    assert sm.handle_press(_FakeKey(name="ctrl_l")) is None
    assert sm.handle_press(_FakeKey(name="cmd_r")) is None
    assert sm.handle_release(_FakeKey(name="cmd_r")) is None
    assert sm.handle_release(_FakeKey(name="ctrl_l")) is None

    # On Windows, pynput emits Key.shift (VK_LSHIFT=160) with no shift_l enum member.
    sm.set_hotkey("left_shift+f8")
    assert sm.handle_press(_FakeKey(name="shift")) is None
    assert sm.handle_press(_FakeKey(name="f8")) == "start"
    assert sm.handle_release(_FakeKey(name="f8")) == "stop"
    assert sm.handle_release(_FakeKey(name="shift")) is None

    # Interceptor diverts raw normalized tokens away from the state machine.
    intercepted: list[tuple[str, bool]] = []
    listener = GlobalHotkeyListener(sm)
    listener.set_key_interceptor(lambda name, is_press: intercepted.append((name, is_press)))
    listener._dispatch_press(_FakeKey(name="ctrl_r"))
    listener._dispatch_release(_FakeKey(name="ctrl_r"))
    assert intercepted == [("right_ctrl", True), ("right_ctrl", False)]
    assert sm.is_active is False
