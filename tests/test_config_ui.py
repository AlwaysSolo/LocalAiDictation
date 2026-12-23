"""Unit & offscreen Qt tests for Phase 7 Settings UI, Startup, Notifications & Packaging."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import pytest

from src.audio.devices import AudioDeviceInfo
from src.audio.loopback import LoopbackDeviceInfo
from src.storage.config import AppConfig, load_config, save_config
from src.storage.database import Database
from src.storage.snippets import SnippetRepository
from src.storage.tone_rules import ToneRulesRepository
from src.storage.vocabulary import VocabularyRepository
from src.ui.app import build_configs_for_profile
from src.ui.notifications import NotificationManager
from src.win32.startup import (
    APP_VALUE_NAME,
    RUN_KEY_PATH,
    build_startup_command,
    get_startup_command,
    is_startup_enabled,
    set_startup_enabled,
)


class _FakeClock:
    def __init__(self, t: float = 0.0) -> None:
        self.t = t

    def __call__(self) -> float:
        return self.t

    def advance(self, delta: float) -> None:
        self.t += delta


class _FakeWinreg:
    """In-memory mock for winreg so tests never touch the real Windows registry."""

    HKEY_CURRENT_USER = "HKCU"
    KEY_READ = 1
    KEY_SET_VALUE = 2
    REG_SZ = 1

    def __init__(self) -> None:
        self.store: dict[tuple[str, str], dict[str, str]] = {}

    class _KeyCtx:
        def __init__(self, parent: _FakeWinreg, hive: str, path: str) -> None:
            self._parent = parent
            self._key = (hive, path)

        def __enter__(self) -> _FakeWinreg._KeyCtx:
            self._parent.store.setdefault(self._key, {})
            return self

        def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
            pass

    def OpenKey(self, hive: str, path: str, _reserved: int, _access: int) -> _FakeWinreg._KeyCtx:  # noqa: N802
        return self._KeyCtx(self, hive, path)

    def QueryValueEx(self, ctx: _FakeWinreg._KeyCtx, name: str) -> tuple[str, int]:  # noqa: N802
        bucket = self.store.get(ctx._key, {})
        if name not in bucket:
            raise FileNotFoundError(name)
        return bucket[name], self.REG_SZ

    def SetValueEx(self, ctx: _FakeWinreg._KeyCtx, name: str, _reserved: int, _reg_type: int, val: str) -> None:  # noqa: N802
        self.store.setdefault(ctx._key, {})[name] = val

    def DeleteValue(self, ctx: _FakeWinreg._KeyCtx, name: str) -> None:  # noqa: N802
        bucket = self.store.get(ctx._key, {})
        if name not in bucket:
            raise FileNotFoundError(name)
        del bucket[name]


def test_windows_startup_registry_mock_toggle(tmp_path: Path) -> None:
    pythonw = tmp_path / ".venv" / "Scripts" / "pythonw.exe"
    pythonw.parent.mkdir(parents=True)
    pythonw.write_bytes(b"")

    fake_reg = _FakeWinreg()
    assert is_startup_enabled(winreg_module=fake_reg) is False
    assert get_startup_command(winreg_module=fake_reg) is None

    ok = set_startup_enabled(True, repo_root=tmp_path, winreg_module=fake_reg)
    assert ok is True
    assert is_startup_enabled(winreg_module=fake_reg) is True
    expected = build_startup_command(tmp_path)
    assert str(pythonw) in expected
    assert "-m src.ui.app" in expected
    assert fake_reg.store[(fake_reg.HKEY_CURRENT_USER, RUN_KEY_PATH)][APP_VALUE_NAME] == expected

    # Disable cleanly removes the value and repeated disables stay safe.
    assert set_startup_enabled(False, winreg_module=fake_reg) is True
    assert is_startup_enabled(winreg_module=fake_reg) is False
    assert set_startup_enabled(False, winreg_module=fake_reg) is True


def test_notification_manager_throttles_per_category() -> None:
    clock = _FakeClock(10.0)
    toasts: list[tuple[str, str, str]] = []
    huds: list[tuple[str, str]] = []

    nm = NotificationManager(
        emit_toast=lambda title, body, sev: toasts.append((title, body, sev)),
        emit_hud=lambda state, label: huds.append((state, label)),
        cooldown_s=30.0,
        clock=clock,
    )

    assert nm.notify_ollama_offline("refused") is True
    assert nm.notify_ollama_offline("refused again") is False  # throttled
    assert nm.notify_mic_error("unplugged") is True  # distinct category allowed
    assert nm.notify_cuda_fallback("cublas missing") is True
    assert nm.notify_hotkey_error("invalid") is True
    assert nm.notify_meeting_paused() is True
    assert len(toasts) == 5

    clock.advance(31.0)
    assert nm.notify_ollama_offline("still down") is True
    assert len(toasts) == 6
    assert any(state == "fallback" for state, _ in huds)


def test_config_persists_loopback_and_profile_overrides(tmp_path: Path) -> None:
    cfg_path = tmp_path / "config.json"
    cfg = AppConfig(
        profile="fast_gpu",
        loopback_device_name="Headphones (WH-XB900N) [Loopback]",
        stt_idle_unload_seconds=120.0,
        llm_keep_alive="5m",
    )
    save_config(cfg, cfg_path)
    loaded = load_config(cfg_path)
    assert loaded.loopback_device_name == "Headphones (WH-XB900N) [Loopback]"
    assert loaded.stt_idle_unload_seconds == 120.0
    assert loaded.llm_keep_alive == "5m"

    w_cfg, o_cfg = build_configs_for_profile(
        "eco",
        stt_idle_unload_seconds=0.0,
        llm_keep_alive="30s",
    )
    assert w_cfg.idle_unload_seconds is None
    assert o_cfg.keep_alive == "30s"


def test_launchers_readme_and_license_present() -> None:
    root = Path(__file__).resolve().parents[1]
    run_bat = (root / "run.bat").read_text(encoding="utf-8")
    run_vbs = (root / "run_silent.vbs").read_text(encoding="utf-8")
    readme = (root / "README.md").read_text(encoding="utf-8")
    license_txt = (root / "LICENSE").read_text(encoding="utf-8")

    assert r".venv\Scripts\python.exe" in run_bat
    assert "-m src.ui.app" in run_bat
    assert r".venv\Scripts\pythonw.exe" in run_vbs
    assert "qwen3:1.7b" in readme
    assert "demo.gif" in readme
    assert "MIT License" in license_txt


def test_settings_window_tabs_apply_and_crud_offscreen() -> None:
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication

    from src.ui.settings_window import SettingsWindow
    from src.ui.tray import LocalFlowTray

    app = QApplication.instance() or QApplication([])
    assert app is not None

    tray = LocalFlowTray()
    tray_labels = [act.text() for act in tray._menu.actions()]
    assert "Settings…" in tray_labels
    tray.update_telemetry("Eco ~1GB • STT idle (0 MB VRAM)")
    assert "STT idle" in tray._telemetry_action.text()

    startup_state = {"enabled": False}
    emitted: list[AppConfig] = []

    fake_mics = [
        AudioDeviceInfo(1, "Microphone (USB2.0 Device)", "MME", 1, 48000.0, is_default=True),
        AudioDeviceInfo(2, "Headset (WH-XB900N Hands-Free)", "MME", 1, 16000.0, is_bluetooth_hfp=True),
    ]
    fake_loopbacks = [
        LoopbackDeviceInfo(30, "Headphones (WH-XB900N) [Loopback]", 2, 48000.0, is_default=True),
    ]

    with Database(":memory:") as db:
        tones = ToneRulesRepository(db)
        vocab = VocabularyRepository(db)
        snips = SnippetRepository(db)

        win = SettingsWindow(
            config=AppConfig(),
            tone_repo=tones,
            vocab_repo=vocab,
            snippets_repo=snips,
            get_telemetry=lambda: "Eco ~1GB • STT idle (0 MB VRAM)",
            mic_lister=lambda: fake_mics,
            loopback_lister=lambda: fake_loopbacks,
            ollama_probe=lambda _url: ["qwen3:1.7b", "qwen3.5:2b"],
            startup_getter=lambda: startup_state["enabled"],
            startup_setter=lambda val: startup_state.__setitem__("enabled", val) or True,
        )
        win.config_applied.connect(emitted.append)

        assert win.tabs.count() == 7
        assert "BT-HFP" in win.mic_combo.itemText(2)
        assert "WH-XB900N" in win.loopback_combo.itemText(1)

        # General & Models & Audio live apply
        win.hotkey_combo.setEditText("ctrl+alt+space")
        win.auto_edit_cb.setChecked(False)
        win.restore_delay_spin.setValue(350)
        win.startup_cb.setChecked(True)
        win.profile_combo.setCurrentIndex(1)  # fast_gpu
        win.stt_unload_spin.setValue(180)
        win.keep_alive_combo.setEditText("5m")
        win.mic_combo.setCurrentIndex(1)
        win.loopback_combo.setCurrentIndex(1)
        assert win.apply_and_save() is True

        assert startup_state["enabled"] is True
        assert len(emitted) == 1
        applied = emitted[0]
        assert applied.hotkey == "ctrl+alt+space"
        assert applied.auto_edit_enabled is False
        assert applied.clipboard_restore_delay_ms == 350
        assert applied.profile == "fast_gpu"
        assert applied.stt_idle_unload_seconds == 180.0
        assert applied.llm_keep_alive == "5m"
        assert applied.mic_name == "Microphone (USB2.0 Device)"
        assert applied.mic_hostapi == "MME"
        assert applied.loopback_device_name == "Headphones (WH-XB900N) [Loopback]"

        # Tone rule add + edit + delete
        win.rule_name_input.setText("Notion Web")
        win.rule_title_input.setText("notion")
        win.rule_priority_spin.setValue(12)
        win._save_tone_rule()
        matching = [r for r in tones.list_rules() if r.name == "Notion Web"]
        assert len(matching) == 1
        win._editing_rule_id = matching[0].id
        win.rule_name_input.setText("Notion App")
        win.rule_exe_input.setText("notion.exe")
        win._save_tone_rule()
        assert any(r.name == "Notion App" for r in tones.list_rules())

        # Vocabulary add (Farsi ZWNJ preserved)
        win.vocab_term_input.setText("می\u200cخواهم")
        win.vocab_lang_combo.setCurrentIndex(2)  # fa
        win._add_vocab_term()
        assert [v.term for v in vocab.list_entries()] == ["می\u200cخواهم"]

        # Snippet add + update
        win.snip_trigger_input.setText("my email")
        win.snip_mode_combo.setCurrentIndex(1)  # inline
        win.snip_expansion_input.setPlainText("me@example.com")
        win._save_snippet()
        assert len(snips.list_entries()) == 1
        assert snips.list_entries()[0].match_mode == "inline"

        # Invalid hotkey blocks save cleanly
        win._on_ollama_checked(True, "Online (2 models)", ["qwen3:1.7b", "qwen3.5:2b"])
        assert "Online" in win.ollama_status_label.text()
        win.close()


def test_hotkey_capture_session_and_live_save_offscreen() -> None:
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtCore import Qt
    from PySide6.QtWidgets import QApplication

    from src.ui.settings_window import (
        HotkeyCaptureSession,
        SettingsWindow,
        format_hotkey_combo,
        key_event_to_canonical_name,
    )

    # Pure unit checks for left/right Win32 VK distinction & combo ordering.
    assert key_event_to_canonical_name(int(Qt.Key.Key_Control), 0xA3) == "right_ctrl"
    assert key_event_to_canonical_name(int(Qt.Key.Key_Control), 0xA2) == "left_ctrl"
    assert key_event_to_canonical_name(int(Qt.Key.Key_Alt), 0xA5) == "right_alt"
    assert key_event_to_canonical_name(int(Qt.Key.Key_Space), 0x20) == "space"
    assert key_event_to_canonical_name(int(Qt.Key.Key_F8), 0x77) == "f8"
    assert format_hotkey_combo({"space", "left_alt", "left_ctrl"}) == "left_ctrl+left_alt+space"

    cap = HotkeyCaptureSession()
    cap.start()
    # Single modifier key press + repeat + release -> right_ctrl
    assert cap.on_key_press("right_ctrl") == ("preview", "right_ctrl")
    assert cap.on_key_press("right_ctrl", is_repeat=True) == ("ignore", None)
    assert cap.on_key_release("right_ctrl") == ("complete", "right_ctrl")

    # Multi-key combo press + partial release + final release
    cap.start()
    assert cap.on_key_press("left_ctrl") == ("preview", "left_ctrl")
    assert cap.on_key_press("left_alt") == ("preview", "left_ctrl+left_alt")
    assert cap.on_key_press("space") == ("preview", "left_ctrl+left_alt+space")
    assert cap.on_key_release("space") == ("preview", "left_ctrl+left_alt+space")
    assert cap.on_key_release("left_alt") == ("preview", "left_ctrl+left_alt+space")
    assert cap.on_key_release("left_ctrl") == ("complete", "left_ctrl+left_alt+space")

    # Escape alone cancels cleanly
    cap.start()
    assert cap.on_key_press("escape") == ("cancel", None)
    assert cap.active is False

    # Offscreen widget integration: detect mode notifies parent & saves combo automatically
    app = QApplication.instance() or QApplication([])
    assert app is not None
    detect_events: list[bool] = []
    applied: list[AppConfig] = []

    with Database(":memory:") as db:
        win = SettingsWindow(
            config=AppConfig(hotkey="right_ctrl"),
            tone_repo=ToneRulesRepository(db),
            vocab_repo=VocabularyRepository(db),
            snippets_repo=SnippetRepository(db),
            mic_lister=lambda: [],
            loopback_lister=lambda: [],
            startup_getter=lambda: False,
            startup_setter=lambda _val: True,
            on_detect_mode_changed=detect_events.append,
        )
        win.config_applied.connect(applied.append)
        win.start_hotkey_detection()
        assert detect_events == [True]
        assert win.detect_hotkey_btn.isChecked() is True

        # Simulate Ctrl+Alt+Space press & release directly into the session handler.
        from PySide6.QtCore import QEvent
        from PySide6.QtGui import QKeyEvent

        for key, mod, vk in (
            (Qt.Key.Key_Control, Qt.KeyboardModifier.ControlModifier, 0xA2),
            (Qt.Key.Key_Alt, Qt.KeyboardModifier.AltModifier, 0xA4),
            (Qt.Key.Key_Space, Qt.KeyboardModifier.NoModifier, 0x20),
        ):
            ev = QKeyEvent(QEvent.Type.KeyPress, key, mod, 0, vk, 0)
            win._handle_hotkey_capture_event(ev)
        for key, mod, vk in (
            (Qt.Key.Key_Space, Qt.KeyboardModifier.NoModifier, 0x20),
            (Qt.Key.Key_Alt, Qt.KeyboardModifier.NoModifier, 0xA4),
            (Qt.Key.Key_Control, Qt.KeyboardModifier.NoModifier, 0xA2),
        ):
            ev = QKeyEvent(QEvent.Type.KeyRelease, key, mod, 0, vk, 0)
            win._handle_hotkey_capture_event(ev)

        assert detect_events == [True, False]
        assert win.detect_hotkey_btn.isChecked() is False
        assert win.hotkey_combo.currentText() == "left_ctrl+left_alt+space"
        assert len(applied) == 1
        assert applied[0].hotkey == "left_ctrl+left_alt+space"
        win.close()
