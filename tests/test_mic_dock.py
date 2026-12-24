"""Unit & offscreen Qt tests for the hover-to-expand FloatingMicDock overlay."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

from src.storage.config import AppConfig, load_config, save_config
from src.storage.database import Database
from src.storage.history import HistoryRepository
from src.storage.snippets import SnippetRepository
from src.storage.tone_rules import ToneRulesRepository
from src.storage.vocabulary import VocabularyRepository


def test_config_persists_show_floating_mic(tmp_path: Path) -> None:
    cfg_path = tmp_path / "config.json"
    assert AppConfig().show_floating_mic is True

    save_config(AppConfig(show_floating_mic=False), cfg_path)
    loaded = load_config(cfg_path)
    assert loaded.show_floating_mic is False


def test_floating_mic_dock_hover_expand_hold_release_and_no_focus() -> None:
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtCore import QEvent, QPointF, Qt
    from PySide6.QtGui import QEnterEvent, QMouseEvent
    from PySide6.QtWidgets import QApplication

    from src.ui.mic_dock import COLLAPSED_W, EXPANDED_W, FloatingMicDock

    _ = QApplication.instance() or QApplication([])
    dock = FloatingMicDock()

    # Non-focus-stealing window flags & attributes must be set.
    flags = dock.windowFlags()
    assert flags & Qt.WindowType.FramelessWindowHint
    assert flags & Qt.WindowType.WindowStaysOnTopHint
    assert flags & Qt.WindowType.WindowDoesNotAcceptFocus
    assert dock.testAttribute(Qt.WidgetAttribute.WA_ShowWithoutActivating) is True
    assert dock.testAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents) is False
    assert dock.focusPolicy() == Qt.FocusPolicy.NoFocus
    assert dock.width() == COLLAPSED_W

    events: list[str] = []
    dock.hold_started.connect(lambda: events.append("start"))
    dock.hold_released.connect(lambda: events.append("stop"))

    # Hover expands immediately when animation completes / non-animated.
    enter_ev = QEnterEvent(QPointF(5, 20), QPointF(5, 20), QPointF(500, 500))
    dock.enterEvent(enter_ev)
    assert dock.is_expanded is True
    dock._set_expanded(True, animate=False)
    assert dock.width() == EXPANDED_W

    # Paint both collapsed and expanded frames without crashing.
    pm_expanded = dock.grab()
    assert pm_expanded.width() == EXPANDED_W

    # Left press starts recording; repeat press is ignored; release stops recording.
    press_ev = QMouseEvent(
        QEvent.Type.MouseButtonPress,
        QPointF(28, 28),
        QPointF(500, 500),
        Qt.MouseButton.LeftButton,
        Qt.MouseButton.LeftButton,
        Qt.KeyboardModifier.NoModifier,
    )
    release_ev = QMouseEvent(
        QEvent.Type.MouseButtonRelease,
        QPointF(28, 28),
        QPointF(500, 500),
        Qt.MouseButton.LeftButton,
        Qt.MouseButton.NoButton,
        Qt.KeyboardModifier.NoModifier,
    )
    dock.mousePressEvent(press_ev)
    assert dock.is_holding is True
    assert events == ["start"]

    # Pressing again while holding does not duplicate start.
    dock.mousePressEvent(press_ev)
    assert events == ["start"]

    # Leaving while holding must NOT collapse.
    dock.leaveEvent(QEvent(QEvent.Type.Leave))
    dock._maybe_collapse()
    assert dock.is_expanded is True

    # Release emits hold_released.
    dock.mouseReleaseEvent(release_ev)
    assert dock.is_holding is False
    assert events == ["start", "stop"]

    # Busy states ignore clicks so user can't overlap transcriptions.
    dock.set_state("transcribing", "Transcribing…")
    dock.mousePressEvent(press_ev)
    assert events == ["start", "stop"]

    # reset_hold clears stuck state cleanly (e.g. Escape cancel).
    dock.reset_hold()
    assert dock.is_holding is False
    assert dock._state == "idle"
    dock._set_expanded(False, animate=False)
    assert dock.width() == COLLAPSED_W
    pm_collapsed = dock.grab()
    assert pm_collapsed.width() == COLLAPSED_W

    # Verify dBFS level meter updates without error.
    dock.set_audio_level(0.15)
    assert dock._target_level > 0.0
    dock.close()


def test_tray_and_settings_expose_floating_mic_toggle() -> None:
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication

    from src.ui.settings_window import SettingsWindow
    from src.ui.tray import LocalFlowTray

    _ = QApplication.instance() or QApplication([])
    tray = LocalFlowTray(show_floating_mic=True)
    toggled: list[bool] = []
    tray.floating_mic_toggled.connect(toggled.append)
    assert tray._floating_mic_action.isChecked() is True
    tray._floating_mic_action.setChecked(False)
    assert toggled == [False]
    tray.sync_floating_mic(True)
    assert tray._floating_mic_action.isChecked() is True
    assert toggled == [False]  # sync blocks signal

    with Database(":memory:") as db:
        win = SettingsWindow(
            config=AppConfig(show_floating_mic=True),
            tone_repo=ToneRulesRepository(db),
            vocab_repo=VocabularyRepository(db),
            snippets_repo=SnippetRepository(db),
            history_repo=HistoryRepository(db),
            mic_lister=lambda: [],
            loopback_lister=lambda: [],
            startup_getter=lambda: False,
            startup_setter=lambda _v: True,
        )
        assert win.floating_mic_cb.isChecked() is True
        win.floating_mic_cb.setChecked(False)
        cfg = win.collect_config()
        assert cfg.show_floating_mic is False
        win.close()
