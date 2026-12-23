"""Unit & offscreen Qt tests for borrowed SpeakType improvements."""

from __future__ import annotations

import os
import sqlite3
import time
from pathlib import Path
from typing import Any

import numpy as np

from src.llm.text_cleanup import cleanup_dictation_text, strip_noise_tags, strip_trailing_period
from src.storage.config import AppConfig
from src.storage.database import SCHEMA_VERSION, Database
from src.storage.history import HistoryRepository
from src.storage.snippets import SnippetRepository
from src.storage.tone_rules import ToneRulesRepository
from src.storage.vocabulary import VocabularyRepository
from src.ui.app import run_dictation_pipeline
from src.ui.hud import FloatingHUD, rms_to_display_level
from src.win32.clipboard import CF_UNICODETEXT, CLIPBOARD_EXCLUDE_MONITOR, CLIPBOARD_INCLUDE_HISTORY, ClipboardManager
from src.win32.hotkeys import HotkeyStateMachine
from src.win32.injector import InjectorConfig, TextInjector


def test_text_cleanup_noise_tags_and_smart_trailing_punctuation() -> None:
    assert strip_noise_tags(" [BLANK_AUDIO]  hello   <|nospeech|> [SILENCE] ") == "hello"
    assert strip_noise_tags("[wind blowing] (music) سلام\u200cعلیک [S]") == "سلام\u200cعلیک"
    assert strip_noise_tags("- Milk\n- Eggs [laughter]\n- Bread") == "- Milk\n- Eggs\n- Bread"
    assert strip_noise_tags("[blank_audio] hi") == "[blank_audio] hi"
    assert strip_noise_tags("[MUSIC] (indistinct)") == ""

    for raw, expected in (
        ("hello@example.com.", "hello@example.com"),
        ("https://example.com/docs.", "https://example.com/docs"),
        ("example.com.", "example.com"),
        ("+1 (555) 123-4567.", "+1 (555) 123-4567"),
        ("3.14.", "3.14"),
        ("Hello.", "Hello"),
        ("سلام.", "سلام"),
        ("می\u200cخواهم.", "می\u200cخواهم"),
        # Sentences & special endings must stay intact.
        ("This is a normal sentence.", "This is a normal sentence."),
        ("Wait...", "Wait..."),
        ("Wait…", "Wait…"),
        ("U.S.", "U.S."),
        ("Really?", "Really?"),
        ("سلام چطوری؟", "سلام چطوری؟"),
    ):
        assert strip_trailing_period(raw) == expected, f"Failed for {raw!r}"

    assert cleanup_dictation_text("[MUSIC] example.com.") == "example.com"


class _RaceClipboardBackend:
    def __init__(self, initial_text: str) -> None:
        self.store: dict[int, bytes | str] = {CF_UNICODETEXT: initial_text}
        self.registered = {
            "HTML Format": 49001,
            "Rich Text Format": 49002,
            CLIPBOARD_EXCLUDE_MONITOR: 49010,
            CLIPBOARD_INCLUDE_HISTORY: 49011,
        }

    def open(self) -> None:
        pass

    def close(self) -> None:
        pass

    def empty(self) -> None:
        self.store.clear()

    def enum_formats(self) -> list[int]:
        return list(self.store.keys())

    def get_data(self, fmt: int) -> bytes | str | None:
        return self.store.get(fmt)

    def set_data(self, fmt: int, data: bytes | str) -> None:
        self.store[fmt] = data

    def register_format(self, name: str) -> int:
        return self.registered.setdefault(name, 49100 + len(self.registered))


def test_clipboard_race_guard_never_clobbers_new_user_copy() -> None:
    backend = _RaceClipboardBackend("old clip")
    cb = ClipboardManager(backend, sleep_fn=lambda _: None)

    # Simulate user pressing Ctrl+C on new text right after SendInput fires.
    def _send_and_user_copy(events: Any) -> int:
        backend.store[CF_UNICODETEXT] = "user copied this mid-delay"
        return len(events)

    injector = TextInjector(
        InjectorConfig(pre_paste_delay_ms=0, clipboard_restore_delay_ms=0, async_restore=False),
        clipboard=cb,
        send_events=_send_and_user_copy,
        get_pressed_modifiers=list,
        sleep_fn=lambda _: None,
    )
    assert injector.inject_text("dictated text") is True
    assert backend.store[CF_UNICODETEXT] == "user copied this mid-delay"

    # Async variant behaves identically.
    backend2 = _RaceClipboardBackend("old clip 2")
    cb2 = ClipboardManager(backend2, sleep_fn=lambda _: None)
    injector2 = TextInjector(
        InjectorConfig(pre_paste_delay_ms=0, clipboard_restore_delay_ms=50, async_restore=True),
        clipboard=cb2,
        send_events=lambda events: len(events),
        get_pressed_modifiers=list,
        sleep_fn=lambda _: None,
    )
    assert injector2.inject_text("dictated 2") is True
    backend2.store[CF_UNICODETEXT] = "copied during timer"
    time.sleep(0.12)
    assert backend2.store[CF_UNICODETEXT] == "copied during timer"


def test_dbfs_level_meter_noise_gate_and_smoothing() -> None:
    assert rms_to_display_level(0.0) == 0.0
    assert rms_to_display_level(float("nan")) == 0.0
    assert rms_to_display_level(0.002) == 0.0  # room noise below gate stays flat
    speech = rms_to_display_level(0.05)
    assert 0.3 < speech < 0.85
    assert rms_to_display_level(1.0) == 1.0

    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication

    _ = QApplication.instance() or QApplication([])
    hud = FloatingHUD()
    hud.set_audio_level(0.2)
    risen = hud._target_level
    assert risen > 0.3
    hud.set_audio_level(0.0)
    # Slow fall keeps bars smooth instead of snapping straight to 0.
    assert 0.0 < hud._target_level < risen
    hud.close()


def test_hotkey_escape_cancels_only_when_active_and_not_bound() -> None:
    events: list[str] = []
    sm = HotkeyStateMachine(
        hotkey="right_ctrl",
        mode="push_to_talk",
        on_start=lambda: events.append("start"),
        on_stop=lambda: events.append("stop"),
        on_cancel=lambda: events.append("cancel"),
    )
    assert sm.handle_press("escape") is None
    assert sm.handle_press("right_ctrl") == "start"
    assert sm.handle_press("escape") == "cancel"
    assert sm.is_active is False
    assert sm.handle_release("right_ctrl") is None
    assert events == ["start", "cancel"]

    # If user intentionally binds Escape as the hotkey, Escape must NOT trigger cancel.
    sm_esc = HotkeyStateMachine(hotkey="escape", mode="toggle", on_cancel=lambda: events.append("bad"))
    assert sm_esc.handle_press("escape") == "start"
    assert "bad" not in events


def test_pipeline_warming_noise_skip_smart_punct_and_cancel() -> None:
    class _STTRes:
        def __init__(self, text: str, language: str = "en", skipped: bool = False) -> None:
            self.text = text
            self.language = language
            self.skipped = skipped
            self.duration_s = 2.5
            self.warning = None

    class _FakeSTT:
        def __init__(self, text: str, *, is_loaded: bool = True) -> None:
            self._text = text
            self.is_loaded = is_loaded

        def transcribe(self, audio: Any, **kwargs: Any) -> _STTRes:
            return _STTRes(self._text)

    class _NoEditor:
        def edit(self, *args: Any, **kwargs: Any) -> Any:
            raise AssertionError("Editor must not run in RAW mode")

    pasted: list[str] = []

    class _FakeInjector:
        def inject_text(self, text: str) -> bool:
            pasted.append(text)
            return True

    stages: list[tuple[str, str]] = []
    # 1. Cold STT emits 'warming' stage and smart punctuation strips trailing period on email.
    out = run_dictation_pipeline(
        np.zeros(16000, dtype=np.float32),
        stt=_FakeSTT("roy@example.com.", is_loaded=False),
        editor=_NoEditor(),
        injector=_FakeInjector(),
        language_mode="auto_en_fa",
        auto_edit_enabled=False,
        on_stage=lambda s, l: stages.append((s, l)),
    )
    assert stages[0][0] == "warming"
    assert out.injected_text == "roy@example.com"
    assert pasted == ["roy@example.com"]

    # 2. Noise-only output skips cleanly without pasting.
    out_noise = run_dictation_pipeline(
        np.zeros(16000, dtype=np.float32),
        stt=_FakeSTT("[BLANK_AUDIO] (music)"),
        editor=_NoEditor(),
        injector=_FakeInjector(),
        language_mode="auto_en_fa",
        auto_edit_enabled=False,
    )
    assert out_noise.skipped is True
    assert len(pasted) == 1

    # 3. Exact verbatim snippet keeps trailing period untouched.
    with Database(":memory:") as db:
        snips = SnippetRepository(db)
        snips.add("my domain", "example.com.", match_mode="exact")
        out_snip = run_dictation_pipeline(
            np.zeros(16000, dtype=np.float32),
            stt=_FakeSTT("my domain"),
            editor=_NoEditor(),
            injector=_FakeInjector(),
            language_mode="auto_en_fa",
            auto_edit_enabled=False,
            snippets_repo=snips,
        )
        assert out_snip.injected_text == "example.com."

    # 4. Cancellation after STT skips pasting.
    calls = {"n": 0}

    def _cancel_after_stt() -> bool:
        calls["n"] += 1
        return calls["n"] >= 2

    out_cancel = run_dictation_pipeline(
        np.zeros(16000, dtype=np.float32),
        stt=_FakeSTT("do not paste me"),
        editor=_NoEditor(),
        injector=_FakeInjector(),
        language_mode="auto_en_fa",
        auto_edit_enabled=False,
        should_cancel=_cancel_after_stt,
    )
    assert out_cancel.cancelled is True
    assert out_cancel.skipped is True
    assert "do not paste me" not in pasted


def test_database_migrates_v3_to_v4_and_history_tab_preserves_stats(tmp_path: Path) -> None:
    db_path = tmp_path / "localflow_v3.db"
    conn = sqlite3.connect(str(db_path))
    conn.executescript(
        """
        CREATE TABLE settings_meta (key TEXT PRIMARY KEY, value TEXT NOT NULL);
        INSERT INTO settings_meta (key, value) VALUES ('schema_version', '3');
        INSERT INTO settings_meta (key, value) VALUES ('tone_rules_seeded', '1');
        CREATE TABLE tone_rules (id INTEGER PRIMARY KEY AUTOINCREMENT, name TEXT NOT NULL, exe_pattern TEXT NOT NULL DEFAULT '', title_pattern TEXT NOT NULL DEFAULT '', tone TEXT NOT NULL, priority INTEGER NOT NULL DEFAULT 100, enabled INTEGER NOT NULL DEFAULT 1, is_builtin INTEGER NOT NULL DEFAULT 0, created_at TEXT NOT NULL);
        CREATE TABLE vocabulary (id INTEGER PRIMARY KEY AUTOINCREMENT, term TEXT NOT NULL, term_norm TEXT NOT NULL UNIQUE, language TEXT NOT NULL DEFAULT 'both', notes TEXT NOT NULL DEFAULT '', enabled INTEGER NOT NULL DEFAULT 1, created_at TEXT NOT NULL);
        CREATE TABLE snippets (id INTEGER PRIMARY KEY AUTOINCREMENT, trigger TEXT NOT NULL, trigger_norm TEXT NOT NULL UNIQUE, expansion TEXT NOT NULL, match_mode TEXT NOT NULL DEFAULT 'exact', enabled INTEGER NOT NULL DEFAULT 1, created_at TEXT NOT NULL, updated_at TEXT NOT NULL);
        CREATE TABLE meetings (id INTEGER PRIMARY KEY AUTOINCREMENT, title TEXT NOT NULL, created_at TEXT NOT NULL, duration_s REAL NOT NULL DEFAULT 0.0, language TEXT NOT NULL DEFAULT 'en', transcript_md TEXT NOT NULL DEFAULT '', summary_md TEXT NOT NULL DEFAULT '', status TEXT NOT NULL DEFAULT 'completed');
        INSERT INTO meetings (title, created_at, duration_s, language, transcript_md, summary_md, status) VALUES ('Standup', '2026-12-20T10:00:00+00:00', 120.0, 'en', 'Hi', 'Summary', 'completed');
        """
    )
    conn.commit()
    conn.close()

    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtCore import Qt
    from PySide6.QtWidgets import QApplication

    from src.ui.settings_window import SettingsWindow

    _ = QApplication.instance() or QApplication([])

    with Database(db_path) as db:
        assert db.get_schema_version() == SCHEMA_VERSION == 4
        # Existing v3 rows must survive migration untouched.
        row = db.connection.execute("SELECT title FROM meetings").fetchone()
        assert row["title"] == "Standup"

        hist = HistoryRepository(db)
        assert hist.add("   ") is None
        e1 = hist.add("One two three four", duration_s=2.0, language="en", mode="raw", app_exe="Code.exe")
        e2 = hist.add("سلام من می\u200cخواهم تست کنم", duration_s=3.0, language="fa", mode="ai", app_exe="Discord.exe")
        assert e1 is not None and e2 is not None
        assert len(hist.list_entries(query="سلام")) == 1

        win = SettingsWindow(
            config=AppConfig(),
            tone_repo=ToneRulesRepository(db),
            vocab_repo=VocabularyRepository(db),
            snippets_repo=SnippetRepository(db),
            history_repo=hist,
            mic_lister=lambda: [],
            loopback_lister=lambda: [],
            startup_getter=lambda: False,
            startup_setter=lambda _v: True,
        )
        assert win.tabs.count() == 7
        assert win.history_table.rowCount() == 2
        assert "9 words" in win.hist_words_label.text()

        # Selecting Farsi entry switches preview pane to RTL.
        win.history_table.selectRow(0)
        win._on_history_selection_changed()
        assert win.hist_preview.layoutDirection() == Qt.LayoutDirection.RightToLeft

        # Deleting & clearing history MUST keep lifetime dictation_stats counters.
        win._delete_selected_history()
        assert win.history_table.rowCount() == 1
        assert "9 words" in win.hist_words_label.text()

        win._clear_history()
        assert win.history_table.rowCount() == 0
        stats = hist.get_stats()
        assert stats.total_dictations == 2
        assert stats.total_words == 9
        assert stats.estimated_time_saved_s > 0
        win.close()
