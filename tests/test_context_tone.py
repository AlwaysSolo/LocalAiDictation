"""Unit tests for Phase 4 active window capture, tone adaptation, and config persistence."""

from __future__ import annotations

from pathlib import Path

import pytest

from src.storage.config import AppConfig, load_config, save_config
from src.storage.database import SCHEMA_VERSION, Database
from src.storage.tone_rules import ToneRulesRepository
from src.win32.active_window import ActiveWindowInfo, capture_active_window, is_browser_exe


def test_capture_active_window_normal_browser_and_error_fallback() -> None:
    info = capture_active_window(
        get_hwnd=lambda: 101,
        get_title=lambda hwnd: "Inbox - Gmail - Google Chrome",
        get_pid=lambda hwnd: 4242,
        get_exe_name=lambda pid: "chrome.exe",
    )
    assert info == ActiveWindowInfo(
        hwnd=101,
        pid=4242,
        exe_name="chrome.exe",
        window_title="Inbox - Gmail - Google Chrome",
        is_browser=True,
    )
    assert is_browser_exe("msedge.exe") is True
    assert is_browser_exe("Code.exe") is False

    # Zero HWND or exceptions must degrade cleanly without crashing.
    assert capture_active_window(get_hwnd=lambda: 0) == ActiveWindowInfo()

    def _boom() -> int:
        raise RuntimeError("win32 error")

    assert capture_active_window(get_hwnd=_boom) == ActiveWindowInfo()


@pytest.mark.parametrize(
    ("exe_name", "title", "expected_tone"),
    [
        ("WhatsApp.Root.exe", "WhatsApp", "casual"),
        ("Discord.exe", "#general | Discord", "casual"),
        ("Slack.exe", "Slack - Engineering", "casual"),
        ("Telegram.exe", "Telegram", "casual"),
        ("OUTLOOK.EXE", "Inbox - Outlook", "professional"),
        ("WINWORD.EXE", "Report.docx - Word", "professional"),
        ("ms-teams.exe", "Weekly Sync | Microsoft Teams", "professional"),
        ("Code.exe", "app.py - LocalFlow - Visual Studio Code", "technical"),
        ("WindowsTerminal.exe", "PowerShell", "technical"),
        ("pycharm64.exe", "LocalFlow – whisper_service.py", "technical"),
        # Browser tab heuristics:
        ("chrome.exe", "Inbox (3) - you@example.com - Gmail", "professional"),
        ("msedge.exe", "Outlook Web - Mail", "professional"),
        ("brave.exe", "Feed | LinkedIn", "professional"),
        ("chrome.exe", "WhatsApp Web", "casual"),
        ("firefox.exe", "Discord | Friends", "casual"),
        ("chrome.exe", "Pull requests · LocalFlow · GitHub", "technical"),
        ("chrome.exe", "Example Domain - Google Chrome", "default"),
        # Crucial false-positive guard: VS Code editing gmail_client.py MUST stay technical!
        ("Code.exe", "gmail_client.py - Visual Studio Code", "technical"),
        ("notepad.exe", "Untitled - Notepad", "default"),
    ],
)
def test_seeded_tone_rules_mapping_and_browser_guard(
    exe_name: str,
    title: str,
    expected_tone: str,
) -> None:
    with Database(":memory:") as db:
        repo = ToneRulesRepository(db)
        win = ActiveWindowInfo(
            hwnd=1,
            pid=1,
            exe_name=exe_name,
            window_title=title,
            is_browser=is_browser_exe(exe_name),
        )
        match = repo.match_tone(win)
        assert match.tone == expected_tone


def test_tone_rules_seed_once_and_crud_priority(tmp_path: Path) -> None:
    db_file = tmp_path / "localflow.db"
    with Database(db_file) as db:
        assert db.get_schema_version() == SCHEMA_VERSION
        repo = ToneRulesRepository(db)
        initial_count = len(repo.list_rules())
        assert initial_count >= 15

        # Add a high-priority override rule for Notion.
        custom = repo.add_rule("Notion Notes", tone="professional", exe_pattern="notion.exe", priority=5)
        assert repo.match_tone(ActiveWindowInfo(exe_name="Notion.exe", window_title="Roadmap")).tone == "professional"

        # Disable override -> falls back to default.
        assert repo.set_enabled(custom.id, False) is True
        assert repo.match_tone(ActiveWindowInfo(exe_name="Notion.exe", window_title="Roadmap")).tone == "default"

        # Delete every rule, then re-open DB -> built-ins must NOT resurrect.
        for r in repo.list_rules():
            repo.remove_rule(r.id)
        assert repo.list_rules() == []

    with Database(db_file) as db2:
        assert ToneRulesRepository(db2).list_rules() == []


def test_app_config_round_trip_corrupt_and_invalid_fallbacks(tmp_path: Path) -> None:
    cfg_path = tmp_path / "data" / "config.json"
    # Missing file yields defaults.
    assert load_config(cfg_path) == AppConfig()

    custom = AppConfig(
        profile="fast_gpu",
        language_mode="fa",
        hotkey="ctrl+alt+space",
        hotkey_mode="toggle",
        auto_edit_enabled=False,
        clipboard_restore_delay_ms=250,
    )
    save_config(custom, cfg_path)
    loaded = load_config(cfg_path)
    assert loaded == custom

    # Corrupt JSON falls back cleanly to defaults.
    cfg_path.write_text("{not valid json", encoding="utf-8")
    assert load_config(cfg_path) == AppConfig()

    # Invalid enum values sanitize safely.
    cfg_path.write_text('{"profile":"invalid","language_mode":"fr","clipboard_restore_delay_ms":-5,"unknown_key":1}', encoding="utf-8")
    sanitized = load_config(cfg_path)
    assert sanitized.profile == "eco"
    assert sanitized.language_mode == "auto_en_fa"
    assert sanitized.clipboard_restore_delay_ms == 0
