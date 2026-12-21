"""Unit tests for Phase 5 Voice Snippets (DB v1->v2 migration, EN/FA matching, pipeline)."""

from __future__ import annotations

import sqlite3
from pathlib import Path
from types import SimpleNamespace

import pytest

from src.llm.prompts import build_edit_messages
from src.llm.snippet_matcher import match_snippets, normalize_for_match, restore_placeholders
from src.storage.cli import build_parser as build_storage_cli_parser
from src.storage.database import SCHEMA_VERSION, Database
from src.storage.snippets import SnippetRepository
from src.storage.tone_rules import ToneRulesRepository
from src.storage.vocabulary import VocabularyRepository
from src.ui.app import run_dictation_pipeline


def test_database_migrates_v1_to_v2_non_destructively(tmp_path: Path) -> None:
    db_file = tmp_path / "legacy_v1.db"
    # Build a genuine v1 database populated with custom tone rule and vocabulary term.
    conn = sqlite3.connect(str(db_file))
    conn.executescript(
        """
        CREATE TABLE settings_meta (key TEXT PRIMARY KEY, value TEXT NOT NULL);
        CREATE TABLE tone_rules (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            name TEXT NOT NULL, exe_pattern TEXT NOT NULL DEFAULT '',
            title_pattern TEXT NOT NULL DEFAULT '', tone TEXT NOT NULL,
            priority INTEGER NOT NULL DEFAULT 100, enabled INTEGER NOT NULL DEFAULT 1,
            is_builtin INTEGER NOT NULL DEFAULT 0, created_at TEXT NOT NULL
        );
        CREATE TABLE vocabulary (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            term TEXT NOT NULL, term_norm TEXT NOT NULL UNIQUE,
            language TEXT NOT NULL DEFAULT 'both', notes TEXT NOT NULL DEFAULT '',
            enabled INTEGER NOT NULL DEFAULT 1, created_at TEXT NOT NULL
        );
        INSERT INTO settings_meta (key, value) VALUES ('schema_version', '1');
        INSERT INTO settings_meta (key, value) VALUES ('tone_rules_seeded', '1');
        INSERT INTO tone_rules (name, exe_pattern, title_pattern, tone, priority, enabled, is_builtin, created_at)
            VALUES ('CustomApp', 'custom.exe', '', 'casual', 5, 1, 0, '2026-12-20T00:00:00+00:00');
        INSERT INTO vocabulary (term, term_norm, language, notes, enabled, created_at)
            VALUES ('LocalFlow', 'localflow', 'en', 'Keep me', 1, '2026-12-20T00:00:00+00:00');
        """
    )
    conn.commit()
    conn.close()

    with Database(db_file) as db:
        assert db.get_schema_version() == SCHEMA_VERSION
        assert db.get_schema_version() >= 2
        # Existing v1 data MUST remain intact.
        tones = ToneRulesRepository(db).list_rules()
        assert [t.name for t in tones] == ["CustomApp"]
        vocab = VocabularyRepository(db).list_entries()
        assert [v.term for v in vocab] == ["LocalFlow"]
        # New v2 snippets table is ready.
        repo = SnippetRepository(db)
        entry = repo.add("my link", "https://example.com")
        assert entry.match_mode == "exact"


def test_snippet_repository_crud_and_arabic_persian_uniqueness() -> None:
    with Database(":memory:") as db:
        repo = SnippetRepository(db)
        s1 = repo.add("insert my calendar link", "https://cal.example.com/ar", match_mode="exact")
        s2 = repo.add("لینک تقویم", "https://cal.example.com/fa", match_mode="inline")

        # Duplicate detection spans case, punctuation, and Arabic ي/ك variants.
        with pytest.raises(ValueError, match="already exists"):
            repo.add("Insert My Calendar Link.", "https://dup.example.com")
        with pytest.raises(ValueError, match="already exists"):
            repo.add("لينك تقويم!", "https://dup.example.com")
        with pytest.raises(ValueError, match="empty"):
            repo.add("   ", "text")
        with pytest.raises(ValueError, match="Unsupported"):
            repo.add("valid", "text", match_mode="fuzzy")

        updated = repo.update(s1.id, expansion="https://cal.example.com/updated", match_mode="inline")
        assert updated.expansion == "https://cal.example.com/updated"
        assert updated.match_mode == "inline"

        assert repo.set_enabled(s2.id, False) is True
        assert len(repo.list_entries(enabled_only=True)) == 1
        assert repo.remove("لينك تقويم") is True
        assert repo.remove(9999) is False


def test_normalize_and_match_en_fa_punctuation_arabic_and_zwnj() -> None:
    assert normalize_for_match("  Insert My, Calendar Link?! ") == "insert my calendar link"
    assert normalize_for_match("لينك تقويم، لطفا؟") == "لینک تقویم لطفا"
    assert normalize_for_match("می\u200cخوام آدرس!") == "می خوام آدرس"

    with Database(":memory:") as db:
        repo = SnippetRepository(db)
        repo.add("insert my calendar link", "https://cal.example.com", match_mode="exact")
        repo.add("لینک تقویم من", "https://cal.example.com/fa", match_mode="exact")
        repo.add("my email", "me@example.com", match_mode="inline")
        repo.add("my email address", "primary@example.com", match_mode="inline")
        repo.add("می\u200cخوام آدرس", "123 Main St\nSuite 4", match_mode="inline")
        repo.add("cal", "SHOULD_NOT_MATCH_PARTIAL", match_mode="inline")

        snips = repo.list_entries(enabled_only=True)

        # Full-utterance exact matches (EN + FA with Arabic ي/ك and punctuation).
        m1 = match_snippets("  Insert my calendar link.  ", snips)
        assert m1.mode == "exact"
        assert m1.exact_expansion == "https://cal.example.com"

        m2 = match_snippets("لينك تقويم من؟", snips)
        assert m2.mode == "exact"
        assert m2.exact_expansion == "https://cal.example.com/fa"

        # Inline longest-match-first + no partial word match on "calendar".
        m3 = match_snippets("please check the calendar and send my email address!", snips)
        assert m3.mode == "inline"
        assert "__SNIPPET_0__" in m3.text_for_llm
        assert m3.placeholders["__SNIPPET_0__"] == "primary@example.com"
        assert "calendar" in m3.text_for_llm

        # ZWNJ-free compact Farsi match ("میخوام آدرس" -> trigger "می‌خوام آدرس").
        m4 = match_snippets("لطفا میخوام آدرس رو بفرست", snips)
        assert m4.mode == "inline"
        assert m4.placeholders["__SNIPPET_0__"] == "123 Main St\nSuite 4"

        # Windows backslashes in expansion must insert literally (no re.error).
        restored, missing = restore_placeholders(
            "Path is __snippet_0__.",
            {"__SNIPPET_0__": r"C:\Users\demo\1\notes"},
        )
        assert missing == []
        assert restored == r"Path is C:\Users\demo\1\notes."


def test_pipeline_exact_bypass_and_inline_placeholder_protection() -> None:
    with Database(":memory:") as db:
        repo = SnippetRepository(db)
        repo.add("insert my calendar link", "https://cal.example.com/exact\nLine 2", match_mode="exact")
        repo.add("my repo link", "https://github.com/user/LocalFlow", match_mode="inline")

        editor_inputs: list[str] = []
        injected: list[str] = []

        class _FakeInjector:
            def inject_text(self, text: str) -> bool:
                injected.append(text)
                return True

        class _FakeEditor:
            def __init__(self, reply: str | None = None, *, fallback: bool = False) -> None:
                self.reply = reply
                self.fallback = fallback

            def edit(self, raw_text: str, **kwargs: object) -> SimpleNamespace:
                editor_inputs.append(raw_text)
                text = raw_text if self.reply is None else self.reply
                return SimpleNamespace(
                    text=text,
                    used_fallback=self.fallback,
                    fallback_reason=("offline" if self.fallback else None),
                )

        def _stt_returning(text: str, lang: str = "en") -> object:
            return SimpleNamespace(
                transcribe=lambda *a, **k: SimpleNamespace(skipped=False, text=text, language=lang)
            )

        # 1. Exact snippet in AI mode STILL bypasses AutoEditor completely!
        out_exact = run_dictation_pipeline(
            b"a",
            stt=_stt_returning("Insert my calendar link."),
            editor=_FakeEditor(),
            injector=_FakeInjector(),
            language_mode="auto_en_fa",
            auto_edit_enabled=True,
            snippets_repo=repo,
        )
        assert editor_inputs == []
        assert out_exact.snippet_mode == "exact"
        assert out_exact.auto_edit_used is False
        assert out_exact.injected_text == "https://cal.example.com/exact\nLine 2"

        # 2. Inline snippet in AI mode sends __SNIPPET_0__ (NOT URL!) and restores verbatim.
        out_inline_ai = run_dictation_pipeline(
            b"a",
            stt=_stt_returning("um check out my repo link please"),
            editor=_FakeEditor(reply="Check out __SNIPPET_0__, please."),
            injector=_FakeInjector(),
            language_mode="auto_en_fa",
            auto_edit_enabled=True,
            snippets_repo=repo,
        )
        assert editor_inputs[-1] == "um check out __SNIPPET_0__ please"
        assert "https://" not in editor_inputs[-1]
        assert out_inline_ai.snippet_mode == "inline"
        assert out_inline_ai.injected_text == "Check out https://github.com/user/LocalFlow, please."
        assert out_inline_ai.used_fallback is False

        # 3. LLM drops __SNIPPET_0__ -> safe fallback preserves exact URL!
        out_dropped = run_dictation_pipeline(
            b"a",
            stt=_stt_returning("check my repo link"),
            editor=_FakeEditor(reply="Check my link."),
            injector=_FakeInjector(),
            language_mode="auto_en_fa",
            auto_edit_enabled=True,
            snippets_repo=repo,
        )
        assert out_dropped.used_fallback is True
        assert "snippet_token_dropped" in (out_dropped.fallback_reason or "")
        assert out_dropped.injected_text == "check https://github.com/user/LocalFlow"

        # 4. Inline snippet in RAW mode expands verbatim with zero LLM call!
        prev_calls = len(editor_inputs)
        out_raw = run_dictation_pipeline(
            b"a",
            stt=_stt_returning("check my repo link"),
            editor=_FakeEditor(),
            injector=_FakeInjector(),
            language_mode="auto_en_fa",
            auto_edit_enabled=False,
            snippets_repo=repo,
        )
        assert len(editor_inputs) == prev_calls
        assert out_raw.injected_text == "check https://github.com/user/LocalFlow"

        # 5. Offline LLM fallback still restores inline placeholder verbatim.
        out_offline = run_dictation_pipeline(
            b"a",
            stt=_stt_returning("check my repo link"),
            editor=_FakeEditor(reply=None, fallback=True),
            injector=_FakeInjector(),
            language_mode="auto_en_fa",
            auto_edit_enabled=True,
            snippets_repo=repo,
        )
        assert out_offline.used_fallback is True
        assert out_offline.injected_text == "check https://github.com/user/LocalFlow"


def test_prompts_add_placeholder_hint_only_when_needed_and_cli_parser() -> None:
    normal_msgs = build_edit_messages("hello world")
    assert "__SNIPPET_N__" not in normal_msgs[0]["content"]

    snip_msgs = build_edit_messages("check __SNIPPET_0__ please")
    assert "__SNIPPET_N__" in snip_msgs[0]["content"]

    parser = build_storage_cli_parser()
    a1 = parser.parse_args(["snippets", "add", "my link", "https://example.com", "--mode", "inline"])
    assert (a1.section, a1.action, a1.trigger, a1.mode) == ("snippets", "add", "my link", "inline")

    a2 = parser.parse_args(["snippets", "test", "check my link"])
    assert (a2.section, a2.action, a2.utterance) == ("snippets", "test", "check my link")
