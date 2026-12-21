"""Unit tests for Phase 4 custom vocabulary repository and pipeline wiring."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from src.storage.cli import build_parser as build_storage_cli_parser
from src.storage.database import Database
from src.storage.vocabulary import VocabularyRepository
from src.ui.app import run_dictation_pipeline


def test_vocabulary_crud_zwnj_and_uniqueness() -> None:
    with Database(":memory:") as db:
        repo = VocabularyRepository(db)
        assert repo.build_whisper_prompt() is None

        e1 = repo.add("LocalFlow", language="en", notes="Project name")
        e2 = repo.add("می\u200cخواهم", language="fa")
        e3 = repo.add("PySide6", language="both")

        # Case-insensitive duplicate rejected while original casing is preserved.
        with pytest.raises(ValueError, match="already exists"):
            repo.add("localflow")
        with pytest.raises(ValueError, match="empty"):
            repo.add("   ")
        with pytest.raises(ValueError, match="Unsupported"):
            repo.add("term", language="de")

        assert e1.term == "LocalFlow"
        assert e2.term == "می\u200cخواهم"
        assert e3.language == "both"

        assert repo.get_prompt_terms("en") == ["LocalFlow", "PySide6"]
        assert repo.get_prompt_terms("fa") == ["می\u200cخواهم", "PySide6"]
        assert repo.get_prompt_terms(None) == ["LocalFlow", "می\u200cخواهم", "PySide6"]

        assert repo.set_enabled("LocalFlow", False) is True
        assert repo.get_prompt_terms("en") == ["PySide6"]

        assert repo.remove(e2.id) is True
        assert repo.remove("nonexistent") is False
        assert len(repo.list_entries()) == 2


def test_whisper_prompt_respects_max_chars_cap() -> None:
    with Database(":memory:") as db:
        repo = VocabularyRepository(db)
        for i in range(40):
            repo.add(f"CustomTermNumber{i:02d}")

        prompt = repo.build_whisper_prompt(max_chars=80)
        assert prompt is not None
        assert len(prompt) <= 80
        assert "CustomTermNumber00" in prompt


def test_pipeline_injects_vocab_in_both_raw_and_ai_modes_plus_tone() -> None:
    with Database(":memory:") as db:
        vocab_repo = VocabularyRepository(db)
        vocab_repo.add("LocalFlow", language="en")
        vocab_repo.add("می\u200cخواهم", language="fa")
        vocab_repo.add("FastAPI", language="both")

        stt_prompts: list[str | None] = []
        editor_calls: list[dict[str, object]] = []
        injected: list[str] = []

        class _FakeSTT:
            def transcribe(
                self,
                audio: object,
                *,
                language_mode: str,
                initial_prompt: str | None = None,
            ) -> SimpleNamespace:
                stt_prompts.append(initial_prompt)
                return SimpleNamespace(skipped=False, text="hey using localflow with fastapi", language="en")

        class _FakeEditor:
            def edit(self, raw_text: str, **kwargs: object) -> SimpleNamespace:
                editor_calls.append({"raw": raw_text, **kwargs})
                return SimpleNamespace(
                    text="Hey, using LocalFlow with FastAPI!",
                    used_fallback=False,
                    fallback_reason=None,
                )

        class _FakeInjector:
            def inject_text(self, text: str) -> bool:
                injected.append(text)
                return True

        # 1. RAW mode (auto_edit_enabled=False): Whisper STILL gets custom vocabulary, LLM bypassed!
        out_raw = run_dictation_pipeline(
            b"audio",
            stt=_FakeSTT(),
            editor=_FakeEditor(),
            injector=_FakeInjector(),
            language_mode="auto_en_fa",
            auto_edit_enabled=False,
            tone="casual",
            tone_rule="Discord",
            vocabulary_repo=vocab_repo,
        )
        assert out_raw.auto_edit_used is False
        assert out_raw.tone == "casual"
        assert stt_prompts[0] == "LocalFlow, می\u200cخواهم, FastAPI"
        assert editor_calls == []
        assert injected[0] == "hey using localflow with fastapi"

        # 2. AI mode (auto_edit_enabled=True): BOTH Whisper AND AutoEditor receive vocab + tone!
        out_ai = run_dictation_pipeline(
            b"audio",
            stt=_FakeSTT(),
            editor=_FakeEditor(),
            injector=_FakeInjector(),
            language_mode="en",
            auto_edit_enabled=True,
            tone="casual",
            tone_rule="Discord",
            vocabulary_repo=vocab_repo,
        )
        assert out_ai.auto_edit_used is True
        assert stt_prompts[1] == "LocalFlow, FastAPI"
        assert len(editor_calls) == 1
        assert editor_calls[0]["tone"] == "casual"
        assert editor_calls[0]["vocabulary"] == ["LocalFlow", "FastAPI"]
        assert injected[1] == "Hey, using LocalFlow with FastAPI!"


def test_storage_cli_parser_commands() -> None:
    parser = build_storage_cli_parser()
    a1 = parser.parse_args(["vocab", "add", "LocalFlow", "--lang", "en"])
    assert (a1.section, a1.action, a1.term, a1.lang) == ("vocab", "add", "LocalFlow", "en")

    a2 = parser.parse_args(["tones", "add", "MyApp", "--tone", "casual", "--exe", "myapp.exe"])
    assert (a2.section, a2.action, a2.tone, a2.exe) == ("tones", "add", "casual", "myapp.exe")

    a3 = parser.parse_args(["active", "--delay", "2"])
    assert (a3.section, a3.delay) == ("active", 2.0)
