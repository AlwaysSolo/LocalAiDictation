"""SQLite-backed Custom Vocabulary repository feeding Whisper and Ollama prompts."""

from __future__ import annotations

import sqlite3
from dataclasses import dataclass
from typing import Literal

from src.storage.database import Database, utc_now_iso

VocabLanguage = Literal["both", "en", "fa"]
_VALID_VOCAB_LANGS = frozenset({"both", "en", "fa"})


@dataclass(frozen=True)
class VocabularyEntry:
    """Single user-defined dictionary term (English, Farsi, or bilingual)."""

    id: int
    term: str
    language: VocabLanguage
    notes: str
    enabled: bool
    created_at: str


def _row_to_entry(row: sqlite3.Row) -> VocabularyEntry:
    return VocabularyEntry(
        id=int(row["id"]),
        term=str(row["term"]),
        language=str(row["language"]),  # type: ignore[arg-type]
        notes=str(row["notes"]),
        enabled=bool(row["enabled"]),
        created_at=str(row["created_at"]),
    )


def _normalize_lang(language: str) -> VocabLanguage:
    cleaned = language.strip().lower()
    if cleaned not in _VALID_VOCAB_LANGS:
        raise ValueError(f"Unsupported vocabulary language '{language}'. Use: both, en, fa.")
    return cleaned  # type: ignore[return-value]


class VocabularyRepository:
    """CRUD and prompt-building helpers for custom EN/FA terminology."""

    def __init__(self, db: Database) -> None:
        self._db = db

    def add(
        self,
        term: str,
        *,
        language: str = "both",
        notes: str = "",
        enabled: bool = True,
    ) -> VocabularyEntry:
        """Add a custom dictionary term (preserves exact casing and Farsi ZWNJ)."""
        clean_term = term.strip()
        if not clean_term:
            raise ValueError("Vocabulary term cannot be empty.")
        lang = _normalize_lang(language)
        term_norm = clean_term.casefold()
        now = utc_now_iso()

        with self._db.lock:
            try:
                cur = self._db.connection.execute(
                    """
                    INSERT INTO vocabulary (term, term_norm, language, notes, enabled, created_at)
                    VALUES (?, ?, ?, ?, ?, ?)
                    """,
                    (clean_term, term_norm, lang, notes.strip(), 1 if enabled else 0, now),
                )
                self._db.connection.commit()
            except sqlite3.IntegrityError as exc:
                raise ValueError(f"Vocabulary term '{clean_term}' already exists.") from exc
            row = self._db.connection.execute(
                "SELECT * FROM vocabulary WHERE id = ?",
                (cur.lastrowid,),
            ).fetchone()
        return _row_to_entry(row)

    def list_entries(
        self,
        *,
        enabled_only: bool = False,
        language: str | None = None,
    ) -> list[VocabularyEntry]:
        clauses: list[str] = []
        params: list[object] = []
        if enabled_only:
            clauses.append("enabled = 1")
        if language in ("en", "fa"):
            clauses.append("(language = 'both' OR language = ?)")
            params.append(language)
        where = ("WHERE " + " AND ".join(clauses)) if clauses else ""
        sql = f"SELECT * FROM vocabulary {where} ORDER BY id ASC"
        with self._db.lock:
            rows = self._db.connection.execute(sql, params).fetchall()
        return [_row_to_entry(r) for r in rows]

    def set_enabled(self, term_or_id: str | int, enabled: bool) -> bool:
        with self._db.lock:
            if isinstance(term_or_id, int):
                cur = self._db.connection.execute(
                    "UPDATE vocabulary SET enabled = ? WHERE id = ?",
                    (1 if enabled else 0, term_or_id),
                )
            else:
                cur = self._db.connection.execute(
                    "UPDATE vocabulary SET enabled = ? WHERE term_norm = ?",
                    (1 if enabled else 0, term_or_id.strip().casefold()),
                )
            self._db.connection.commit()
            return cur.rowcount > 0

    def remove(self, term_or_id: str | int) -> bool:
        with self._db.lock:
            if isinstance(term_or_id, int):
                cur = self._db.connection.execute("DELETE FROM vocabulary WHERE id = ?", (term_or_id,))
            else:
                cur = self._db.connection.execute(
                    "DELETE FROM vocabulary WHERE term_norm = ?",
                    (term_or_id.strip().casefold(),),
                )
            self._db.connection.commit()
            return cur.rowcount > 0

    def get_prompt_terms(self, language: str | None = None, *, limit: int = 40) -> list[str]:
        """Return enabled terms applicable to ``language`` (or all if ``auto_en_fa``/None)."""
        lang_filter = language if language in ("en", "fa") else None
        entries = self.list_entries(enabled_only=True, language=lang_filter)
        return [entry.term for entry in entries[: max(0, limit)]]

    def build_whisper_prompt(
        self,
        language: str | None = None,
        *,
        max_chars: int = 400,
    ) -> str | None:
        """Build a concise comma-separated ``initial_prompt`` safe for Whisper's 224-token limit."""
        terms = self.get_prompt_terms(language=language, limit=60)
        if not terms:
            return None

        chosen: list[str] = []
        used = 0
        for term in terms:
            addition = len(term) if not chosen else len(term) + 2  # ", "
            if used + addition > max_chars:
                break
            chosen.append(term)
            used += addition

        return ", ".join(chosen) if chosen else None
