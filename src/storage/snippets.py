"""SQLite-backed Voice Snippets repository (exact & inline expansions)."""

from __future__ import annotations

import sqlite3
from dataclasses import dataclass

from src.llm.snippet_matcher import MatchMode, normalize_for_match
from src.storage.database import Database, utc_now_iso

_VALID_MATCH_MODES = frozenset({"exact", "inline"})


@dataclass(frozen=True)
class SnippetEntry:
    """User-defined spoken trigger mapped to a verbatim expansion block."""

    id: int
    trigger: str
    expansion: str
    match_mode: MatchMode
    enabled: bool
    created_at: str
    updated_at: str


def _row_to_entry(row: sqlite3.Row) -> SnippetEntry:
    return SnippetEntry(
        id=int(row["id"]),
        trigger=str(row["trigger"]),
        expansion=str(row["expansion"]),
        match_mode=str(row["match_mode"]),  # type: ignore[arg-type]
        enabled=bool(row["enabled"]),
        created_at=str(row["created_at"]),
        updated_at=str(row["updated_at"]),
    )


def _normalize_mode(mode: str) -> MatchMode:
    cleaned = mode.strip().lower()
    if cleaned not in _VALID_MATCH_MODES:
        raise ValueError(f"Unsupported snippet match_mode '{mode}'. Use: exact, inline.")
    return cleaned  # type: ignore[return-value]


class SnippetRepository:
    """CRUD manager for SQLite ``snippets`` table."""

    def __init__(self, db: Database) -> None:
        self._db = db

    def add(
        self,
        trigger: str,
        expansion: str,
        *,
        match_mode: str = "exact",
        enabled: bool = True,
    ) -> SnippetEntry:
        clean_trigger = trigger.strip()
        if not clean_trigger:
            raise ValueError("Snippet trigger cannot be empty.")
        trigger_norm = normalize_for_match(clean_trigger)
        if not trigger_norm:
            raise ValueError("Snippet trigger must contain letters or digits.")
        if not expansion or not expansion.strip():
            raise ValueError("Snippet expansion cannot be empty.")
        mode = _normalize_mode(match_mode)
        now = utc_now_iso()

        with self._db.lock:
            try:
                cur = self._db.connection.execute(
                    """
                    INSERT INTO snippets
                        (trigger, trigger_norm, expansion, match_mode, enabled, created_at, updated_at)
                    VALUES (?, ?, ?, ?, ?, ?, ?)
                    """,
                    (clean_trigger, trigger_norm, expansion, mode, 1 if enabled else 0, now, now),
                )
                self._db.connection.commit()
            except sqlite3.IntegrityError as exc:
                raise ValueError(f"Snippet trigger '{clean_trigger}' already exists.") from exc
            row = self._db.connection.execute(
                "SELECT * FROM snippets WHERE id = ?",
                (cur.lastrowid,),
            ).fetchone()
        return _row_to_entry(row)

    def get_by_id(self, snippet_id: int) -> SnippetEntry | None:
        with self._db.lock:
            row = self._db.connection.execute(
                "SELECT * FROM snippets WHERE id = ?",
                (int(snippet_id),),
            ).fetchone()
        return _row_to_entry(row) if row is not None else None

    def list_entries(
        self,
        *,
        enabled_only: bool = False,
        match_mode: str | None = None,
    ) -> list[SnippetEntry]:
        clauses: list[str] = []
        params: list[object] = []
        if enabled_only:
            clauses.append("enabled = 1")
        if match_mode is not None:
            clauses.append("match_mode = ?")
            params.append(_normalize_mode(match_mode))
        where = ("WHERE " + " AND ".join(clauses)) if clauses else ""
        sql = f"SELECT * FROM snippets {where} ORDER BY id ASC"
        with self._db.lock:
            rows = self._db.connection.execute(sql, params).fetchall()
        return [_row_to_entry(r) for r in rows]

    def update(
        self,
        snippet_id: int,
        *,
        trigger: str | None = None,
        expansion: str | None = None,
        match_mode: str | None = None,
        enabled: bool | None = None,
    ) -> SnippetEntry:
        existing = self.get_by_id(snippet_id)
        if existing is None:
            raise ValueError(f"Snippet ID {snippet_id} not found.")

        new_trigger = existing.trigger if trigger is None else trigger.strip()
        if not new_trigger:
            raise ValueError("Snippet trigger cannot be empty.")
        new_norm = normalize_for_match(new_trigger)
        if not new_norm:
            raise ValueError("Snippet trigger must contain letters or digits.")
        new_expansion = existing.expansion if expansion is None else expansion
        if not new_expansion or not new_expansion.strip():
            raise ValueError("Snippet expansion cannot be empty.")
        new_mode = existing.match_mode if match_mode is None else _normalize_mode(match_mode)
        new_enabled = existing.enabled if enabled is None else bool(enabled)
        now = utc_now_iso()

        with self._db.lock:
            try:
                self._db.connection.execute(
                    """
                    UPDATE snippets
                    SET trigger = ?, trigger_norm = ?, expansion = ?,
                        match_mode = ?, enabled = ?, updated_at = ?
                    WHERE id = ?
                    """,
                    (
                        new_trigger,
                        new_norm,
                        new_expansion,
                        new_mode,
                        1 if new_enabled else 0,
                        now,
                        int(snippet_id),
                    ),
                )
                self._db.connection.commit()
            except sqlite3.IntegrityError as exc:
                raise ValueError(f"Snippet trigger '{new_trigger}' already exists.") from exc
            row = self._db.connection.execute(
                "SELECT * FROM snippets WHERE id = ?",
                (int(snippet_id),),
            ).fetchone()
        return _row_to_entry(row)

    def set_enabled(self, trigger_or_id: str | int, enabled: bool) -> bool:
        with self._db.lock:
            if isinstance(trigger_or_id, int):
                cur = self._db.connection.execute(
                    "UPDATE snippets SET enabled = ?, updated_at = ? WHERE id = ?",
                    (1 if enabled else 0, utc_now_iso(), trigger_or_id),
                )
            else:
                cur = self._db.connection.execute(
                    "UPDATE snippets SET enabled = ?, updated_at = ? WHERE trigger_norm = ?",
                    (1 if enabled else 0, utc_now_iso(), normalize_for_match(trigger_or_id)),
                )
            self._db.connection.commit()
            return cur.rowcount > 0

    def remove(self, trigger_or_id: str | int) -> bool:
        with self._db.lock:
            if isinstance(trigger_or_id, int):
                cur = self._db.connection.execute(
                    "DELETE FROM snippets WHERE id = ?",
                    (trigger_or_id,),
                )
            else:
                cur = self._db.connection.execute(
                    "DELETE FROM snippets WHERE trigger_norm = ?",
                    (normalize_for_match(trigger_or_id),),
                )
            self._db.connection.commit()
            return cur.rowcount > 0
