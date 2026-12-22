"""SQLite-backed app/title-to-tone rules repository and context matcher."""

from __future__ import annotations

import sqlite3
from dataclasses import dataclass

from src.llm.prompts import ToneProfile
from src.storage.database import Database, utc_now_iso
from src.win32.active_window import ActiveWindowInfo

VALID_TONES: frozenset[str] = frozenset({"default", "casual", "professional", "technical"})


@dataclass(frozen=True)
class ToneRule:
    """Rule mapping a Windows executable and/or browser title pattern to a tone."""

    id: int
    name: str
    exe_pattern: str
    title_pattern: str
    tone: ToneProfile
    priority: int
    enabled: bool
    is_builtin: bool
    created_at: str


@dataclass(frozen=True)
class ToneMatch:
    """Resolved tone context produced from an ``ActiveWindowInfo`` snapshot."""

    tone: ToneProfile
    rule_name: str
    exe_name: str
    window_title: str
    matched_by: str  # "exe", "title", "exe+title", or "default"


def _row_to_rule(row: sqlite3.Row) -> ToneRule:
    return ToneRule(
        id=int(row["id"]),
        name=str(row["name"]),
        exe_pattern=str(row["exe_pattern"]),
        title_pattern=str(row["title_pattern"]),
        tone=str(row["tone"]),  # type: ignore[arg-type]
        priority=int(row["priority"]),
        enabled=bool(row["enabled"]),
        is_builtin=bool(row["is_builtin"]),
        created_at=str(row["created_at"]),
    )


def _split_patterns(raw: str) -> list[str]:
    return [part.strip().lower() for part in raw.split(",") if part.strip()]


def _normalize_tone(tone: str) -> ToneProfile:
    cleaned = tone.strip().lower()
    if cleaned not in VALID_TONES:
        raise ValueError(f"Unsupported tone '{tone}'. Allowed: {', '.join(sorted(VALID_TONES))}.")
    return cleaned  # type: ignore[return-value]


class ToneRulesRepository:
    """CRUD and deterministic matching for context-aware tone adaptation."""

    def __init__(self, db: Database) -> None:
        self._db = db

    def list_rules(self, *, enabled_only: bool = False) -> list[ToneRule]:
        where = "WHERE enabled = 1" if enabled_only else ""
        sql = f"SELECT * FROM tone_rules {where} ORDER BY priority ASC, id ASC"
        with self._db.lock:
            rows = self._db.connection.execute(sql).fetchall()
        return [_row_to_rule(r) for r in rows]

    def add_rule(
        self,
        name: str,
        *,
        tone: str,
        exe_pattern: str = "",
        title_pattern: str = "",
        priority: int = 10,
        enabled: bool = True,
    ) -> ToneRule:
        clean_name = name.strip()
        if not clean_name:
            raise ValueError("Tone rule name cannot be empty.")
        clean_exe = exe_pattern.strip()
        clean_title = title_pattern.strip()
        if not clean_exe and not clean_title:
            raise ValueError("Provide at least one exe_pattern or title_pattern.")
        norm_tone = _normalize_tone(tone)
        now = utc_now_iso()

        with self._db.lock:
            cur = self._db.connection.execute(
                """
                INSERT INTO tone_rules
                    (name, exe_pattern, title_pattern, tone, priority, enabled, is_builtin, created_at)
                VALUES (?, ?, ?, ?, ?, ?, 0, ?)
                """,
                (clean_name, clean_exe, clean_title, norm_tone, int(priority), 1 if enabled else 0, now),
            )
            self._db.connection.commit()
            row = self._db.connection.execute(
                "SELECT * FROM tone_rules WHERE id = ?",
                (cur.lastrowid,),
            ).fetchone()
        return _row_to_rule(row)

    def update_rule(
        self,
        rule_id: int,
        *,
        name: str | None = None,
        tone: str | None = None,
        exe_pattern: str | None = None,
        title_pattern: str | None = None,
        priority: int | None = None,
        enabled: bool | None = None,
    ) -> ToneRule:
        with self._db.lock:
            existing_row = self._db.connection.execute(
                "SELECT * FROM tone_rules WHERE id = ?",
                (int(rule_id),),
            ).fetchone()
            if existing_row is None:
                raise ValueError(f"Tone rule ID {rule_id} not found.")
            existing = _row_to_rule(existing_row)
            new_name = existing.name if name is None else name.strip()
            if not new_name:
                raise ValueError("Tone rule name cannot be empty.")
            new_exe = existing.exe_pattern if exe_pattern is None else exe_pattern.strip()
            new_title = existing.title_pattern if title_pattern is None else title_pattern.strip()
            if not new_exe and not new_title:
                raise ValueError("Provide at least one exe_pattern or title_pattern.")
            new_tone = existing.tone if tone is None else _normalize_tone(tone)
            new_priority = existing.priority if priority is None else int(priority)
            new_enabled = existing.enabled if enabled is None else bool(enabled)

            self._db.connection.execute(
                """
                UPDATE tone_rules
                SET name = ?, exe_pattern = ?, title_pattern = ?,
                    tone = ?, priority = ?, enabled = ?
                WHERE id = ?
                """,
                (
                    new_name,
                    new_exe,
                    new_title,
                    new_tone,
                    new_priority,
                    1 if new_enabled else 0,
                    int(rule_id),
                ),
            )
            self._db.connection.commit()
            updated = self._db.connection.execute(
                "SELECT * FROM tone_rules WHERE id = ?",
                (int(rule_id),),
            ).fetchone()
        return _row_to_rule(updated)

    def set_enabled(self, rule_id: int, enabled: bool) -> bool:
        with self._db.lock:
            cur = self._db.connection.execute(
                "UPDATE tone_rules SET enabled = ? WHERE id = ?",
                (1 if enabled else 0, int(rule_id)),
            )
            self._db.connection.commit()
            return cur.rowcount > 0

    def remove_rule(self, rule_id: int) -> bool:
        with self._db.lock:
            cur = self._db.connection.execute("DELETE FROM tone_rules WHERE id = ?", (int(rule_id),))
            self._db.connection.commit()
            return cur.rowcount > 0

    def match_tone(self, window: ActiveWindowInfo) -> ToneMatch:
        """Resolve the highest-priority enabled tone rule matching ``window``."""
        exe_low = window.exe_name.strip().lower()
        title_low = window.window_title.strip().lower()

        for rule in self.list_rules(enabled_only=True):
            exe_pats = _split_patterns(rule.exe_pattern)
            title_pats = _split_patterns(rule.title_pattern)

            exe_matched = False
            if exe_pats:
                if not exe_low:
                    continue
                exe_matched = any(p == "*" or exe_low == p for p in exe_pats)
                if not exe_matched:
                    continue

            title_matched = False
            if title_pats:
                # Title-only rules (e.g., "gmail", "whatsapp") apply to browsers only so
                # code editors opening files like `gmail_client.py` stay Technical.
                if not exe_pats and not window.is_browser:
                    continue
                if not title_low:
                    continue
                title_matched = any(p in title_low for p in title_pats)
                if not title_matched:
                    continue

            if exe_matched and title_matched:
                matched_by = "exe+title"
            elif exe_matched:
                matched_by = "exe"
            elif title_matched:
                matched_by = "title"
            else:
                continue

            return ToneMatch(
                tone=rule.tone,
                rule_name=rule.name,
                exe_name=window.exe_name,
                window_title=window.window_title,
                matched_by=matched_by,
            )

        return ToneMatch(
            tone="default",
            rule_name="Default",
            exe_name=window.exe_name,
            window_title=window.window_title,
            matched_by="default",
        )
