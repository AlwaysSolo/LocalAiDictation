"""SQLite repository and Markdown export helpers for AI Meeting Notetaker records."""

from __future__ import annotations

import re
import sqlite3
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from src.storage.database import Database, utc_now_iso

MeetingStatus = Literal[
    "recording",
    "transcribing",
    "summarizing",
    "completed",
    "transcript_only",
    "error",
]

_VALID_STATUSES = frozenset(
    {"recording", "transcribing", "summarizing", "completed", "transcript_only", "error"}
)
_FTS_TOKEN_RE = re.compile(r"[^\s\"'()*^:]+")


@dataclass(frozen=True)
class MeetingRecord:
    """Single saved meeting note stored in the SQLite ``meetings`` table."""

    id: int
    title: str
    created_at: str
    duration_s: float
    language: str
    transcript_md: str
    summary_md: str
    status: str


def _row_to_meeting(row: sqlite3.Row) -> MeetingRecord:
    return MeetingRecord(
        id=int(row["id"]),
        title=str(row["title"]),
        created_at=str(row["created_at"]),
        duration_s=float(row["duration_s"]),
        language=str(row["language"]),
        transcript_md=str(row["transcript_md"]),
        summary_md=str(row["summary_md"]),
        status=str(row["status"]),
    )


def format_duration(seconds: float) -> str:
    """Format duration seconds as ``MM:SS`` or ``HH:MM:SS``."""
    total = max(0, int(round(seconds)))
    hours, remainder = divmod(total, 3600)
    minutes, secs = divmod(remainder, 60)
    if hours > 0:
        return f"{hours:02d}:{minutes:02d}:{secs:02d}"
    return f"{minutes:02d}:{secs:02d}"


def _build_fts_query(raw_query: str) -> str:
    """Convert arbitrary EN/FA search text into safe quoted FTS5 prefix tokens."""
    tokens: list[str] = []
    for tok in _FTS_TOKEN_RE.findall(raw_query):
        cleaned = tok.replace('"', "").strip()
        if cleaned:
            tokens.append(f'"{cleaned}"*')
    return " ".join(tokens)


def format_meeting_markdown(meeting: MeetingRecord) -> str:
    """Render a standalone exportable Markdown document for a saved meeting."""
    lang_label = "Farsi (fa)" if meeting.language == "fa" else "English (en)"
    summary_body = (
        meeting.summary_md.strip()
        if meeting.summary_md.strip()
        else "_No summary generated yet._"
    )
    transcript_body = (
        meeting.transcript_md.strip()
        if meeting.transcript_md.strip()
        else "_No speech detected._"
    )
    return (
        f"# {meeting.title}\n\n"
        f"- **Date (UTC):** {meeting.created_at}\n"
        f"- **Duration:** {format_duration(meeting.duration_s)}\n"
        f"- **Language:** {lang_label}\n"
        f"- **Status:** {meeting.status}\n\n"
        f"## Summary\n\n{summary_body}\n\n"
        f"## Transcript\n\n{transcript_body}\n"
    )


class MeetingRepository:
    """Thread-safe CRUD and full-text search over saved meeting notes."""

    def __init__(self, db: Database) -> None:
        self._db = db

    def create(
        self,
        title: str,
        *,
        duration_s: float = 0.0,
        language: str = "en",
        transcript_md: str = "",
        summary_md: str = "",
        status: MeetingStatus | str = "completed",
        created_at: str | None = None,
    ) -> MeetingRecord:
        clean_title = title.strip()
        if not clean_title:
            raise ValueError("Meeting title cannot be empty.")
        clean_status = status if status in _VALID_STATUSES else "completed"
        clean_lang = language if language in ("en", "fa") else "en"
        ts = created_at or utc_now_iso()

        with self._db.lock:
            cur = self._db.connection.execute(
                """
                INSERT INTO meetings
                    (title, created_at, duration_s, language, transcript_md, summary_md, status)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    clean_title,
                    ts,
                    max(0.0, float(duration_s)),
                    clean_lang,
                    transcript_md,
                    summary_md,
                    clean_status,
                ),
            )
            self._db.connection.commit()
            row_id = int(cur.lastrowid)
        record = self.get_by_id(row_id)
        assert record is not None
        return record

    def get_by_id(self, meeting_id: int) -> MeetingRecord | None:
        with self._db.lock:
            row = self._db.connection.execute(
                "SELECT * FROM meetings WHERE id = ?",
                (int(meeting_id),),
            ).fetchone()
        return _row_to_meeting(row) if row is not None else None

    def list_meetings(self, *, limit: int = 200) -> list[MeetingRecord]:
        with self._db.lock:
            rows = self._db.connection.execute(
                "SELECT * FROM meetings ORDER BY created_at DESC, id DESC LIMIT ?",
                (max(1, int(limit)),),
            ).fetchall()
        return [_row_to_meeting(r) for r in rows]

    def search(self, query: str, *, limit: int = 200) -> list[MeetingRecord]:
        """Search title, transcript, and summary via FTS5 with safe ``LIKE`` fallback."""
        cleaned = query.strip()
        if not cleaned:
            return self.list_meetings(limit=limit)

        max_rows = max(1, int(limit))
        if self._db.has_meetings_fts:
            fts_query = _build_fts_query(cleaned)
            if fts_query:
                try:
                    with self._db.lock:
                        rows = self._db.connection.execute(
                            """
                            SELECT m.*
                            FROM meetings_fts f
                            JOIN meetings m ON m.id = f.rowid
                            WHERE meetings_fts MATCH ?
                            ORDER BY m.created_at DESC, m.id DESC
                            LIMIT ?
                            """,
                            (fts_query, max_rows),
                        ).fetchall()
                    return [_row_to_meeting(r) for r in rows]
                except sqlite3.OperationalError:
                    pass

        like_pattern = f"%{cleaned}%"
        with self._db.lock:
            rows = self._db.connection.execute(
                """
                SELECT * FROM meetings
                WHERE title LIKE ? OR transcript_md LIKE ? OR summary_md LIKE ?
                ORDER BY created_at DESC, id DESC
                LIMIT ?
                """,
                (like_pattern, like_pattern, like_pattern, max_rows),
            ).fetchall()
        return [_row_to_meeting(r) for r in rows]

    def update(
        self,
        meeting_id: int,
        *,
        title: str | None = None,
        duration_s: float | None = None,
        language: str | None = None,
        transcript_md: str | None = None,
        summary_md: str | None = None,
        status: MeetingStatus | str | None = None,
    ) -> MeetingRecord:
        existing = self.get_by_id(meeting_id)
        if existing is None:
            raise ValueError(f"Meeting id {meeting_id} not found.")

        new_title = existing.title if title is None else title.strip()
        if not new_title:
            raise ValueError("Meeting title cannot be empty.")
        new_duration = existing.duration_s if duration_s is None else max(0.0, float(duration_s))
        new_lang = existing.language if language is None else (language if language in ("en", "fa") else "en")
        new_transcript = existing.transcript_md if transcript_md is None else transcript_md
        new_summary = existing.summary_md if summary_md is None else summary_md
        new_status = existing.status if status is None else (status if status in _VALID_STATUSES else existing.status)

        with self._db.lock:
            self._db.connection.execute(
                """
                UPDATE meetings
                SET title = ?, duration_s = ?, language = ?, transcript_md = ?, summary_md = ?, status = ?
                WHERE id = ?
                """,
                (new_title, new_duration, new_lang, new_transcript, new_summary, new_status, int(meeting_id)),
            )
            self._db.connection.commit()
        updated = self.get_by_id(meeting_id)
        assert updated is not None
        return updated

    def delete(self, meeting_id: int) -> bool:
        with self._db.lock:
            cur = self._db.connection.execute(
                "DELETE FROM meetings WHERE id = ?",
                (int(meeting_id),),
            )
            self._db.connection.commit()
            return cur.rowcount > 0

    def export_markdown(self, meeting_id: int, out_path: Path | str) -> Path:
        """Write a meeting note as a UTF-8 Markdown file."""
        meeting = self.get_by_id(meeting_id)
        if meeting is None:
            raise ValueError(f"Meeting id {meeting_id} not found.")
        dest = Path(out_path)
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text(format_meeting_markdown(meeting), encoding="utf-8")
        return dest
