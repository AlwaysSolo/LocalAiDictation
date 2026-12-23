"""SQLite repository for text-only dictation history and lifetime usage stats.

Privacy-first: stores ONLY the final transcript and lightweight metadata
(never writes dictation WAV audio files to disk). Deleting or clearing history
preserves aggregate lifetime counters in ``dictation_stats``.
"""

from __future__ import annotations

from dataclasses import dataclass

from src.storage.database import Database, utc_now_iso

_TYPING_BASELINE_WPM = 40.0


@dataclass(frozen=True)
class HistoryEntry:
    """One completed dictation stored in ``dictation_history``."""

    id: int
    created_at: str
    transcript: str
    word_count: int
    duration_s: float
    language: str
    mode: str
    tone: str
    app_exe: str
    model: str


@dataclass(frozen=True)
class HistoryStats:
    """Aggregate lifetime usage counters derived from ``dictation_stats``."""

    total_dictations: int = 0
    total_words: int = 0
    total_duration_s: float = 0.0
    estimated_time_saved_s: float = 0.0
    avg_wpm: float = 0.0


class HistoryRepository:
    """Thread-safe CRUD, search, and stats over ``dictation_history`` & ``dictation_stats``."""

    def __init__(self, db: Database) -> None:
        self._db = db

    @staticmethod
    def _row_to_entry(row: object) -> HistoryEntry:
        return HistoryEntry(
            id=int(row["id"]),  # type: ignore[index]
            created_at=str(row["created_at"]),  # type: ignore[index]
            transcript=str(row["transcript"]),  # type: ignore[index]
            word_count=int(row["word_count"]),  # type: ignore[index]
            duration_s=float(row["duration_s"]),  # type: ignore[index]
            language=str(row["language"]),  # type: ignore[index]
            mode=str(row["mode"]),  # type: ignore[index]
            tone=str(row["tone"]),  # type: ignore[index]
            app_exe=str(row["app_exe"]),  # type: ignore[index]
            model=str(row["model"]),  # type: ignore[index]
        )

    def add(
        self,
        transcript: str,
        *,
        duration_s: float = 0.0,
        language: str = "en",
        mode: str = "raw",
        tone: str = "default",
        app_exe: str = "",
        model: str = "",
    ) -> HistoryEntry | None:
        """Record a non-empty dictation transcript and mirror counters into ``dictation_stats``."""
        cleaned = transcript.strip()
        if not cleaned:
            return None
        word_count = len(cleaned.split())
        dur = max(0.0, float(duration_s))
        now = utc_now_iso()
        with self._db.lock:
            cur = self._db.connection.execute(
                """
                INSERT INTO dictation_history
                    (created_at, transcript, word_count, duration_s, language, mode, tone, app_exe, model)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (now, cleaned, word_count, dur, language, mode, tone, app_exe, model),
            )
            entry_id = int(cur.lastrowid)
            self._db.connection.execute(
                """
                INSERT INTO dictation_stats (created_at, word_count, duration_s)
                VALUES (?, ?, ?)
                """,
                (now, word_count, dur),
            )
            self._db.connection.commit()
        return HistoryEntry(
            id=entry_id,
            created_at=now,
            transcript=cleaned,
            word_count=word_count,
            duration_s=dur,
            language=language,
            mode=mode,
            tone=tone,
            app_exe=app_exe,
            model=model,
        )

    def list_entries(self, *, query: str = "", limit: int = 200) -> list[HistoryEntry]:
        """Return history entries newest-first, optionally filtered by substring match."""
        q = query.strip()
        lim = max(1, min(1000, int(limit)))
        with self._db.lock:
            if q:
                like = f"%{q}%"
                rows = self._db.connection.execute(
                    """
                    SELECT * FROM dictation_history
                    WHERE transcript LIKE ? OR app_exe LIKE ? OR language LIKE ? OR mode LIKE ?
                    ORDER BY id DESC
                    LIMIT ?
                    """,
                    (like, like, like, like, lim),
                ).fetchall()
            else:
                rows = self._db.connection.execute(
                    "SELECT * FROM dictation_history ORDER BY id DESC LIMIT ?",
                    (lim,),
                ).fetchall()
        return [self._row_to_entry(r) for r in rows]

    def delete(self, entry_id: int) -> bool:
        """Delete one history item while preserving lifetime counters in ``dictation_stats``."""
        with self._db.lock:
            cur = self._db.connection.execute(
                "DELETE FROM dictation_history WHERE id = ?",
                (int(entry_id),),
            )
            self._db.connection.commit()
            return cur.rowcount > 0

    def clear(self) -> int:
        """Clear all history entries while preserving lifetime counters in ``dictation_stats``."""
        with self._db.lock:
            cur = self._db.connection.execute("DELETE FROM dictation_history")
            self._db.connection.commit()
            return int(cur.rowcount or 0)

    def get_stats(self) -> HistoryStats:
        """Compute lifetime dictation stats vs a 40 WPM typing baseline."""
        with self._db.lock:
            row = self._db.connection.execute(
                """
                SELECT COUNT(*) AS cnt,
                       COALESCE(SUM(word_count), 0) AS words,
                       COALESCE(SUM(duration_s), 0.0) AS dur
                FROM dictation_stats
                """
            ).fetchone()
        cnt = int(row["cnt"]) if row else 0
        words = int(row["words"]) if row else 0
        dur = float(row["dur"]) if row else 0.0
        typing_time_s = (words / _TYPING_BASELINE_WPM) * 60.0 if words > 0 else 0.0
        saved_s = max(0.0, typing_time_s - dur)
        avg_wpm = (words / (dur / 60.0)) if dur > 0.5 and words > 0 else 0.0
        return HistoryStats(
            total_dictations=cnt,
            total_words=words,
            total_duration_s=dur,
            estimated_time_saved_s=saved_s,
            avg_wpm=avg_wpm,
        )
