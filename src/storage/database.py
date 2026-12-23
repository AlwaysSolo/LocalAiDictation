"""Thread-safe local SQLite database manager (schema v4)."""

from __future__ import annotations

import sqlite3
import threading
from datetime import UTC, datetime
from pathlib import Path

from src.storage.config import DEFAULT_DB_PATH

SCHEMA_VERSION = 4

_SCHEMA_V1_SQL = """
CREATE TABLE IF NOT EXISTS settings_meta (
    key TEXT PRIMARY KEY,
    value TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS tone_rules (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    name TEXT NOT NULL,
    exe_pattern TEXT NOT NULL DEFAULT '',
    title_pattern TEXT NOT NULL DEFAULT '',
    tone TEXT NOT NULL,
    priority INTEGER NOT NULL DEFAULT 100,
    enabled INTEGER NOT NULL DEFAULT 1,
    is_builtin INTEGER NOT NULL DEFAULT 0,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS vocabulary (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    term TEXT NOT NULL,
    term_norm TEXT NOT NULL UNIQUE,
    language TEXT NOT NULL DEFAULT 'both',
    notes TEXT NOT NULL DEFAULT '',
    enabled INTEGER NOT NULL DEFAULT 1,
    created_at TEXT NOT NULL
);
"""

_SCHEMA_V2_SQL = """
CREATE TABLE IF NOT EXISTS snippets (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    trigger TEXT NOT NULL,
    trigger_norm TEXT NOT NULL UNIQUE,
    expansion TEXT NOT NULL,
    match_mode TEXT NOT NULL DEFAULT 'exact',
    enabled INTEGER NOT NULL DEFAULT 1,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);
"""

_SCHEMA_V3_SQL = """
CREATE TABLE IF NOT EXISTS meetings (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    title TEXT NOT NULL,
    created_at TEXT NOT NULL,
    duration_s REAL NOT NULL DEFAULT 0.0,
    language TEXT NOT NULL DEFAULT 'en',
    transcript_md TEXT NOT NULL DEFAULT '',
    summary_md TEXT NOT NULL DEFAULT '',
    status TEXT NOT NULL DEFAULT 'completed'
);
"""

_SCHEMA_V3_FTS_SQL = """
CREATE VIRTUAL TABLE IF NOT EXISTS meetings_fts USING fts5(
    title,
    transcript_md,
    summary_md,
    content='meetings',
    content_rowid='id'
);

CREATE TRIGGER IF NOT EXISTS meetings_ai AFTER INSERT ON meetings BEGIN
    INSERT INTO meetings_fts(rowid, title, transcript_md, summary_md)
    VALUES (new.id, new.title, new.transcript_md, new.summary_md);
END;

CREATE TRIGGER IF NOT EXISTS meetings_ad AFTER DELETE ON meetings BEGIN
    INSERT INTO meetings_fts(meetings_fts, rowid, title, transcript_md, summary_md)
    VALUES ('delete', old.id, old.title, old.transcript_md, old.summary_md);
END;

CREATE TRIGGER IF NOT EXISTS meetings_au AFTER UPDATE ON meetings BEGIN
    INSERT INTO meetings_fts(meetings_fts, rowid, title, transcript_md, summary_md)
    VALUES ('delete', old.id, old.title, old.transcript_md, old.summary_md);
    INSERT INTO meetings_fts(rowid, title, transcript_md, summary_md)
    VALUES (new.id, new.title, new.transcript_md, new.summary_md);
END;
"""

_SCHEMA_V4_SQL = """
CREATE TABLE IF NOT EXISTS dictation_history (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    created_at TEXT NOT NULL,
    transcript TEXT NOT NULL,
    word_count INTEGER NOT NULL DEFAULT 0,
    duration_s REAL NOT NULL DEFAULT 0.0,
    language TEXT NOT NULL DEFAULT 'en',
    mode TEXT NOT NULL DEFAULT 'raw',
    tone TEXT NOT NULL DEFAULT 'default',
    app_exe TEXT NOT NULL DEFAULT '',
    model TEXT NOT NULL DEFAULT ''
);

CREATE TABLE IF NOT EXISTS dictation_stats (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    created_at TEXT NOT NULL,
    word_count INTEGER NOT NULL DEFAULT 0,
    duration_s REAL NOT NULL DEFAULT 0.0
);
"""

# (name, exe_pattern, title_pattern, tone, priority)
DEFAULT_TONE_RULES: tuple[tuple[str, str, str, str, int], ...] = (
    # Technical (highest specificity so coding apps beat browser title heuristics).
    ("VS Code", "code.exe", "", "technical", 10),
    ("Cursor", "cursor.exe", "", "technical", 10),
    ("PyCharm", "pycharm64.exe,pycharm.exe", "", "technical", 10),
    ("Windows Terminal", "windowsterminal.exe,powershell.exe,pwsh.exe,cmd.exe", "", "technical", 15),
    ("GitHub Web", "", "github", "technical", 35),
    ("GitLab Web", "", "gitlab", "technical", 35),
    ("Stack Overflow Web", "", "stack overflow", "technical", 35),
    # Casual chat apps (desktop + browser web apps).
    ("WhatsApp", "whatsapp.root.exe,whatsapp.exe", "", "casual", 20),
    ("Discord", "discord.exe", "", "casual", 20),
    ("Slack", "slack.exe", "", "casual", 20),
    ("Telegram", "telegram.exe", "", "casual", 20),
    ("WhatsApp Web", "", "whatsapp", "casual", 40),
    ("Discord Web", "", "discord", "casual", 40),
    ("Slack Web", "", "slack", "casual", 40),
    ("Telegram Web", "", "telegram", "casual", 40),
    # Professional email/docs apps (desktop + browser web apps).
    ("Outlook", "outlook.exe,olk.exe", "", "professional", 25),
    ("Microsoft Word", "winword.exe", "", "professional", 25),
    ("Microsoft Teams", "ms-teams.exe,teams.exe", "", "professional", 25),
    ("Gmail Web", "", "gmail", "professional", 45),
    ("Outlook Web", "", "outlook", "professional", 45),
    ("LinkedIn Web", "", "linkedin", "professional", 45),
)


def utc_now_iso() -> str:
    """Return an ISO-8601 UTC timestamp string."""
    return datetime.now(UTC).isoformat()


class Database:
    """Manages LocalFlow's local SQLite connection, schema migrations, and seeding."""

    def __init__(self, path: Path | str = DEFAULT_DB_PATH) -> None:
        self._raw_path = str(path)
        self._is_memory = self._raw_path == ":memory:"
        if not self._is_memory:
            Path(self._raw_path).parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._conn = sqlite3.connect(self._raw_path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._has_meetings_fts = False
        self.initialize()

    @property
    def lock(self) -> threading.RLock:
        return self._lock

    @property
    def connection(self) -> sqlite3.Connection:
        return self._conn

    @property
    def path(self) -> str:
        return self._raw_path

    @property
    def has_meetings_fts(self) -> bool:
        return self._has_meetings_fts

    def _ensure_meetings_fts_locked(self) -> bool:
        try:
            self._conn.executescript(_SCHEMA_V3_FTS_SQL)
            return True
        except sqlite3.OperationalError:
            return False

    def initialize(self) -> None:
        """Apply incremental SQLite migrations (v1 -> v2 -> v3 -> v4) non-destructively."""
        with self._lock:
            if not self._is_memory:
                self._conn.execute("PRAGMA journal_mode=WAL;")
            self._conn.execute("PRAGMA foreign_keys=ON;")
            self._conn.executescript(_SCHEMA_V1_SQL)

            version_row = self._conn.execute(
                "SELECT value FROM settings_meta WHERE key = 'schema_version'"
            ).fetchone()
            current_version = int(version_row["value"]) if version_row is not None else 1

            if version_row is None:
                self._conn.execute(
                    "INSERT INTO settings_meta (key, value) VALUES ('schema_version', '1')"
                )

            if current_version < 2:
                self._conn.executescript(_SCHEMA_V2_SQL)
                self._conn.execute(
                    "INSERT OR REPLACE INTO settings_meta (key, value) VALUES ('schema_version', '2')"
                )
                current_version = 2

            if current_version < 3:
                self._conn.executescript(_SCHEMA_V3_SQL)
                self._has_meetings_fts = self._ensure_meetings_fts_locked()
                self._conn.execute(
                    "INSERT OR REPLACE INTO settings_meta (key, value) VALUES ('schema_version', '3')"
                )
                current_version = 3
            else:
                row = self._conn.execute(
                    "SELECT name FROM sqlite_master WHERE type = 'table' AND name = 'meetings_fts'"
                ).fetchone()
                self._has_meetings_fts = row is not None

            if current_version < 4:
                self._conn.executescript(_SCHEMA_V4_SQL)
                self._conn.execute(
                    "INSERT OR REPLACE INTO settings_meta (key, value) VALUES ('schema_version', '4')"
                )
                current_version = 4

            seeded_row = self._conn.execute(
                "SELECT value FROM settings_meta WHERE key = 'tone_rules_seeded'"
            ).fetchone()
            if seeded_row is None:
                now = utc_now_iso()
                self._conn.executemany(
                    """
                    INSERT INTO tone_rules
                        (name, exe_pattern, title_pattern, tone, priority, enabled, is_builtin, created_at)
                    VALUES (?, ?, ?, ?, ?, 1, 1, ?)
                    """,
                    [(n, exe, title, tone, prio, now) for n, exe, title, tone, prio in DEFAULT_TONE_RULES],
                )
                self._conn.execute(
                    "INSERT INTO settings_meta (key, value) VALUES ('tone_rules_seeded', '1')"
                )
            self._conn.commit()

    def get_schema_version(self) -> int:
        with self._lock:
            row = self._conn.execute(
                "SELECT value FROM settings_meta WHERE key = 'schema_version'"
            ).fetchone()
            return int(row["value"]) if row is not None else 0

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    def __enter__(self) -> Database:
        return self

    def __exit__(self, exc_type: object, exc: object, tb: object) -> None:
        self.close()
