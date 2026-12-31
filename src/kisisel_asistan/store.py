"""SQLite storage: conversations, running summaries, notes and reminders.

One file, no server. Every method opens a short-lived connection so the CLI, the HTTP server and
tests can share the same database safely.
"""

from __future__ import annotations

import json
import sqlite3
import uuid
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

SCHEMA = """
CREATE TABLE IF NOT EXISTS sessions (
    id TEXT PRIMARY KEY,
    title TEXT NOT NULL DEFAULT '',
    summary TEXT NOT NULL DEFAULT '',
    summarized_upto INTEGER NOT NULL DEFAULT 0,
    created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS messages (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id TEXT NOT NULL REFERENCES sessions(id),
    role TEXT NOT NULL,
    content TEXT NOT NULL,
    meta TEXT NOT NULL DEFAULT '{}',
    created_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_messages_session ON messages(session_id, id);
CREATE TABLE IF NOT EXISTS notes (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    text TEXT NOT NULL,
    tags TEXT NOT NULL DEFAULT '',
    created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS reminders (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    text TEXT NOT NULL,
    due_at TEXT NOT NULL,
    done INTEGER NOT NULL DEFAULT 0,
    created_at TEXT NOT NULL
);
"""


def _now() -> str:
    return datetime.now().isoformat(timespec="seconds")


@dataclass
class Message:
    id: int
    role: str
    content: str
    meta: dict
    created_at: str


class Store:
    def __init__(self, path: Path | str):
        self.path = str(path)
        if self.path != ":memory:":
            Path(self.path).parent.mkdir(parents=True, exist_ok=True)
        with self._conn() as c:
            c.executescript(SCHEMA)

    @contextmanager
    def _conn(self):
        conn = sqlite3.connect(self.path)
        conn.row_factory = sqlite3.Row
        try:
            yield conn
            conn.commit()
        finally:
            conn.close()

    # ---- sessions ----------------------------------------------------------
    def create_session(self, title: str = "") -> str:
        sid = uuid.uuid4().hex[:12]
        with self._conn() as c:
            c.execute("INSERT INTO sessions(id, title, created_at) VALUES (?, ?, ?)", (sid, title[:80], _now()))
        return sid

    def session_exists(self, sid: str) -> bool:
        with self._conn() as c:
            return c.execute("SELECT 1 FROM sessions WHERE id = ?", (sid,)).fetchone() is not None

    def list_sessions(self, limit: int = 50) -> list[dict]:
        with self._conn() as c:
            rows = c.execute(
                "SELECT s.id, s.title, s.created_at, COUNT(m.id) AS messages FROM sessions s "
                "LEFT JOIN messages m ON m.session_id = s.id GROUP BY s.id ORDER BY s.created_at DESC LIMIT ?",
                (limit,),
            ).fetchall()
        return [dict(r) for r in rows]

    def set_title(self, sid: str, title: str) -> None:
        with self._conn() as c:
            c.execute("UPDATE sessions SET title = ? WHERE id = ? AND title = ''", (title[:80], sid))

    def get_summary(self, sid: str) -> tuple[str, int]:
        with self._conn() as c:
            row = c.execute("SELECT summary, summarized_upto FROM sessions WHERE id = ?", (sid,)).fetchone()
        return (row["summary"], row["summarized_upto"]) if row else ("", 0)

    def set_summary(self, sid: str, summary: str, upto_message_id: int) -> None:
        with self._conn() as c:
            c.execute(
                "UPDATE sessions SET summary = ?, summarized_upto = ? WHERE id = ?", (summary, upto_message_id, sid)
            )

    # ---- messages ----------------------------------------------------------
    def add_message(self, sid: str, role: str, content: str, meta: dict | None = None) -> int:
        with self._conn() as c:
            cur = c.execute(
                "INSERT INTO messages(session_id, role, content, meta, created_at) VALUES (?, ?, ?, ?, ?)",
                (sid, role, content, json.dumps(meta or {}, ensure_ascii=False), _now()),
            )
            return int(cur.lastrowid)

    def messages(self, sid: str, after_id: int = 0, limit: int | None = None) -> list[Message]:
        """Messages in order. With ``limit``, only the most recent ``limit`` after ``after_id``."""
        with self._conn() as c:
            if limit is None:
                rows = c.execute(
                    "SELECT * FROM messages WHERE session_id = ? AND id > ? ORDER BY id", (sid, after_id)
                ).fetchall()
            else:
                rows = c.execute(
                    "SELECT * FROM (SELECT * FROM messages WHERE session_id = ? AND id > ? ORDER BY id DESC LIMIT ?) "
                    "ORDER BY id",
                    (sid, after_id, limit),
                ).fetchall()
        return [Message(r["id"], r["role"], r["content"], json.loads(r["meta"]), r["created_at"]) for r in rows]

    def count_messages(self, sid: str, after_id: int = 0) -> int:
        with self._conn() as c:
            return c.execute(
                "SELECT COUNT(*) FROM messages WHERE session_id = ? AND id > ?", (sid, after_id)
            ).fetchone()[0]

    # ---- notes -------------------------------------------------------------
    def add_note(self, text: str, tags: str = "") -> int:
        with self._conn() as c:
            cur = c.execute("INSERT INTO notes(text, tags, created_at) VALUES (?, ?, ?)", (text, tags, _now()))
            return int(cur.lastrowid)

    def list_notes(self, query: str | None = None, limit: int = 20) -> list[dict]:
        sql, args = "SELECT * FROM notes", []
        if query:
            sql += " WHERE text LIKE ? OR tags LIKE ?"
            args = [f"%{query}%", f"%{query}%"]
        sql += " ORDER BY id DESC LIMIT ?"
        args.append(limit)
        with self._conn() as c:
            return [dict(r) for r in c.execute(sql, args).fetchall()]

    # ---- reminders -----------------------------------------------------------
    def add_reminder(self, text: str, due_at: datetime) -> int:
        with self._conn() as c:
            cur = c.execute(
                "INSERT INTO reminders(text, due_at, created_at) VALUES (?, ?, ?)",
                (text, due_at.isoformat(timespec="minutes"), _now()),
            )
            return int(cur.lastrowid)

    def list_reminders(self, include_done: bool = False, due_before: datetime | None = None) -> list[dict]:
        sql, args = "SELECT * FROM reminders WHERE 1=1", []
        if not include_done:
            sql += " AND done = 0"
        if due_before is not None:
            sql += " AND due_at <= ?"
            args.append(due_before.isoformat(timespec="minutes"))
        sql += " ORDER BY due_at"
        with self._conn() as c:
            return [dict(r) for r in c.execute(sql, args).fetchall()]

    def complete_reminder(self, reminder_id: int) -> bool:
        with self._conn() as c:
            return c.execute("UPDATE reminders SET done = 1 WHERE id = ? AND done = 0", (reminder_id,)).rowcount == 1
