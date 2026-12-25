"""SQLite persistence for conversations, tasks, and notes.

The store owns application data only. It does not store model weights, secrets,
or arbitrary files. All SQL values are parameterized.
"""

from __future__ import annotations

import sqlite3
import threading
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


SCHEMA_VERSION = 1
MAX_NOTE_CONTENT = 20_000
MAX_TASK_TITLE = 300
MAX_MESSAGE_CONTENT = 20_000


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _id() -> str:
    return str(uuid.uuid4())


class SQLiteStore:
    """Small thread-safe SQLite repository for the single-user V1 runtime."""

    def __init__(self, database: str | Path = ":memory:") -> None:
        self._lock = threading.RLock()
        self._connection = sqlite3.connect(
            str(database), check_same_thread=False, isolation_level=None
        )
        self._connection.row_factory = sqlite3.Row
        self._connection.execute("PRAGMA foreign_keys = ON")
        self._connection.execute("PRAGMA busy_timeout = 5000")
        if str(database) != ":memory:":
            self._connection.execute("PRAGMA journal_mode = WAL")
        self._initialize()

    def close(self) -> None:
        with self._lock:
            self._connection.close()

    def _initialize(self) -> None:
        with self._lock:
            version = self._connection.execute("PRAGMA user_version").fetchone()[0]
            if version > SCHEMA_VERSION:
                raise RuntimeError("Database schema is newer than this Duo runtime.")
            if version == SCHEMA_VERSION:
                return
            self._connection.executescript(
                """
                BEGIN;
                CREATE TABLE IF NOT EXISTS conversations (
                    id TEXT PRIMARY KEY,
                    title TEXT NOT NULL DEFAULT '',
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS messages (
                    id TEXT PRIMARY KEY,
                    conversation_id TEXT NOT NULL REFERENCES conversations(id) ON DELETE CASCADE,
                    role TEXT NOT NULL CHECK(role IN ('system','user','assistant','tool')),
                    content TEXT NOT NULL,
                    sequence INTEGER NOT NULL,
                    created_at TEXT NOT NULL,
                    UNIQUE(conversation_id, sequence)
                );
                CREATE INDEX IF NOT EXISTS idx_messages_conversation_sequence
                    ON messages(conversation_id, sequence);
                CREATE TABLE IF NOT EXISTS tasks (
                    id TEXT PRIMARY KEY,
                    title TEXT NOT NULL,
                    details TEXT NOT NULL DEFAULT '',
                    status TEXT NOT NULL CHECK(status IN ('open','completed')),
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    completed_at TEXT
                );
                CREATE TABLE IF NOT EXISTS notes (
                    id TEXT PRIMARY KEY,
                    title TEXT NOT NULL,
                    content TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );
                PRAGMA user_version = 1;
                COMMIT;
                """
            )

    def create_conversation(self, title: str = "") -> dict[str, Any]:
        if len(title) > 200:
            raise ValueError("Conversation title is too long.")
        now, conversation_id = _now(), _id()
        with self._lock:
            self._connection.execute(
                "INSERT INTO conversations(id,title,created_at,updated_at) VALUES(?,?,?,?)",
                (conversation_id, title.strip(), now, now),
            )
            return self.get_conversation(conversation_id)

    def get_conversation(self, conversation_id: str) -> dict[str, Any] | None:
        with self._lock:
            row = self._connection.execute(
                "SELECT * FROM conversations WHERE id = ?", (conversation_id,)
            ).fetchone()
            return dict(row) if row else None

    def list_conversations(self, limit: int = 50) -> list[dict[str, Any]]:
        limit = _bounded_limit(limit)
        with self._lock:
            rows = self._connection.execute(
                "SELECT * FROM conversations ORDER BY updated_at DESC LIMIT ?", (limit,)
            ).fetchall()
            return [dict(row) for row in rows]

    def append_message(self, conversation_id: str, role: str, content: str) -> dict[str, Any]:
        if role not in {"system", "user", "assistant", "tool"}:
            raise ValueError("Unsupported message role.")
        if not isinstance(content, str) or not content.strip() or len(content) > MAX_MESSAGE_CONTENT:
            raise ValueError("Message content must be non-empty and within the size limit.")
        now, message_id = _now(), _id()
        with self._lock:
            self._connection.execute("BEGIN IMMEDIATE")
            try:
                exists = self._connection.execute(
                    "SELECT 1 FROM conversations WHERE id = ?", (conversation_id,)
                ).fetchone()
                if not exists:
                    raise KeyError("Conversation not found.")
                sequence = self._connection.execute(
                    "SELECT COALESCE(MAX(sequence), 0) + 1 FROM messages WHERE conversation_id = ?",
                    (conversation_id,),
                ).fetchone()[0]
                self._connection.execute(
                    "INSERT INTO messages(id,conversation_id,role,content,sequence,created_at) VALUES(?,?,?,?,?,?)",
                    (message_id, conversation_id, role, content, sequence, now),
                )
                self._connection.execute(
                    "UPDATE conversations SET updated_at = ? WHERE id = ?",
                    (now, conversation_id),
                )
                self._connection.execute("COMMIT")
            except Exception:
                self._connection.execute("ROLLBACK")
                raise
            row = self._connection.execute(
                "SELECT * FROM messages WHERE id = ?", (message_id,)
            ).fetchone()
            return dict(row)

    def recent_messages(self, conversation_id: str, limit: int = 30) -> list[dict[str, Any]]:
        limit = _bounded_limit(limit, maximum=100)
        with self._lock:
            rows = self._connection.execute(
                """SELECT * FROM (
                    SELECT * FROM messages WHERE conversation_id = ?
                    ORDER BY sequence DESC LIMIT ?
                ) ORDER BY sequence ASC""",
                (conversation_id, limit),
            ).fetchall()
            return [dict(row) for row in rows]

    def delete_conversation(self, conversation_id: str, *, confirmed: bool = False) -> bool:
        if not confirmed:
            raise PermissionError("Conversation deletion requires explicit confirmation.")
        with self._lock:
            cursor = self._connection.execute(
                "DELETE FROM conversations WHERE id = ?", (conversation_id,)
            )
            return cursor.rowcount > 0

    def create_task(self, title: str, details: str = "") -> dict[str, Any]:
        title = _required_text(title, MAX_TASK_TITLE, "Task title")
        if len(details) > MAX_NOTE_CONTENT:
            raise ValueError("Task details are too long.")
        now, task_id = _now(), _id()
        with self._lock:
            self._connection.execute(
                "INSERT INTO tasks(id,title,details,status,created_at,updated_at) VALUES(?,?,?,'open',?,?)",
                (task_id, title, details, now, now),
            )
            return self.get_task(task_id)  # type: ignore[return-value]

    def get_task(self, task_id: str) -> dict[str, Any] | None:
        with self._lock:
            row = self._connection.execute("SELECT * FROM tasks WHERE id = ?", (task_id,)).fetchone()
            return dict(row) if row else None

    def list_tasks(self, status: str | None = None, limit: int = 100) -> list[dict[str, Any]]:
        limit = _bounded_limit(limit)
        if status not in {None, "open", "completed"}:
            raise ValueError("Invalid task status.")
        with self._lock:
            if status is None:
                rows = self._connection.execute(
                    "SELECT * FROM tasks ORDER BY created_at DESC LIMIT ?", (limit,)
                ).fetchall()
            else:
                rows = self._connection.execute(
                    "SELECT * FROM tasks WHERE status = ? ORDER BY created_at DESC LIMIT ?",
                    (status, limit),
                ).fetchall()
            return [dict(row) for row in rows]

    def complete_task(self, task_id: str) -> dict[str, Any] | None:
        now = _now()
        with self._lock:
            self._connection.execute(
                "UPDATE tasks SET status='completed', updated_at=?, completed_at=? WHERE id=?",
                (now, now, task_id),
            )
            return self.get_task(task_id)

    def delete_task(self, task_id: str, *, confirmed: bool = False) -> bool:
        if not confirmed:
            raise PermissionError("Task deletion requires explicit confirmation.")
        with self._lock:
            cursor = self._connection.execute("DELETE FROM tasks WHERE id = ?", (task_id,))
            return cursor.rowcount > 0

    def create_note(self, title: str, content: str) -> dict[str, Any]:
        title = _required_text(title, 200, "Note title")
        if not isinstance(content, str) or len(content) > MAX_NOTE_CONTENT:
            raise ValueError("Note content is invalid or too long.")
        now, note_id = _now(), _id()
        with self._lock:
            self._connection.execute(
                "INSERT INTO notes(id,title,content,created_at,updated_at) VALUES(?,?,?,?,?)",
                (note_id, title, content, now, now),
            )
            return self.get_note(note_id)  # type: ignore[return-value]

    def get_note(self, note_id: str) -> dict[str, Any] | None:
        with self._lock:
            row = self._connection.execute("SELECT * FROM notes WHERE id = ?", (note_id,)).fetchone()
            return dict(row) if row else None

    def list_notes(self, limit: int = 100) -> list[dict[str, Any]]:
        limit = _bounded_limit(limit)
        with self._lock:
            rows = self._connection.execute(
                "SELECT * FROM notes ORDER BY updated_at DESC LIMIT ?", (limit,)
            ).fetchall()
            return [dict(row) for row in rows]

    def update_note(self, note_id: str, *, title: str, content: str) -> dict[str, Any] | None:
        title = _required_text(title, 200, "Note title")
        if not isinstance(content, str) or len(content) > MAX_NOTE_CONTENT:
            raise ValueError("Note content is invalid or too long.")
        with self._lock:
            self._connection.execute(
                "UPDATE notes SET title=?, content=?, updated_at=? WHERE id=?",
                (title, content, _now(), note_id),
            )
            return self.get_note(note_id)

    def delete_note(self, note_id: str, *, confirmed: bool = False) -> bool:
        if not confirmed:
            raise PermissionError("Note deletion requires explicit confirmation.")
        with self._lock:
            cursor = self._connection.execute("DELETE FROM notes WHERE id = ?", (note_id,))
            return cursor.rowcount > 0


def _required_text(value: str, maximum: int, label: str) -> str:
    if not isinstance(value, str) or not value.strip() or len(value) > maximum:
        raise ValueError(f"{label} must be non-empty and no longer than {maximum} characters.")
    return value.strip()


def _bounded_limit(value: int, maximum: int = 200) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError("Limit must be a positive integer.")
    return min(value, maximum)
