"""Base SQLite repository for bot_state, commands, errors, and migration introspection."""

from __future__ import annotations

import json
from typing import Any

from src.core.clock import Clock, SystemClock
from src.storage.database import Database


class BaseRepository:
    """Shared persistence primitives used across bot subsystems and CLI."""

    def __init__(self, db: Database, clock: Clock | None = None) -> None:
        self.db = db
        self.clock = clock if clock is not None else SystemClock()

    def get_applied_migrations(self) -> list[tuple[int, str, int]]:
        with self.db.connection() as conn:
            rows = conn.execute(
                "SELECT version, name, applied_ts FROM schema_migrations ORDER BY version ASC;"
            ).fetchall()
        return [(int(r["version"]), str(r["name"]), int(r["applied_ts"])) for r in rows]

    def get_state(self, key: str, default: str | None = None) -> str | None:
        with self.db.connection() as conn:
            row = conn.execute("SELECT value FROM bot_state WHERE key = ?;", (key,)).fetchone()
        if row is None:
            return default
        return str(row["value"])

    def set_state(self, key: str, value: str) -> None:
        with self.db.transaction() as conn:
            conn.execute(
                """
                INSERT INTO bot_state (key, value) VALUES (?, ?)
                ON CONFLICT(key) DO UPDATE SET value = excluded.value;
                """,
                (key, str(value)),
            )

    def get_all_state(self) -> dict[str, str]:
        with self.db.connection() as conn:
            rows = conn.execute("SELECT key, value FROM bot_state ORDER BY key ASC;").fetchall()
        return {str(r["key"]): str(r["value"]) for r in rows}

    def record_error(self, module: str, message: str, traceback_text: str = "") -> int:
        ts = int(self.clock.now_ts())
        with self.db.transaction() as conn:
            cursor = conn.execute(
                "INSERT INTO errors (ts, module, message, traceback) VALUES (?, ?, ?, ?);",
                (ts, module, message, traceback_text),
            )
            return int(cursor.lastrowid or 0)

    def list_errors(self, limit: int = 50) -> list[dict[str, Any]]:
        with self.db.connection() as conn:
            rows = conn.execute(
                "SELECT id, ts, module, message, traceback FROM errors ORDER BY id DESC LIMIT ?;",
                (limit,),
            ).fetchall()
        return [dict(row) for row in rows]

    def enqueue_command(self, command: str, args: dict[str, Any] | None = None) -> int:
        ts = int(self.clock.now_ts())
        payload = json.dumps(args or {}, ensure_ascii=True, sort_keys=True)
        with self.db.transaction() as conn:
            cursor = conn.execute(
                "INSERT INTO commands (ts, command, args, status) VALUES (?, ?, ?, 'pending');",
                (ts, command.upper(), payload),
            )
            return int(cursor.lastrowid or 0)

    def fetch_pending_commands(self) -> list[dict[str, Any]]:
        with self.db.connection() as conn:
            rows = conn.execute(
                """
                SELECT id, ts, command, args, status
                FROM commands
                WHERE status = 'pending'
                ORDER BY id ASC;
                """
            ).fetchall()
        result: list[dict[str, Any]] = []
        for row in rows:
            item = dict(row)
            item["args"] = json.loads(item["args"])
            result.append(item)
        return result

    def update_command_status(self, command_id: int, status: str) -> None:
        with self.db.transaction() as conn:
            conn.execute(
                "UPDATE commands SET status = ? WHERE id = ?;",
                (status, command_id),
            )

    def record_downtime_gap(
        self,
        *,
        detected_ts: int,
        prev_ts: int,
        gap_sec: int,
        mode: str,
        note: str = "",
    ) -> int:
        with self.db.transaction() as conn:
            cursor = conn.execute(
                """
                INSERT INTO downtime_gaps (detected_ts, prev_ts, gap_sec, mode, note)
                VALUES (?, ?, ?, ?, ?);
                """,
                (int(detected_ts), int(prev_ts), int(gap_sec), str(mode), str(note)),
            )
            return int(cursor.lastrowid or 0)

    def list_downtime_gaps(self, limit: int = 100) -> list[dict[str, Any]]:
        with self.db.connection() as conn:
            rows = conn.execute(
                """
                SELECT id, detected_ts, prev_ts, gap_sec, mode, note
                FROM downtime_gaps
                ORDER BY detected_ts DESC, id DESC
                LIMIT ?;
                """,
                (limit,),
            ).fetchall()
        return [dict(r) for r in rows]
