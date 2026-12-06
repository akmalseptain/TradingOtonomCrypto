"""SQLite connection manager with WAL mode, busy timeout, and migration runner."""

from __future__ import annotations

import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager, suppress
from pathlib import Path

from src.core.clock import now_ts
from src.core.errors import StorageError
from src.storage.schema import MIGRATIONS


class Database:
    """Thread-safe SQLite WAL persistence wrapper with transactional migrations."""

    def __init__(self, db_path: str | Path) -> None:
        self.db_path = Path(db_path)

    def _connect(self) -> sqlite3.Connection:
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(
            self.db_path,
            timeout=10.0,
            isolation_level=None,
            check_same_thread=False,
        )
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA synchronous=NORMAL;")
        conn.execute("PRAGMA foreign_keys=ON;")
        conn.execute("PRAGMA busy_timeout=5000;")
        return conn

    @contextmanager
    def connection(self) -> Iterator[sqlite3.Connection]:
        """Yield a configured SQLite connection and always close it cleanly."""
        conn = self._connect()
        try:
            yield conn
        finally:
            conn.close()

    @contextmanager
    def transaction(self) -> Iterator[sqlite3.Connection]:
        """Execute statements inside an explicit IMMEDIATE transaction."""
        conn = self._connect()
        try:
            conn.execute("BEGIN IMMEDIATE;")
            yield conn
            conn.execute("COMMIT;")
        except Exception as exc:
            with suppress(sqlite3.Error):
                conn.execute("ROLLBACK;")
            if isinstance(exc, sqlite3.Error):
                raise StorageError(f"Transaksi SQLite gagal: {exc}") from exc
            raise
        finally:
            conn.close()

    def init_db(self, default_status: str = "RUNNING") -> None:
        """Apply pending schema migrations idempotently and seed default bot_state."""
        try:
            with self.transaction() as conn:
                conn.execute(
                    """
                    CREATE TABLE IF NOT EXISTS schema_migrations (
                        version INTEGER PRIMARY KEY,
                        name TEXT NOT NULL,
                        applied_ts INTEGER NOT NULL
                    );
                    """
                )
                applied = {
                    int(row["version"])
                    for row in conn.execute("SELECT version FROM schema_migrations;").fetchall()
                }
                ts = int(now_ts())
                for version, name, sql in MIGRATIONS:
                    if version in applied:
                        continue
                    # Execute statements explicitly within the active IMMEDIATE transaction.
                    for stmt in _split_sql_statements(sql):
                        conn.execute(stmt)
                    conn.execute(
                        """
                        INSERT INTO schema_migrations (version, name, applied_ts)
                        VALUES (?, ?, ?);
                        """,
                        (version, name, ts),
                    )
                conn.execute(
                    "INSERT OR IGNORE INTO bot_state (key, value) VALUES ('status', ?);",
                    (default_status,),
                )
        except StorageError:
            raise
        except sqlite3.Error as exc:
            raise StorageError(f"Gagal inisialisasi database {self.db_path}: {exc}") from exc


def _split_sql_statements(sql: str) -> list[str]:
    return [stmt.strip() for stmt in sql.split(";") if stmt.strip()]
