"""Tests for SQLite WAL schema initialization, migrations, constraints, and repository."""

from __future__ import annotations

import sqlite3
from datetime import UTC, datetime
from pathlib import Path

import pytest

from src.core.clock import FixedClock
from src.storage.database import Database
from src.storage.repository import BaseRepository

_EXPECTED_TABLES = {
    "schema_migrations",
    "snapshots",
    "watchlist_events",
    "signals",
    "signal_outcomes",
    "positions",
    "orders",
    "trades",
    "equity_curve",
    "notifications",
    "bot_state",
    "commands",
    "errors",
    "llm_decisions",
    "downtime_gaps",
}


def test_database_wal_tables_and_idempotent_migrations(tmp_path: Path) -> None:
    db_file = tmp_path / "bot.db"
    db = Database(db_file)
    db.init_db()
    # Second run must remain idempotent.
    db.init_db()

    with db.connection() as conn:
        mode = conn.execute("PRAGMA journal_mode;").fetchone()[0]
        assert str(mode).lower() == "wal"

        rows = conn.execute(
            "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%';"
        ).fetchall()
        tables = {str(r["name"]) for r in rows}
        assert _EXPECTED_TABLES.issubset(tables)

        sig_cols = {str(r["name"]) for r in conn.execute("PRAGMA table_info(signals);").fetchall()}
        assert {"strategy_id", "frozen_config_hash"}.issubset(sig_cols)
        pos_cols = {
            str(r["name"]) for r in conn.execute("PRAGMA table_info(positions);").fetchall()
        }
        assert "strategy_id" in pos_cols

    repo = BaseRepository(db)
    migrations = repo.get_applied_migrations()
    assert len(migrations) == 3
    assert [m[0] for m in migrations] == [1, 2, 3]
    assert repo.get_state("status") == "RUNNING"


def test_repository_state_errors_and_commands(tmp_path: Path) -> None:
    clock = FixedClock(datetime(2026, 12, 6, 10, 0, tzinfo=UTC))
    db = Database(tmp_path / "bot.db")
    db.init_db()
    repo = BaseRepository(db, clock=clock)

    repo.set_state("peak_equity", "1250.5")
    assert repo.get_state("peak_equity") == "1250.5"
    assert repo.get_all_state()["peak_equity"] == "1250.5"

    err_id = repo.record_error("scanner", "timeout 429", "traceback line")
    assert err_id > 0
    errors = repo.list_errors(limit=5)
    assert len(errors) == 1
    assert errors[0]["module"] == "scanner"

    cmd_id = repo.enqueue_command("BUY", {"signal_id": 42})
    pending = repo.fetch_pending_commands()
    assert len(pending) == 1
    assert pending[0]["id"] == cmd_id
    assert pending[0]["args"] == {"signal_id": 42}

    repo.update_command_status(cmd_id, "done")
    assert repo.fetch_pending_commands() == []

    gap_id = repo.record_downtime_gap(
        detected_ts=1_796_550_000,
        prev_ts=1_796_540_000,
        gap_sec=10_000,
        mode="signal",
        note="laptop sleep test",
    )
    assert gap_id > 0
    gaps = repo.list_downtime_gaps(limit=10)
    assert len(gaps) == 1
    assert gaps[0]["gap_sec"] == 10_000
    assert gaps[0]["mode"] == "signal"


def test_schema_constraints_enforced(tmp_path: Path) -> None:
    from src.core.errors import StorageError

    db = Database(tmp_path / "bot.db")
    db.init_db()

    insert_sql = """
        INSERT INTO signals
            (fingerprint, ts, symbol, entry, stop, tp1, rr, size, reason_json, status, mode)
        VALUES (?, ?, 'BTC/USDT', 100.0, 96.0, 104.0, 1.5, 1.0, '{}', ?, 'signal');
    """

    with pytest.raises((StorageError, sqlite3.IntegrityError)), db.transaction() as conn:
        conn.execute(insert_sql, ("fp-1", 1000, "invalid_status"))

    with db.transaction() as conn:
        conn.execute(insert_sql, ("fp-unique", 1000, "new"))

    with pytest.raises((StorageError, sqlite3.IntegrityError)), db.transaction() as conn:
        conn.execute(insert_sql, ("fp-unique", 1001, "new"))
