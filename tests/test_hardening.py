"""Fault-injection tests: 429/circuit breaker, sleep gap, crash recovery, WAL, redaction."""

from __future__ import annotations

import logging
import threading
from datetime import UTC, datetime
from pathlib import Path

import ccxt
import pytest

from src.core.clock import FixedClock, detect_clock_jump
from src.core.errors import ExchangeCircuitOpenError, ExchangeError, ProcessLockError
from src.core.lock import ProcessLock
from src.core.logging_setup import setup_logging
from src.core.models import Mode, PositionStatus
from src.dashboard.queries import DashboardDataProvider
from src.data.cache import OHLCVCache
from src.exchange.client import ExchangeClient
from src.execution.paper_broker import PaperBroker
from src.execution.runner import TradingBotRunner
from src.notify.service import NotificationService
from src.storage.database import Database
from src.storage.repository import BaseRepository
from tests.test_exchange import FakeCcxtExchange
from tests.test_paper import _FakePaperExchange, _make_config
from tests.test_strategy import _build_valid_3phase_dfs


def test_hardening_429_disconnect_circuit_breaker_and_cooldown() -> None:
    clock = FixedClock(datetime(2026, 12, 6, 12, 0, tzinfo=UTC), initial_monotonic=100.0)
    sleeps: list[float] = []

    class _FlakyExchange(FakeCcxtExchange):
        def __init__(self) -> None:
            super().__init__()
            self.calls = 0
            self.mode = "recover_after_429"

        def fetch_tickers(self, symbols: list[str] | None = None):
            self.calls += 1
            if self.mode == "recover_after_429":
                if self.calls == 1:
                    raise ccxt.RateLimitExceeded("429 Too Many Requests")
                if self.calls == 2:
                    raise ccxt.NetworkError("Connection reset by peer")
                return {"BTC/USDT": {"last": 50000.0}}
            if self.mode == "always_down":
                raise ccxt.RequestTimeout("timed out")
            return {"BTC/USDT": {"last": 50000.0}}

    fake = _FlakyExchange()
    client = ExchangeClient(
        "binance",
        ccxt_exchange=fake,
        max_retries=3,
        base_backoff_sec=0.5,
        circuit_breaker_threshold=2,
        circuit_breaker_cooldown_sec=30.0,
        clock=clock,
        sleep_fn=lambda s: sleeps.append(s),
    )

    # First test persistent retry + recovery with threshold=5 on transient 429 & disconnect
    client.circuit_breaker_threshold = 5
    tickers = client.fetch_tickers()
    assert tickers["BTC/USDT"]["last"] == 50000.0
    assert sleeps == [0.5, 1.0]

    # Now test persistent outage opens circuit breaker after threshold=2 & recovers on cooldown
    client.circuit_breaker_threshold = 2
    fake.mode = "always_down"
    with pytest.raises(ExchangeError):
        client.fetch_tickers()
    assert client.circuit_open is True
    with pytest.raises(ExchangeCircuitOpenError):
        client.fetch_tickers()

    clock.advance(31.0)
    fake.mode = "ok"
    assert client.circuit_open is False
    assert client.fetch_tickers()["BTC/USDT"]["last"] == 50000.0


def test_hardening_sleep_gap_backfill_and_crash_mid_position_recovery(tmp_path: Path) -> None:
    cfg = _make_config(tmp_path)
    db = Database(cfg.paths.db_path)
    db.init_db()
    cache = OHLCVCache(cfg.paths.data_dir)
    df_15m, df_1h = _build_valid_3phase_dfs()
    last_close_ms = int(df_15m["timestamp"].iloc[-1]) + 900_000
    clock = FixedClock(datetime.fromtimestamp(last_close_ms / 1000.0, tz=UTC))

    fake = _FakePaperExchange(last_close_ms, df_15m, df_1h)
    fake.tickers["JUP/USDT"]["last"] = 109.2
    fake.tickers["JUP/USDT"]["ask"] = 109.2
    client = ExchangeClient("binance", ccxt_exchange=fake, clock=clock)
    notifier = NotificationService(db, cfg, notifiers=[], clock=clock)
    broker1 = PaperBroker(cfg, client, db, clock=clock)
    runner1 = TradingBotRunner(
        cfg, client, db, cache, broker1, mode=Mode.PAPER, notifier=notifier, clock=clock
    )

    # Cycle 1 opens position, bar +1 triggers partial TP1, then process crashes/restarts
    res1 = runner1.run_once()
    pos_id = res1.positions_opened[0].id
    bar1_ts = int(df_15m["timestamp"].iloc[-1]) + 900_000
    fake.bars_15m.append([float(bar1_ts), 109.6, 116.0, 109.4, 115.5, 2500.0])
    fake.tickers["JUP/USDT"]["last"] = 115.5
    clock.advance(900)
    fake.now_ms = int(clock.now_ts() * 1000)
    assert runner1.run_once().partial_tp1_hits == 1

    # Simulate laptop sleep for 4 hours (16 closed bars); bar #5 drops below trailing stop
    mid_pos = broker1.exec_repo.get_position(pos_id)
    assert mid_pos is not None and mid_pos.status == PositionStatus.PARTIAL_TP1
    for k in range(16):
        ts_bar = bar1_ts + (k + 1) * 900_000
        low = mid_pos.stop - 1.0 if k == 5 else 115.0
        fake.bars_15m.append([float(ts_bar), 115.0, 115.2, low, low + 0.3, 1200.0])

    clock.advance(4 * 3600)
    fake.now_ms = int(clock.now_ts() * 1000)

    # Completely fresh Database, PaperBroker, and TradingBotRunner recover cleanly
    db2 = Database(cfg.paths.db_path)
    db2.init_db()
    broker2 = PaperBroker(cfg, client, db2, clock=clock)
    runner2 = TradingBotRunner(
        cfg,
        client,
        db2,
        OHLCVCache(cfg.paths.data_dir),
        broker2,
        mode=Mode.PAPER,
        notifier=NotificationService(db2, cfg, notifiers=[], clock=clock),
        clock=clock,
    )
    rep = runner2.startup_check()
    assert rep.ok is True
    gap_raw = runner2.base_repo.get_state("last_unmonitored_gap")
    assert gap_raw is not None and "14400" in gap_raw
    closed_pos = broker2.exec_repo.get_position(pos_id)
    assert closed_pos is not None and closed_pos.status == PositionStatus.CLOSED
    trades = broker2.exec_repo.list_trades()
    assert len(trades) == 1 and trades[0]["exit_reason"] == "trailing_stop"


def test_hardening_clock_jump_process_lock_wal_concurrency_and_redaction(tmp_path: Path) -> None:
    # 1. Clock jump and ProcessLock mutual exclusion
    jump = detect_clock_jump(1000.0, 10.0, 4600.0, 10.2, threshold_sec=5.0)
    assert jump == pytest.approx(3599.8)

    lock_path = tmp_path / "data" / "bot.lock"
    with ProcessLock(lock_path), pytest.raises(ProcessLockError), ProcessLock(lock_path):
        pass

    # 2. SQLite WAL concurrent writer + dashboard reader threads
    cfg = _make_config(tmp_path)
    db = Database(cfg.paths.db_path)
    db.init_db()
    provider = DashboardDataProvider(db, OHLCVCache(cfg.paths.data_dir), cfg)
    repo = BaseRepository(db)
    errors: list[Exception] = []

    def writer() -> None:
        try:
            for i in range(40):
                repo.set_state("equity", str(1000.0 + i))
                with db.transaction() as conn:
                    conn.execute(
                        """
                        INSERT INTO equity_curve (ts, equity, drawdown, mode)
                        VALUES (?, ?, 0.0, 'paper');
                        """,
                        (1_700_000_000 + i, 1000.0 + i),
                    )
        except Exception as exc:
            errors.append(exc)

    def reader() -> None:
        try:
            for _ in range(40):
                _ = provider.get_overview_metrics()
                _ = provider.get_equity_curve_df()
        except Exception as exc:
            errors.append(exc)

    t1 = threading.Thread(target=writer)
    t2 = threading.Thread(target=reader)
    t1.start()
    t2.start()
    t1.join()
    t2.join()
    assert errors == []

    # 3. Log secret redaction
    logger = setup_logging(logs_dir=tmp_path / "logs", level="INFO")
    logger.error("Kredensial apiKey=MY_SUPER_SECRET_123 secret=TOP_SECRET_ABC bearer=TOK_999")
    for h in logger.handlers:
        h.flush()
    log_text = (tmp_path / "logs" / "bot.log").read_text(encoding="utf-8")
    assert "MY_SUPER_SECRET_123" not in log_text
    assert "TOP_SECRET_ABC" not in log_text
    assert "***REDACTED***" in log_text
    logging.shutdown()
