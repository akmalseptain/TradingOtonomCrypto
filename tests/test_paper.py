"""Offline tests for PaperBroker, PositionManager exits, reconciliation, and sleep recovery."""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path

import pandas as pd
import pytest
import yaml

from src.core.clock import FixedClock
from src.core.config import load_config
from src.core.errors import RiskViolationError
from src.core.models import Mode, NotificationType, PositionStatus, SignalStatus
from src.data.cache import OHLCVCache
from src.exchange.client import ExchangeClient
from src.execution.paper_broker import PaperBroker
from src.execution.runner import TradingBotRunner
from src.notify.service import NotificationService
from src.storage.database import Database
from tests.test_scanner import _FakeScannerExchange
from tests.test_strategy import _build_valid_3phase_dfs


def _make_config(tmp_path: Path, **overrides):
    src = Path(__file__).resolve().parent.parent / "config.example.yaml"
    data = yaml.safe_load(src.read_text(encoding="utf-8"))
    data["mode"] = "paper"
    data.update(overrides)
    data["paths"] = {
        "db_path": str(tmp_path / "data" / "bot.db"),
        "data_dir": str(tmp_path / "data" / "ohlcv"),
        "logs_dir": str(tmp_path / "logs"),
        "reports_dir": str(tmp_path / "reports"),
        "lock_file": str(tmp_path / "data" / "bot.lock"),
        "stop_file": str(tmp_path / "STOP"),
    }
    cfg_path = tmp_path / "config.yaml"
    cfg_path.write_text(yaml.safe_dump(data), encoding="utf-8")
    return load_config(cfg_path, env_path=None)


class _FakePaperExchange(_FakeScannerExchange):
    def __init__(self, now_ms: int, df_15m: pd.DataFrame, df_1h: pd.DataFrame) -> None:
        super().__init__(now_ms)
        self.bars_15m = df_15m.values.tolist()
        self.bars_1h = df_1h.values.tolist()

    def fetch_ohlcv(
        self,
        symbol: str,
        timeframe: str = "15m",
        since: int | None = None,
        limit: int | None = None,
    ) -> list[list[float]]:
        if symbol == "JUP/USDT" and timeframe == "15m":
            rows = self.bars_15m
            if since is not None:
                rows = [r for r in rows if int(r[0]) >= since]
            return rows[-limit:] if limit else rows
        if symbol == "JUP/USDT" and timeframe == "1h":
            rows = self.bars_1h
            if since is not None:
                rows = [r for r in rows if int(r[0]) >= since]
            return rows[-limit:] if limit else rows
        return super().fetch_ohlcv(symbol, timeframe=timeframe, since=since, limit=limit)


def test_paper_entry_slippage_guard_and_tp1_trailing_lifecycle(tmp_path: Path) -> None:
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
    broker = PaperBroker(cfg, client, db, clock=clock)
    notifier = NotificationService(db, cfg, notifiers=[], clock=clock)
    runner = TradingBotRunner(
        cfg, client, db, cache, broker, mode=Mode.PAPER, notifier=notifier, clock=clock
    )

    assert runner.startup_check().ok is True

    # Slippage guard check: if market asks > max_slippage_pct (0.5%) above signal price, reject
    with pytest.raises(RiskViolationError):
        broker.open_long("JUP/USDT", 999, 1.0, 100.0, 97.0, 104.0)
    # Wait: above ticker is 109.2 vs limit 100.0 (+9.2% > 0.5%) -> rejected without changing cash!
    assert broker.get_free_cash() == pytest.approx(cfg.starting_equity)

    # Cycle 1: opens paper position for JUP/USDT
    res1 = runner.run_once()
    assert res1.halted is False
    assert len(res1.signals_generated) == 1
    assert len(res1.positions_opened) == 1
    pos = res1.positions_opened[0]
    assert pos.symbol == "JUP/USDT"
    assert pos.status == PositionStatus.OPEN
    assert broker.get_free_cash() < cfg.starting_equity
    sigs = runner.signal_repo.list_signals()
    assert sigs[0]["status"] == SignalStatus.TAKEN.value

    # Append Bar +1: hits TP1 (>= 114.0), high 115.0 -> partial 50% sold, stop moved above BE
    bar1_ts = int(df_15m["timestamp"].iloc[-1]) + 900_000
    fake.bars_15m.append([float(bar1_ts), 109.6, 116.0, 109.4, 115.5, 2500.0])
    fake.tickers["JUP/USDT"]["last"] = 115.5
    fake.now_ms = bar1_ts + 900_000
    clock.advance(900)

    res2 = runner.run_once()
    assert res2.partial_tp1_hits == 1
    assert res2.positions_closed == 0
    pos_mid = broker.exec_repo.get_position(pos.id)
    assert pos_mid is not None
    assert pos_mid.status == PositionStatus.PARTIAL_TP1
    assert pos_mid.qty < pos.qty
    assert pos_mid.stop > pos.entry  # trailed/moved above BE!

    # Append Bar +2: drops to hit trailing stop
    bar2_ts = bar1_ts + 900_000
    fake.bars_15m.append(
        [float(bar2_ts), 115.0, 115.2, pos_mid.stop - 0.5, pos_mid.stop - 0.2, 1800.0]
    )
    fake.tickers["JUP/USDT"]["last"] = pos_mid.stop - 0.2
    fake.now_ms = bar2_ts + 900_000
    clock.advance(900)

    res3 = runner.run_once()
    assert res3.positions_closed == 1
    trades = broker.exec_repo.list_trades()
    assert len(trades) == 1
    assert trades[0]["exit_reason"] == "trailing_stop"
    assert trades[0]["pnl_net"] > 0
    assert broker.get_free_cash() == pytest.approx(res3.equity)
    assert res3.equity == pytest.approx(cfg.starting_equity + trades[0]["pnl_net"], abs=0.02)
    with db.connection() as conn:
        eq_rows = conn.execute("SELECT COUNT(*) AS cnt FROM equity_curve;").fetchone()
    assert int(eq_rows["cnt"]) >= 3


def test_paper_conservative_sl_beats_tp1_time_stop_and_emergency(tmp_path: Path) -> None:
    cfg = _make_config(tmp_path)
    db = Database(cfg.paths.db_path)
    db.init_db()
    cache = OHLCVCache(cfg.paths.data_dir)
    df_15m, df_1h = _build_valid_3phase_dfs()
    last_close_ms = int(df_15m["timestamp"].iloc[-1]) + 900_000
    clock = FixedClock(datetime.fromtimestamp(last_close_ms / 1000.0, tz=UTC))

    fake = _FakePaperExchange(last_close_ms, df_15m, df_1h)
    fake.tickers["JUP/USDT"]["last"] = 100.0
    fake.tickers["JUP/USDT"]["ask"] = 100.0
    client = ExchangeClient("binance", ccxt_exchange=fake, clock=clock)
    broker = PaperBroker(cfg, client, db, clock=clock)
    notifier = NotificationService(db, cfg, notifiers=[], clock=clock)
    runner = TradingBotRunner(
        cfg, client, db, cache, broker, mode=Mode.PAPER, notifier=notifier, clock=clock
    )

    # 1. Conservative SL beats TP1 on same candle
    p1 = broker.open_long("JUP/USDT", None, 1.0, 100.0, 96.0, 104.0, idempotency_token="c1")
    bar1_ts = last_close_ms
    fake.bars_15m.append([float(bar1_ts), 100.0, 106.0, 95.0, 105.0, 1500.0])
    fake.now_ms = bar1_ts + 900_000
    clock.advance(900)
    summary1 = runner.position_manager.update_open_positions()
    assert summary1.closed_positions == 1
    assert broker.exec_repo.list_trades()[0]["exit_reason"] == "stop_loss"

    # 2. Emergency exit on big red volume candle (>3x vol_avg20)
    p2 = broker.open_long("JUP/USDT", None, 1.0, 100.0, 95.0, 105.0, idempotency_token="c2")
    bar2_ts = bar1_ts + 900_000
    # Prior bars volume ~3000 -> make bar2 bearish with huge 60000 volume
    fake.bars_15m.append([float(bar2_ts), 102.0, 102.5, 98.0, 99.0, 60_000.0])
    fake.now_ms = bar2_ts + 900_000
    clock.advance(900)
    summary2 = runner.position_manager.update_open_positions()
    assert summary2.closed_positions == 1
    assert broker.exec_repo.list_trades()[0]["exit_reason"] == "emergency_volume"
    assert any(
        n["type"] == NotificationType.EMERGENCY_EXIT.value for n in notifier.list_notifications()
    )

    # 3. Time stop after 48h when unrealized gain < 1%
    _p3 = broker.open_long("JUP/USDT", None, 1.0, 100.0, 95.0, 110.0, idempotency_token="c3")
    bar3_ts = bar2_ts + 49 * 3600 * 1000
    fake.bars_15m.append([float(bar3_ts), 100.2, 100.8, 99.5, 100.3, 1000.0])
    fake.now_ms = bar3_ts + 900_000
    clock.advance(49 * 3600 + 900)
    summary3 = runner.position_manager.update_open_positions()
    assert summary3.closed_positions == 1
    assert broker.exec_repo.list_trades()[0]["exit_reason"] == "time_stop"
    assert p1.id != p2.id


def test_paper_reconciliation_mismatch_halts_and_sleep_recovery(tmp_path: Path) -> None:
    cfg = _make_config(tmp_path)
    db = Database(cfg.paths.db_path)
    db.init_db()
    cache = OHLCVCache(cfg.paths.data_dir)
    df_15m, df_1h = _build_valid_3phase_dfs()
    last_close_ms = int(df_15m["timestamp"].iloc[-1]) + 900_000
    clock = FixedClock(datetime.fromtimestamp(last_close_ms / 1000.0, tz=UTC))

    fake = _FakePaperExchange(last_close_ms, df_15m, df_1h)
    fake.tickers["JUP/USDT"]["last"] = 100.0
    fake.tickers["JUP/USDT"]["ask"] = 100.0
    client = ExchangeClient("binance", ccxt_exchange=fake, clock=clock)
    broker = PaperBroker(cfg, client, db, clock=clock)
    notifier = NotificationService(db, cfg, notifiers=[], clock=clock)
    runner = TradingBotRunner(
        cfg, client, db, cache, broker, mode=Mode.PAPER, notifier=notifier, clock=clock
    )

    # Open position cleanly and set heartbeat before simulated laptop sleep
    pos = broker.open_long("JUP/USDT", None, 1.0, 100.0, 96.0, 105.0, idempotency_token="sleep1")
    runner.base_repo.set_state("last_heartbeat_ts", str(int(clock.now_ts())))

    # Laptop sleeps 3 hours; during sleep 12 closed bars pass and bar #4 hits SL at 95.0
    t_start = last_close_ms
    for k in range(12):
        ts_bar = t_start + k * 900_000
        low = 94.5 if k == 3 else 98.0
        fake.bars_15m.append([float(ts_bar), 99.0, 100.0, low, 98.5, 1000.0])
    clock.advance(3 * 3600)
    fake.now_ms = int(clock.now_ts() * 1000)

    # Fresh runner after laptop wake / restart detects sleep gap, backfills bars, and closes pos
    restarted = TradingBotRunner(
        cfg, client, db, cache, broker, mode=Mode.PAPER, notifier=notifier, clock=clock
    )
    rep = restarted.startup_check()
    assert rep.ok is True
    gap_json = restarted.base_repo.get_state("last_unmonitored_gap")
    assert gap_json is not None and '"gap_sec": 10800' in gap_json
    pos_after = broker.exec_repo.get_position(pos.id)
    assert pos_after is not None and pos_after.status == PositionStatus.CLOSED
    assert broker.exec_repo.list_trades()[0]["exit_reason"] == "stop_loss"

    # Reconciliation failure test: corrupt DB open position without buy order -> HALTS startup
    broker.exec_repo.create_position(
        signal_id=None,
        symbol="SOL/USDT",
        qty=2.0,
        entry=50.0,
        stop=48.0,
        tp1=52.0,
        trailing_state={},
        opened_ts=int(clock.now_ts()),
        mode="paper",
    )
    bad_rep = restarted.startup_check()
    assert bad_rep.ok is False
    assert restarted.base_repo.get_state("status") == "HALTED"
    assert any(n["type"] == NotificationType.HALTED.value for n in notifier.list_notifications())
