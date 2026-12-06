"""Offline tests for Mode Semi: pending signals, 5-min expiry, >1% drift reject, and commands."""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path

import pytest
import yaml

from src.core.clock import FixedClock
from src.core.config import load_config
from src.core.models import Mode, SignalStatus
from src.dashboard.queries import DashboardDataProvider
from src.data.cache import OHLCVCache
from src.exchange.client import ExchangeClient
from src.execution.paper_broker import PaperBroker
from src.execution.runner import TradingBotRunner
from src.notify.service import NotificationService
from src.storage.database import Database
from tests.test_paper import _FakePaperExchange
from tests.test_strategy import _build_valid_3phase_dfs


def _make_semi_config(tmp_path: Path, **overrides):
    src = Path(__file__).resolve().parent.parent / "config.example.yaml"
    data = yaml.safe_load(src.read_text(encoding="utf-8"))
    data["mode"] = "semi"
    data["execution_target"] = "paper"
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


def test_semi_pending_signal_and_buy_execution_within_window(tmp_path: Path) -> None:
    cfg = _make_semi_config(tmp_path)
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
        cfg, client, db, cache, broker, mode=Mode.SEMI, notifier=notifier, clock=clock
    )
    provider = DashboardDataProvider(db, cache, cfg, clock=clock)

    res1 = runner.run_once()
    assert len(res1.signals_generated) == 1
    assert len(res1.positions_opened) == 0

    pend_df = provider.get_pending_signals_df()
    assert len(pend_df) == 1
    sig_id = int(pend_df["id"].iloc[0])
    assert int(pend_df["remaining_sec"].iloc[0]) == 300

    # Dashboard sends BUY command after 60 seconds with <1% price movement
    clock.advance(60)
    cmd_id = provider.enqueue_buy(sig_id)
    assert cmd_id > 0

    res2 = runner.run_once()
    assert res2.commands_processed == 1
    sig = runner.signal_repo.get_signal(sig_id)
    assert sig is not None and sig["status"] == SignalStatus.TAKEN.value
    assert len(broker.exec_repo.get_open_positions(mode="paper")) == 1
    cmd_df = provider.get_recent_commands_df()
    assert cmd_df.iloc[0]["status"] == "done"


def test_semi_rejects_buy_on_price_drift_and_expires_after_5_min(tmp_path: Path) -> None:
    cfg = _make_semi_config(tmp_path)
    db = Database(cfg.paths.db_path)
    db.init_db()
    cache = OHLCVCache(cfg.paths.data_dir)
    df_15m, df_1h = _build_valid_3phase_dfs()
    last_close_ms = int(df_15m["timestamp"].iloc[-1]) + 900_000
    clock = FixedClock(datetime.fromtimestamp(last_close_ms / 1000.0, tz=UTC))

    fake = _FakePaperExchange(last_close_ms, df_15m, df_1h)
    fake.tickers["JUP/USDT"]["last"] = 109.2
    client = ExchangeClient("binance", ccxt_exchange=fake, clock=clock)
    broker = PaperBroker(cfg, client, db, clock=clock)
    runner = TradingBotRunner(
        cfg,
        client,
        db,
        cache,
        broker,
        mode=Mode.SEMI,
        notifier=NotificationService(db, cfg, notifiers=[], clock=clock),
        clock=clock,
    )
    provider = DashboardDataProvider(db, cache, cfg, clock=clock)

    runner.run_once()
    sig_id = int(provider.get_pending_signals_df()["id"].iloc[0])

    # Drift > 1% above entry (109.2 -> 111.0 is +1.65%) rejects BUY cleanly
    fake.tickers["JUP/USDT"]["last"] = 111.0
    fake.tickers["JUP/USDT"]["ask"] = 111.0
    provider.enqueue_buy(sig_id)
    runner.run_once()

    assert len(broker.exec_repo.get_open_positions(mode="paper")) == 0
    sig = runner.signal_repo.get_signal(sig_id)
    assert sig is not None and sig["status"] == SignalStatus.EXPIRED.value
    assert provider.get_recent_commands_df().iloc[0]["status"] == "failed"

    # Reset price and open second pending signal directly to test 300s expiry
    fake.tickers["JUP/USDT"]["last"] = 109.2
    sig2 = runner.signal_repo.list_signals(limit=1)[0]
    # Insert fresh pending signal with distinct fingerprint
    from dataclasses import replace

    from src.core.models import Signal

    fresh = Signal(
        fingerprint="semi-expiry-test-fp",
        ts=int(clock.now_ts()),
        symbol="JUP/USDT",
        ref_close=109.2,
        entry=109.2,
        stop=107.6,
        tp1=113.5,
        trailing_pct=2.5,
        rr=2.0,
        suggested_size=1.0,
        reason={"created_ts": int(clock.now_ts())},
        status=SignalStatus.PENDING,
        mode=Mode.SEMI,
    )
    sig2_id, _ = runner.signal_repo.save_signal(fresh)
    clock.advance(301)
    fake.now_ms = int(clock.now_ts() * 1000)
    res_exp = runner.run_once()
    assert res_exp.pending_expired >= 1
    sig2_after = runner.signal_repo.get_signal(sig2_id)
    assert sig2_after is not None and sig2_after["status"] == SignalStatus.EXPIRED.value
    assert replace(fresh).fingerprint == "semi-expiry-test-fp" and sig2 is not None


def test_semi_ignore_stop_resume_and_dashboard_mode_safety(tmp_path: Path) -> None:
    cfg = _make_semi_config(tmp_path)
    db = Database(cfg.paths.db_path)
    db.init_db()
    cache = OHLCVCache(cfg.paths.data_dir)
    df_15m, df_1h = _build_valid_3phase_dfs()
    last_close_ms = int(df_15m["timestamp"].iloc[-1]) + 900_000
    clock = FixedClock(datetime.fromtimestamp(last_close_ms / 1000.0, tz=UTC))

    fake = _FakePaperExchange(last_close_ms, df_15m, df_1h)
    fake.tickers["JUP/USDT"]["last"] = 109.2
    client = ExchangeClient("binance", ccxt_exchange=fake, clock=clock)
    broker = PaperBroker(cfg, client, db, clock=clock)
    runner = TradingBotRunner(
        cfg,
        client,
        db,
        cache,
        broker,
        mode=Mode.SEMI,
        notifier=NotificationService(db, cfg, notifiers=[], clock=clock),
        clock=clock,
    )
    provider = DashboardDataProvider(db, cache, cfg, clock=clock)

    runner.run_once()
    sig_id = int(provider.get_pending_signals_df()["id"].iloc[0])

    # IGNORE marks signal ignored; STOP halts loop; SET_MODE -> paper switches safely
    provider.enqueue_ignore(sig_id)
    provider.enqueue_stop()
    res_stopped = runner.run_once()
    assert res_stopped.halted is True
    assert Path(cfg.paths.stop_file).exists() is True
    assert runner.signal_repo.get_signal(sig_id)["status"] == SignalStatus.IGNORED.value

    # RESUME recovers RUNNING; manual DB SET_MODE=live is rejected
    provider.enqueue_resume()
    provider.base_repo.enqueue_command("SET_MODE", {"mode": "live"})
    with pytest.raises(ValueError):
        provider.enqueue_set_mode("live")
    provider.enqueue_set_mode("paper")

    res_resumed = runner.run_once()
    assert res_resumed.halted is False
    assert runner.mode == Mode.PAPER
    assert not Path(cfg.paths.stop_file).exists()
    cmds = provider.get_recent_commands_df(limit=10)
    live_rows = cmds[cmds["args"].str.contains('"live"')]
    assert len(live_rows) == 1 and live_rows.iloc[0]["status"] == "failed"
