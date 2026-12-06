"""Offline tests for RiskManager sizing, caps, daily loss, drawdown HALT, and freshness."""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import pytest
import yaml

from src.core.clock import FixedClock
from src.core.config import load_config
from src.core.models import NotificationType, Position, PositionStatus
from src.exchange.client import ExchangeClient
from src.notify.service import NotificationService
from src.risk.manager import RiskManager
from src.storage.database import Database
from tests.test_exchange import FakeCcxtExchange


def _make_config(tmp_path: Path, **overrides):
    src = Path(__file__).resolve().parent.parent / "config.example.yaml"
    data = yaml.safe_load(src.read_text(encoding="utf-8"))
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


def test_risk_position_size_rounding_exposure_and_min_notional(tmp_path: Path) -> None:
    cfg = _make_config(tmp_path)
    db = Database(cfg.paths.db_path)
    db.init_db()
    fake = FakeCcxtExchange()
    fake.markets["JUP/USDT"] = {
        "symbol": "JUP/USDT",
        "base": "JUP",
        "quote": "USDT",
        "spot": True,
        "active": True,
        "precision": {"price": 4, "amount": 1},
        "limits": {"amount": {"min": 1.0, "max": 100_000.0}, "cost": {"min": 10.0}},
        "info": {"status": "TRADING"},
    }
    client = ExchangeClient("binance", ccxt_exchange=fake)
    rm = RiskManager(cfg, db)

    # Risk = 0.5% of 1000 = 5.0 USDT; SL dist = 0.02 (2% of 1.00) => raw qty = 250.0.
    res = rm.compute_position_size("JUP/USDT", 1.00, 0.98, 1000.0, 1000.0, client)
    assert res.allowed is True
    assert res.qty == pytest.approx(250.0)
    assert res.notional_usdt <= 300.0  # capped below max_exposure_per_coin_pct (30%)

    # Very tight stop (dist = 0.005) hits 30% exposure cap -> qty floored to 300.0
    res_capped = rm.compute_position_size("JUP/USDT", 1.00, 0.995, 1000.0, 1000.0, client)
    assert res_capped.allowed is True
    assert res_capped.qty == pytest.approx(300.0)

    # Live hard caps from config.example.yaml: max_total=100, max_per_trade=50
    res_live_trade = rm.compute_position_size(
        "JUP/USDT",
        1.00,
        0.995,
        1000.0,
        1000.0,
        client,
        is_live=True,
        current_exposure_usdt=0.0,
    )
    assert res_live_trade.allowed is True
    assert res_live_trade.qty == pytest.approx(50.0)

    res_live = rm.compute_position_size(
        "JUP/USDT",
        1.00,
        0.995,
        1000.0,
        1000.0,
        client,
        is_live=True,
        current_exposure_usdt=70.0,  # 100 max - 70 = 30 left
    )
    assert res_live.allowed is True
    assert res_live.qty == pytest.approx(30.0)

    # Below min_notional (10.0 USDT): free_cash = 5.0 -> rejected with explicit reason
    res_tiny = rm.compute_position_size("JUP/USDT", 1.00, 0.98, 1000.0, 5.0, client)
    assert res_tiny.allowed is False
    assert res_tiny.reason == "below_min_notional_or_min_qty"


def test_risk_daily_loss_consecutive_sl_and_next_day_reset(tmp_path: Path) -> None:
    cfg = _make_config(tmp_path)
    db = Database(cfg.paths.db_path)
    db.init_db()
    clock = FixedClock(
        datetime(2026, 12, 6, 10, 0, tzinfo=ZoneInfo("Asia/Jakarta")).astimezone(UTC)
    )
    notifier = NotificationService(db, cfg, notifiers=[], clock=clock)
    rm = RiskManager(cfg, db, clock=clock, notifier=notifier)

    # 1. Consecutive SL count = 3 pauses remainder of trading day
    rm.record_trade_outcome("stop_loss", -3.0, 997.0, "paper")
    rm.record_trade_outcome("stop_loss", -3.0, 994.0, "paper")
    assert rm.check_entry_allowed("SOL/USDT", 994.0, []).allowed is True
    rm.record_trade_outcome("stop_loss", -3.0, 991.0, "paper")

    blocked = rm.check_entry_allowed("SOL/USDT", 991.0, [])
    assert blocked.allowed is False
    assert blocked.paused is True
    assert "max_consecutive_sl" in blocked.reason

    # Advance across Asia/Jakarta midnight -> next trading day automatically unblocks
    clock.advance(15 * 3600)
    assert rm.check_entry_allowed("SOL/USDT", 991.0, []).allowed is True

    # 2. Winning trade resets streak; >2% daily equity drop triggers daily_loss_limit pause
    rm.record_trade_outcome("trailing_stop", 15.0, 1006.0, "paper")
    assert rm.base_repo.get_state("consecutive_sl_count") == "0"

    # Drop equity from 991 daily baseline by >= 2% (e.g. down to 965)
    paused_loss = rm.check_entry_allowed("SOL/USDT", 965.0, [])
    assert paused_loss.allowed is False
    assert paused_loss.paused is True
    assert "daily_loss_limit" in paused_loss.reason

    # Next trading day clears daily loss pause
    clock.advance(24 * 3600)
    assert rm.check_entry_allowed("SOL/USDT", 965.0, []).allowed is True


def test_risk_max_positions_cooldown_drawdown_halt_and_freshness(tmp_path: Path) -> None:
    cfg = _make_config(tmp_path)
    db = Database(cfg.paths.db_path)
    db.init_db()
    clock = FixedClock(datetime(2026, 12, 6, 12, 0, tzinfo=UTC))
    notifier = NotificationService(db, cfg, notifiers=[], clock=clock)
    rm = RiskManager(cfg, db, clock=clock, notifier=notifier)

    open_pos = [
        Position(i, None, sym, 1.0, 100.0, 96.0, 104.0, {}, PositionStatus.OPEN, 100, None, "paper")
        for i, sym in enumerate(("BTC/USDT", "ETH/USDT", "SOL/USDT"), start=1)
    ]
    res_max = rm.check_entry_allowed("JUP/USDT", 1000.0, open_pos)
    assert res_max.allowed is False
    assert "max_positions_reached" in res_max.reason

    res_dup = rm.check_entry_allowed("BTC/USDT", 1000.0, open_pos[:1])
    assert res_dup.allowed is False
    assert "already_open_position" in res_dup.reason

    # Freshness gate: 15m bar closed 35 min ago (> 2 * 15m = 30m) fails & logs notification
    stale_ok, stale_reason = rm.check_data_freshness(int(clock.now_ts()) - 2100, "15m")
    assert stale_ok is False
    assert stale_reason.startswith("data_stale:")
    notifs = notifier.list_notifications()
    assert any(n["type"] == NotificationType.DATA_STALE.value for n in notifs)

    # Max drawdown >= 10% sets HALTED and requires manual RESUME
    rm.base_repo.set_state("peak_equity", "1000.0")
    halted = rm.record_trade_outcome("stop_loss", -105.0, 895.0, "paper")
    assert halted is True
    assert rm.base_repo.get_state("status") == "HALTED"
    res_halted = rm.check_entry_allowed("JUP/USDT", 895.0, [])
    assert res_halted.allowed is False
    assert res_halted.halted is True
    assert any(n["type"] == NotificationType.HALTED.value for n in notifier.list_notifications())

    # Kill switch STOP file also blocks immediately
    stop_path = Path(cfg.paths.stop_file)
    stop_path.write_text("STOP\n", encoding="utf-8")
    assert rm.is_kill_switch_active() is True
