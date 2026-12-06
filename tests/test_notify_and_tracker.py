"""Offline tests for notifications, outcome tracking, reports, and signal mode."""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pandas as pd
import pytest

from src.core.clock import FixedClock
from src.core.config import load_config
from src.core.models import FirstTouch, Mode, NotificationType, Signal, SignalStatus
from src.data.cache import OHLCV_COLUMNS, OHLCVCache
from src.exchange.client import ExchangeClient
from src.notify.notifiers import DesktopNotifier
from src.notify.service import NotificationService
from src.storage.database import Database
from src.tracker.outcomes import SignalOutcomeTracker, evaluate_first_touch
from src.tracker.report import SignalReportGenerator
from src.tracker.repository import SignalRepository
from src.tracker.signal_runner import SignalModeRunner
from tests.test_strategy import _build_valid_3phase_dfs


def _load_cfg(tmp_path: Path):
    src = Path(__file__).resolve().parent.parent / "config.example.yaml"
    import yaml

    data = yaml.safe_load(src.read_text(encoding="utf-8"))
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


def test_desktop_notifier_missing_binaries_and_service_db_persistence(tmp_path: Path) -> None:
    cfg = _load_cfg(tmp_path)
    db = Database(cfg.paths.db_path)
    db.init_db()
    clock = FixedClock(datetime(2026, 12, 6, 12, 0, tzinfo=UTC))

    # Missing notify-send and pw-play must fail silently without crashing
    desktop = DesktopNotifier(
        enable_desktop=True,
        enable_sound=True,
        which_fn=lambda _name: None,
    )
    assert desktop.send(NotificationType.SIGNAL_ENTRY, "Test", "Body") is False

    # With mock binaries, verifies notify-send + sound command invocations
    calls: list[list[str]] = []
    fake_sound = tmp_path / "alert.oga"
    fake_sound.write_bytes(b"ogg")

    class _Proc:
        returncode = 0

    desktop_ok = DesktopNotifier(
        enable_desktop=True,
        enable_sound=True,
        which_fn=lambda name: f"/usr/bin/{name}" if name in {"notify-send", "pw-play"} else None,
        subprocess_run=lambda cmd, **_kw: calls.append(cmd) or _Proc(),
        sound_paths=(str(fake_sound),),
    )
    svc = NotificationService(db, cfg, notifiers=[desktop_ok], clock=clock)
    nid = svc.notify(NotificationType.HALTED, "Bot Halted", "Drawdown max tercapai")
    assert nid > 0
    assert any("notify-send" in c[0] and "--urgency=critical" in c for c in calls)
    assert any("pw-play" in c[0] for c in calls)

    unread = svc.list_notifications(unread_only=True)
    assert len(unread) == 1
    svc.mark_read(nid)
    assert svc.list_notifications(unread_only=True) == []


def test_evaluate_first_touch_sl_conservative_and_tp_order() -> None:
    # Same candle hits both SL (low <= 96) and TP1 (high >= 104) -> SL must win!
    same_bar = pd.DataFrame(
        [[1000, 100.0, 106.0, 95.0, 102.0, 500.0]],
        columns=list(OHLCV_COLUMNS),
    )
    touch, mfe, mae = evaluate_first_touch(same_bar, entry=100.0, stop=96.0, tp1=104.0)
    assert touch is FirstTouch.SL
    assert mfe == pytest.approx(6.0)
    assert mae == pytest.approx(-5.0)

    # Bar 0 hits TP first cleanly, bar 1 later hits SL -> TP must win!
    tp_first = pd.DataFrame(
        [
            [1000, 100.0, 104.5, 98.0, 103.0, 500.0],
            [2000, 103.0, 103.5, 95.0, 96.0, 500.0],
        ],
        columns=list(OHLCV_COLUMNS),
    )
    touch2, _, _ = evaluate_first_touch(tp_first, entry=100.0, stop=96.0, tp1=104.0)
    assert touch2 is FirstTouch.TP


def test_outcome_tracker_idempotent_and_resumes_after_restart(tmp_path: Path) -> None:
    cfg = _load_cfg(tmp_path)
    db = Database(cfg.paths.db_path)
    db.init_db()
    sig_ts = 1_796_500_000
    sig_ms = sig_ts * 1000

    clock = FixedClock(datetime.fromtimestamp(sig_ts + 4000, tz=UTC))  # +1h06m elapsed
    repo = SignalRepository(db, clock=clock)
    sig = Signal(
        fingerprint="fp-track-1",
        ts=sig_ts,
        symbol="SOL/USDT",
        ref_close=100.0,
        entry=100.0,
        stop=96.0,
        tp1=104.0,
        trailing_pct=2.5,
        rr=1.0,
        suggested_size=2.0,
        reason={"pullback_pct": 30.0},
        status=SignalStatus.NEW,
        mode=Mode.SIGNAL,
    )
    sig_id, created = repo.save_signal(sig)
    assert created is True
    # Duplicate save returns existing id and created=False
    dup_id, created_dup = repo.save_signal(sig)
    assert dup_id == sig_id and created_dup is False

    # Prepare 5m candles covering 48 hours: hits TP1 at +30m (bar index 6)
    bars_5m: list[list[float]] = []
    for i in range(600):
        ts = sig_ms + i * 300_000
        high = 104.5 if i == 6 else 102.0
        low = 99.0
        close = 102.5 if i >= 6 else 100.5
        bars_5m.append([float(ts), 100.5, high, low, close, 1000.0])

    cache = OHLCVCache(cfg.paths.data_dir)
    cache.save("binance", "SOL/USDT", "5m", pd.DataFrame(bars_5m, columns=list(OHLCV_COLUMNS)))

    fake_ex = ExchangeClient(
        "binance", ccxt_exchange=type("Dummy", (), {"has": {}, "markets": {}})()
    )
    tracker = SignalOutcomeTracker(cfg, db, fake_ex, cache, clock=clock)

    # First run at +1h06m resolves +15m and +1h (2 horizons)
    resolved1 = tracker.update_pending_outcomes()
    assert resolved1 == 2
    # Idempotent re-run at same timestamp resolves 0
    assert tracker.update_pending_outcomes() == 0

    # Simulate restart 48h later -> new tracker instance picks up +4h, +24h, +48h
    clock2 = FixedClock(datetime.fromtimestamp(sig_ts + 173_000, tz=UTC))
    tracker2 = SignalOutcomeTracker(cfg, db, fake_ex, cache, clock=clock2)
    resolved2 = tracker2.update_pending_outcomes()
    assert resolved2 == 3

    outcomes = repo.get_outcomes_for_signal(sig_id)
    assert len(outcomes) == 5
    h48 = next(o for o in outcomes if o["horizon"] == "48h")
    assert h48["first_touch"] == "tp"


def test_signal_report_generator_sample_warning_and_markdown(tmp_path: Path) -> None:
    cfg = _load_cfg(tmp_path)
    db = Database(cfg.paths.db_path)
    db.init_db()
    clock = FixedClock(datetime(2026, 12, 6, 15, 0, tzinfo=UTC))
    repo = SignalRepository(db, clock=clock)

    sig = Signal(
        fingerprint="fp-rep-1",
        ts=1_796_500_000,
        symbol="ETH/USDT",
        ref_close=2000.0,
        entry=2000.0,
        stop=1960.0,
        tp1=2080.0,
        trailing_pct=2.5,
        rr=2.0,
        suggested_size=0.1,
    )
    sid, _ = repo.save_signal(sig)
    repo.save_outcome(
        signal_id=sid,
        horizon="48h",
        price=2080.0,
        return_pct=4.0,
        mfe_pct=4.5,
        mae_pct=-0.5,
        first_touch=FirstTouch.TP,
        resolved_ts=1_796_505_000,
    )

    gen = SignalReportGenerator(cfg, db, clock=clock)
    out_path, metrics = gen.generate()
    assert out_path.is_file()
    assert metrics["total_signals"] == 1
    assert metrics["sample_warning"] is True
    assert metrics["signal_to_paper_gate_passed"] is False
    # Net expectancy = 4.0% - 2*(0.1 + 0.3)% = 3.2%
    assert metrics["expectancy_pct"] == pytest.approx(3.2)

    md = out_path.read_text(encoding="utf-8")
    assert "belum signifikan" in md
    assert "ETH/USDT" in md


def test_signal_mode_runner_end_to_end_and_stop_guard(tmp_path: Path) -> None:
    cfg = _load_cfg(tmp_path)
    db = Database(cfg.paths.db_path)
    db.init_db()
    df_15m, df_1h = _build_valid_3phase_dfs()
    last_15m_close_ms = int(df_15m["timestamp"].iloc[-1]) + 900_000
    clock = FixedClock(datetime.fromtimestamp(last_15m_close_ms / 1000.0, tz=UTC))

    class _RunnerFakeEx:
        precisionMode = 2
        has = {"fetchTickers": True, "fetchOHLCV": True, "fetchOrderBook": True}
        markets: dict[str, Any] = {
            "SOL/USDT": {
                "symbol": "SOL/USDT",
                "base": "SOL",
                "quote": "USDT",
                "spot": True,
                "active": True,
                "precision": {"price": 4, "amount": 2},
                "limits": {"amount": {"min": 0.1}, "cost": {"min": 10.0}},
                "info": {"status": "TRADING"},
            }
        }

        def load_markets(self, reload: bool = False) -> dict[str, Any]:
            return self.markets

        def fetch_tickers(self, symbols: list[str] | None = None) -> dict[str, Any]:
            return {"SOL/USDT": {"last": 109.2, "percentage": 22.0, "quoteVolume": 25_000_000.0}}

        def fetch_order_book(self, symbol: str, limit: int = 50) -> dict[str, Any]:
            return {
                "bids": [[109.15, 300.0]],
                "asks": [[109.25, 300.0]],
            }

        def fetch_ohlcv(
            self,
            symbol: str,
            timeframe: str = "15m",
            since: int | None = None,
            limit: int | None = None,
        ) -> list[list[float]]:
            if timeframe == "15m":
                return df_15m.values.tolist()
            if timeframe == "1h":
                return df_1h.values.tolist()
            if timeframe == "1d":
                day_ms = 86_400_000
                start_d = ((last_15m_close_ms // day_ms) - 10) * day_ms
                return [
                    [float(start_d + i * day_ms), 95.0, 105.0, 94.0, 102.0, 10_000.0]
                    for i in range(10)
                ]
            return []

    client = ExchangeClient("binance", ccxt_exchange=_RunnerFakeEx(), clock=clock)
    cache = OHLCVCache(cfg.paths.data_dir)
    notifier = NotificationService(db, cfg, notifiers=[], clock=clock)
    runner = SignalModeRunner(cfg, client, db, cache, notifier=notifier, clock=clock)

    res = runner.run_once()
    assert res.halted is False
    assert res.watchlist_size == 1
    assert len(res.signals_generated) == 1
    assert res.signals_generated[0].symbol == "SOL/USDT"

    # Both WATCHLIST_ADD and SIGNAL_ENTRY persisted to notifications table
    notifs = notifier.list_notifications()
    assert len(notifs) == 2

    # Second run on same candle won't duplicate signal (active signal + fingerprint dedup)
    res2 = runner.run_once()
    assert len(res2.signals_generated) == 0

    # STOP file prevents any scanning/new signals
    Path(cfg.paths.stop_file).write_text("STOP\n", encoding="utf-8")
    res_stop = runner.run_once()
    assert res_stop.halted is True
    assert res_stop.signals_generated == []
