"""Offline tests for read-only DashboardDataProvider, Plotly chart, and zero-secret boundary."""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path

import pandas as pd

from src.core.clock import FixedClock
from src.core.models import NotificationType, Signal
from src.dashboard.queries import DashboardDataProvider, build_signal_chart
from src.data.cache import OHLCVCache
from src.notify.service import NotificationService
from src.scanner.watchlist import WatchlistEntry, WatchlistManager
from src.storage.database import Database
from src.tracker.repository import SignalRepository
from tests.test_notify_and_tracker import _load_cfg
from tests.test_strategy import _build_valid_3phase_dfs


def test_dashboard_provider_empty_and_populated(tmp_path: Path) -> None:
    cfg = _load_cfg(tmp_path)
    db = Database(cfg.paths.db_path)
    db.init_db()
    cache = OHLCVCache(cfg.paths.data_dir)
    clock = FixedClock(datetime(2026, 12, 6, 12, 0, tzinfo=UTC))

    provider = DashboardDataProvider(db, cache, cfg, clock=clock)
    empty_overview = provider.get_overview_metrics()
    assert empty_overview["status"] == "RUNNING"
    assert empty_overview["equity"] == 1000.0
    assert empty_overview["total_signals"] == 0
    assert provider.get_watchlist_df().empty
    assert provider.get_signals_df().empty
    assert provider.get_open_positions_df().empty
    assert provider.get_trades_df().empty

    # Populate watchlist, signal, OHLCV cache, and notification
    WatchlistManager(db, clock=clock).update(
        [
            WatchlistEntry(
                symbol="SOL/USDT",
                score=4.2,
                price=109.2,
                change_24h_pct=20.0,
                quote_vol_24h=20_000_000.0,
                vol_1h=5_000_000.0,
                vol_ratio=5.0,
                vol_zscore=4.5,
                spread_pct=0.05,
                depth_1pct_usdt=45_000.0,
                listing_age_days=100.0,
                reason="test",
            )
        ]
    )
    sig = Signal(
        fingerprint="fp-dash-1",
        ts=int(clock.now_ts()),
        symbol="SOL/USDT",
        ref_close=109.2,
        entry=109.2,
        stop=107.0,
        tp1=113.5,
        trailing_pct=2.5,
        rr=1.95,
        suggested_size=1.0,
        reason={"peak_ts": int(clock.now_ts()) - 3600, "peak_high": 112.0, "pullback_low": 107.8},
    )
    SignalRepository(db, clock=clock).save_signal(sig)
    df_15m, _ = _build_valid_3phase_dfs()
    cache.save(cfg.exchange_id, "SOL/USDT", "15m", df_15m)
    NotificationService(db, cfg, notifiers=[], clock=clock).notify(
        NotificationType.SIGNAL_ENTRY, "Sinyal SOL/USDT", "Entry 109.2"
    )

    pop_overview = provider.get_overview_metrics()
    assert pop_overview["total_signals"] == 1
    assert pop_overview["unread_notifications"] == 1
    assert len(provider.get_watchlist_df()) == 1
    signals_df = provider.get_signals_df()
    assert len(signals_df) == 1

    # Chart generation works with populated and empty OHLCV
    fig = build_signal_chart(provider.get_signal_ohlcv("SOL/USDT"), signals_df.iloc[0].to_dict())
    assert len(fig.data) >= 3

    empty_fig = build_signal_chart(pd.DataFrame(), signals_df.iloc[0].to_dict())
    assert len(empty_fig.data) == 0

    provider.mark_all_notifications_read()
    assert provider.get_notifications_df(unread_only=True).empty


def test_dashboard_holds_zero_api_keys_or_credential_loaders() -> None:
    dash_dir = Path(__file__).resolve().parent.parent / "src" / "dashboard"
    forbidden = (
        "EXCHANGE_API_KEY",
        "EXCHANGE_API_SECRET",
        "TESTNET_API_KEY",
        "load_exchange_credentials",
    )
    for py_file in dash_dir.glob("*.py"):
        content = py_file.read_text(encoding="utf-8")
        for token in forbidden:
            assert token not in content, f"Forbidden secret token '{token}' found in {py_file}"


def test_dashboard_semi_pending_and_command_queue(tmp_path: Path) -> None:
    import pytest

    from src.core.models import Mode, SignalStatus

    cfg = _load_cfg(tmp_path)
    db = Database(cfg.paths.db_path)
    db.init_db()
    cache = OHLCVCache(cfg.paths.data_dir)
    clock = FixedClock(datetime(2026, 12, 6, 12, 0, tzinfo=UTC))
    provider = DashboardDataProvider(db, cache, cfg, clock=clock)

    sig = Signal(
        fingerprint="fp-semi-dash",
        ts=int(clock.now_ts()),
        symbol="JUP/USDT",
        ref_close=109.2,
        entry=109.2,
        stop=107.0,
        tp1=113.5,
        trailing_pct=2.5,
        rr=1.95,
        suggested_size=1.0,
        reason={"created_ts": int(clock.now_ts())},
        status=SignalStatus.PENDING,
        mode=Mode.SEMI,
    )
    sig_id, _ = SignalRepository(db, clock=clock).save_signal(sig)
    clock.advance(45)

    pend_df = provider.get_pending_signals_df()
    assert len(pend_df) == 1
    assert int(pend_df.iloc[0]["remaining_sec"]) == 255
    assert provider.get_overview_metrics()["pending_signals_count"] == 1

    provider.enqueue_buy(sig_id)
    provider.enqueue_ignore(sig_id)
    provider.enqueue_stop()
    provider.enqueue_resume()
    provider.enqueue_set_mode("semi")
    with pytest.raises(ValueError):
        provider.enqueue_set_mode("live")

    cmd_df = provider.get_recent_commands_df(limit=10)
    assert len(cmd_df) == 5
    assert list(cmd_df["command"]) == ["SET_MODE", "RESUME", "STOP", "IGNORE", "BUY"]
