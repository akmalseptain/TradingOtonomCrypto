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
        "from src.llm",
        "import src.llm",
    )
    for py_file in dash_dir.glob("*.py"):
        content = py_file.read_text(encoding="utf-8")
        for token in forbidden:
            assert token not in content, f"Forbidden secret/LLM token '{token}' found in {py_file}"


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


def test_dashboard_per_strategy_filtering_downtime_gaps_and_signal_commands(tmp_path: Path) -> None:
    """Verify per-strategy views, 4h/1h OHLCV resolution, downtime gaps, and STOP/RESUME."""
    import yaml

    from src.core.config import load_config
    from src.core.models import FirstTouch
    from src.exchange.client import ExchangeClient
    from src.storage.repository import BaseRepository
    from src.tracker.signal_runner import SignalModeRunner
    from tests.test_trend_breakout import _build_synthetic_trend_dfs

    repo_root = Path(__file__).resolve().parent.parent
    raw = yaml.safe_load((repo_root / "config.portfolio.example.yaml").read_text(encoding="utf-8"))
    raw["paths"] = {
        "db_path": str(tmp_path / "data" / "bot.db"),
        "data_dir": str(tmp_path / "data" / "ohlcv"),
        "logs_dir": str(tmp_path / "logs"),
        "reports_dir": str(tmp_path / "reports"),
        "lock_file": str(tmp_path / "data" / "bot.lock"),
        "stop_file": str(tmp_path / "STOP"),
    }
    cfg_path = tmp_path / "portfolio.yaml"
    cfg_path.write_text(yaml.safe_dump(raw), encoding="utf-8")
    cfg = load_config(cfg_path, env_path=None)

    db = Database(cfg.paths.db_path)
    db.init_db()
    cache = OHLCVCache(cfg.paths.data_dir)
    clock = FixedClock(datetime(2026, 12, 6, 12, 0, tzinfo=UTC))
    sig_repo = SignalRepository(db, clock=clock)
    base_repo = BaseRepository(db, clock=clock)

    s1_id, _ = sig_repo.save_signal(
        Signal(
            fingerprint="three_phase_v2:fp1",
            ts=int(clock.now_ts()) - 3600,
            symbol="SOL/USDT",
            ref_close=110.0,
            entry=110.0,
            stop=105.0,
            tp1=118.8,
            trailing_pct=4.5,
            rr=1.76,
            suggested_size=1.0,
            reason={"strategy_id": "three_phase_v2", "pullback_pct": 35.0},
            strategy_id="three_phase_v2",
            frozen_config_hash="hash_aaa",
        )
    )
    sig_repo.save_outcome(
        signal_id=s1_id,
        horizon="48h",
        price=105.0,
        return_pct=-4.54,
        mfe_pct=1.0,
        mae_pct=-4.8,
        first_touch=FirstTouch.SL,
        resolved_ts=int(clock.now_ts()),
    )

    s2_id, _ = sig_repo.save_signal(
        Signal(
            fingerprint="trend_breakout_v1:fp2",
            ts=int(clock.now_ts()) - 1800,
            symbol="ETH/USDT",
            ref_close=3000.0,
            entry=3000.0,
            stop=2850.0,
            tp1=3360.0,
            trailing_pct=5.0,
            rr=2.4,
            suggested_size=0.05,
            reason={"strategy_id": "trend_breakout_v1", "donchian_high": 2980.0},
            strategy_id="trend_breakout_v1",
            frozen_config_hash="hash_bbb",
        )
    )
    sig_repo.save_outcome(
        signal_id=s2_id,
        horizon="48h",
        price=3360.0,
        return_pct=12.0,
        mfe_pct=13.0,
        mae_pct=-1.0,
        first_touch=FirstTouch.TP,
        resolved_ts=int(clock.now_ts()),
    )

    df_4h, _, _ = _build_synthetic_trend_dfs(bullish_regime=True)
    cache.save(cfg.exchange_id, "ETH/USDT", "4h", df_4h)
    base_repo.record_downtime_gap(
        detected_ts=int(clock.now_ts()),
        prev_ts=int(clock.now_ts()) - 7200,
        gap_sec=7200,
        mode="signal",
        note="sleep test",
    )

    provider = DashboardDataProvider(db, cache, cfg, clock=clock)
    assert provider.get_strategy_ids() == ["three_phase_v2", "trend_breakout_v1"]

    overview = provider.get_overview_metrics()
    assert overview["downtime_gaps_count"] == 1
    assert overview["strategies_active"] == ["three_phase_v2", "trend_breakout_v1"]

    tb_df = provider.get_signals_df(strategy_id="trend_breakout_v1")
    assert len(tb_df) == 1
    assert tb_df.iloc[0]["symbol"] == "ETH/USDT"
    assert tb_df.iloc[0]["frozen_config_hash"] == "hash_bbb"

    # OHLCV resolves 4h for trend_breakout_v1 even though top-level tf_signal is 1h
    eth_4h = provider.get_signal_ohlcv("ETH/USDT", strategy_id="trend_breakout_v1")
    assert len(eth_4h) == len(df_4h)
    fig_tb = build_signal_chart(eth_4h, tb_df.iloc[0].to_dict())
    assert "trend_breakout_v1" in str(fig_tb.layout.title.text)

    # Per-strategy performance stays completely isolated
    perf_a = provider.get_signal_performance(strategy_id="three_phase_v2")
    perf_b = provider.get_signal_performance(strategy_id="trend_breakout_v1")
    assert perf_a["total_signals"] == 1 and perf_a["sl_first_count"] == 1
    assert perf_b["total_signals"] == 1 and perf_b["tp_first_count"] == 1

    gaps_df = provider.get_downtime_gaps_df()
    assert len(gaps_df) == 1 and int(gaps_df.iloc[0]["gap_sec"]) == 7200

    # Dashboard STOP / RESUME commands are honored cleanly by SignalModeRunner
    class _EmptyEx:
        has = {"fetchTickers": True, "fetchOHLCV": True, "fetchOrderBook": True}
        markets: dict[str, object] = {}

        def load_markets(self, reload: bool = False):
            return {}

        def fetch_tickers(self, symbols=None):
            return {}

    runner = SignalModeRunner(
        cfg,
        ExchangeClient("okx", ccxt_exchange=_EmptyEx(), clock=clock),
        db,
        cache,
        notifier=NotificationService(db, cfg, notifiers=[], clock=clock),
        clock=clock,
    )
    provider.enqueue_stop()
    res_stop = runner.run_once()
    assert res_stop.halted is True
    assert Path(cfg.paths.stop_file).exists()

    provider.enqueue_resume()
    res_resume = runner.run_once()
    assert res_resume.halted is False
    assert not Path(cfg.paths.stop_file).exists()
    assert base_repo.get_state("active_mode") == "signal"
    assert base_repo.get_state("active_exchange_id") == cfg.exchange_id

    # Fallback exchange in bot_state drives sidebar overview and chart OHLCV cache lookup
    cache.save("kucoin", "SOL/USDT", "1h", df_4h)
    base_repo.set_state("active_exchange_id", "kucoin")
    fb_overview = provider.get_overview_metrics()
    assert fb_overview["exchange_id"] == "kucoin"
    sol_df = provider.get_signal_ohlcv("SOL/USDT", strategy_id="three_phase_v2")
    assert len(sol_df) == len(df_4h)
    # If cache has no rows under fallback exchange yet, it falls back cleanly to cfg.exchange_id
    eth_fallback_df = provider.get_signal_ohlcv("ETH/USDT", strategy_id="trend_breakout_v1")
    assert len(eth_fallback_df) == len(df_4h)
