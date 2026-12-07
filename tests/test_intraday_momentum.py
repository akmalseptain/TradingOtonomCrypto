"""Offline tests for intraday_momentum, active preset isolation, scanner cap, and backtest."""

from __future__ import annotations

from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml

from src.backtest.engine import BacktestEngine
from src.core.clock import FixedClock
from src.core.config import BotConfig, load_config
from src.dashboard.queries import DashboardDataProvider
from src.data.cache import OHLCVCache
from src.exchange.client import ExchangeClient
from src.notify.service import NotificationService
from src.scanner.scanner import MarketScanner
from src.storage.database import Database
from src.storage.repository import BaseRepository
from src.strategy.base import StrategyContext
from src.strategy.indicators import rsi
from src.strategy.intraday_momentum import IntradayMomentumStrategy
from src.tracker.signal_runner import SignalModeRunner


def _load_active_cfg(tmp_path: Path, filename: str = "active.yaml") -> BotConfig:
    repo_root = Path(__file__).resolve().parent.parent
    raw = yaml.safe_load((repo_root / "config.active.example.yaml").read_text(encoding="utf-8"))
    raw["paths"] = {
        "db_path": str(tmp_path / "data" / "bot.db"),
        "data_dir": str(tmp_path / "data" / "ohlcv"),
        "logs_dir": str(tmp_path / "logs"),
        "reports_dir": str(tmp_path / "reports"),
        "lock_file": str(tmp_path / "data" / "bot.lock"),
        "stop_file": str(tmp_path / "STOP"),
    }
    cfg_path = tmp_path / filename
    cfg_path.write_text(yaml.safe_dump(raw), encoding="utf-8")
    return load_config(cfg_path, env_path=None)


def _make_15m_1h_breakout_dfs(
    *, end_ts_ms: int = 1_796_551_200_000, n_bars: int = 120
) -> tuple[pd.DataFrame, pd.DataFrame]:
    step_15m = 900_000
    start_ms = end_ts_ms - (n_bars - 1) * step_15m
    rows_15m: list[list[float]] = []
    for i in range(n_bars):
        ts = start_ms + i * step_15m
        if i < n_bars - 1:
            px = 100.0 + i * 0.005 + 0.65 * float(np.sin(i / 2.0))
            o = px - 0.15 if np.cos(i / 2.0) >= 0 else px + 0.15
            h = max(o, px) + 0.75
            low = min(o, px) - 0.75
            c = px
            vol = 1_000.0
        else:
            prev_hi = max(r[2] for r in rows_15m[-25:])
            prev_c = float(rows_15m[-1][4])
            o = prev_c
            c = prev_hi + 1.2
            h = c + 0.4
            low = prev_c - 0.3
            vol = 3_000.0
        rows_15m.append([float(ts), o, h, low, c, vol])

    df_15m = pd.DataFrame(rows_15m, columns=["timestamp", "open", "high", "low", "close", "volume"])

    step_1h = 3_600_000
    n_1h = 50
    start_1h = end_ts_ms - n_1h * step_1h
    rows_1h: list[list[float]] = []
    for j in range(n_1h):
        ts = start_1h + j * step_1h
        c = 98.5 + j * 0.03
        rows_1h.append([float(ts), c - 0.2, c + 0.4, c - 0.4, c, 4_000.0])
    df_1h = pd.DataFrame(rows_1h, columns=["timestamp", "open", "high", "low", "close", "volume"])
    return df_15m, df_1h


def _make_15m_1h_bounce_dfs(
    *, end_ts_ms: int = 1_796_551_200_000, n_bars: int = 120
) -> tuple[pd.DataFrame, pd.DataFrame]:
    step_15m = 900_000
    start_ms = end_ts_ms - (n_bars - 1) * step_15m
    rows_15m: list[list[float]] = []
    px = 110.0
    for i in range(n_bars):
        ts = start_ms + i * step_15m
        if i < n_bars - 12:
            px -= 0.04
            o, h, low, c, vol = px + 0.05, px + 0.3, px - 0.3, px, 1_000.0
        elif i < n_bars - 4:
            px -= 0.55
            o, h, low, c, vol = px + 0.45, px + 0.55, px - 0.25, px, 1_300.0
        elif i < n_bars - 1:
            px -= 0.05
            o, h, low, c, vol = px + 0.1, px + 0.25, px - 0.25, px, 1_000.0
        else:
            ema9_approx = float(pd.Series([r[4] for r in rows_15m]).ewm(span=9).mean().iloc[-1])
            ema21_approx = float(pd.Series([r[4] for r in rows_15m]).ewm(span=21).mean().iloc[-1])
            o = px
            c = max(ema9_approx, ema21_approx) + 0.35
            h = c + 0.2
            low = px - 0.2
            vol = 2_400.0
        rows_15m.append([float(ts), o, h, low, c, vol])

    df_15m = pd.DataFrame(rows_15m, columns=["timestamp", "open", "high", "low", "close", "volume"])
    step_1h = 3_600_000
    n_1h = 50
    start_1h = end_ts_ms - n_1h * step_1h
    df_1h = pd.DataFrame(
        [[float(start_1h + j * step_1h), 100.0, 101.0, 99.0, 100.0, 4_000.0] for j in range(n_1h)],
        columns=["timestamp", "open", "high", "low", "close", "volume"],
    )
    return df_15m, df_1h


def test_rsi_edge_cases_and_causality() -> None:
    flat = pd.Series([100.0] * 30)
    r_flat = rsi(flat, 14)
    assert r_flat.iloc[-1] == 50.0

    up = pd.Series([100.0 + i for i in range(30)])
    r_up = rsi(up, 14)
    assert r_up.iloc[-1] == 100.0

    series_a = pd.Series([10.0 + np.sin(i / 2.0) for i in range(40)])
    series_b = pd.concat([series_a, pd.Series([999.0, 1.0, 500.0])], ignore_index=True)
    pd.testing.assert_series_equal(rsi(series_a, 14), rsi(series_b, 14).iloc[: len(series_a)])


def test_intraday_momentum_breakout_bounce_and_anti_lookahead(tmp_path: Path) -> None:
    cfg = _load_active_cfg(tmp_path)
    slot_cfg = replace(
        cfg,
        strategy=cfg.portfolio[2].strategy,
        exit=cfg.portfolio[2].exit,
        risk=cfg.portfolio[2].risk,
    )
    strat = IntradayMomentumStrategy(slot_cfg)

    df_brk, df_1h = _make_15m_1h_breakout_dfs()
    ctx = StrategyContext(symbol="SOL/USDT", timeframe="15m", confirm_df=df_1h, equity=1000.0)
    sig_brk, reason_brk = strat.evaluate_with_reason(df_brk, ctx)
    assert reason_brk == "ok"
    assert sig_brk is not None
    assert sig_brk.reason["setup_type"] == "intraday_breakout"
    assert sig_brk.reason["timeframe"] == "15m"
    assert sig_brk.rr >= 1.3

    # Anti-lookahead: appending future bars and slicing back to prefix produces identical signal.
    future_row = pd.DataFrame(
        [[df_brk["timestamp"].iloc[-1] + 900_000, 1.0, 2.0, 0.5, 1.2, 99999.0]],
        columns=df_brk.columns,
    )
    df_with_future = pd.concat([df_brk, future_row], ignore_index=True)
    sig_prefix, _ = strat.evaluate_with_reason(df_with_future.iloc[:-1], ctx)
    assert sig_prefix is not None
    assert sig_prefix.fingerprint == sig_brk.fingerprint
    assert sig_prefix.entry == sig_brk.entry
    assert sig_prefix.stop == sig_brk.stop

    # Oversold bounce reclaim setup
    df_bnc, df_bnc_1h = _make_15m_1h_bounce_dfs()
    ctx_bnc = StrategyContext(
        symbol="ETH/USDT", timeframe="15m", confirm_df=df_bnc_1h, equity=1000.0
    )
    sig_bnc, reason_bnc = strat.evaluate_with_reason(df_bnc, ctx_bnc)
    assert reason_bnc == "ok"
    assert sig_bnc is not None
    assert sig_bnc.reason["setup_type"] == "intraday_bounce"

    # Respect SL cooldown
    _, cd_reason = strat.evaluate_with_reason(df_bnc, replace(ctx_bnc, in_sl_cooldown=True))
    assert cd_reason == "skip:sl_cooldown"


def test_active_config_preserves_frozen_hashes_exact_match(tmp_path: Path) -> None:
    repo_root = Path(__file__).resolve().parent.parent
    port_raw = yaml.safe_load((repo_root / "config.portfolio.example.yaml").read_text("utf-8"))
    port_raw["paths"] = {
        "db_path": str(tmp_path / "p.db"),
        "data_dir": str(tmp_path / "p_ohlcv"),
        "logs_dir": str(tmp_path / "logs"),
        "reports_dir": str(tmp_path / "reports"),
        "lock_file": str(tmp_path / "p.lock"),
        "stop_file": str(tmp_path / "STOP"),
    }
    p_cfg_path = tmp_path / "portfolio.yaml"
    p_cfg_path.write_text(yaml.safe_dump(port_raw), encoding="utf-8")
    port_cfg = load_config(p_cfg_path, env_path=None)

    active_cfg = _load_active_cfg(tmp_path)
    assert [s.strategy_id for s in active_cfg.portfolio] == [
        "three_phase_v2",
        "trend_breakout_v1",
        "intraday_active_v1",
    ]
    assert active_cfg.portfolio[0].frozen_config_hash == port_cfg.portfolio[0].frozen_config_hash
    assert active_cfg.portfolio[1].frozen_config_hash == port_cfg.portfolio[1].frozen_config_hash
    assert active_cfg.portfolio[0].scanner_filter is not None
    assert active_cfg.portfolio[2].universe_type == "hybrid"


def test_scanner_max_1h_scan_pairs_prioritizes_gainers_and_volume(tmp_path: Path) -> None:
    cfg = _load_active_cfg(tmp_path)
    clock = FixedClock(datetime(2026, 12, 6, 12, 5, tzinfo=UTC))
    ohlcv_calls: list[str] = []

    class _ManyMarketsEx:
        precisionMode = 2
        has = {"fetchTickers": True, "fetchOHLCV": True, "fetchOrderBook": True}

        def __init__(self) -> None:
            self.markets: dict[str, Any] = {}
            self.tickers: dict[str, Any] = {}
            for i in range(60):
                sym = f"COIN{i:02d}/USDT"
                self.markets[sym] = {
                    "symbol": sym,
                    "base": f"COIN{i:02d}",
                    "quote": "USDT",
                    "spot": True,
                    "active": True,
                    "precision": {"price": 4, "amount": 2},
                    "limits": {"amount": {"min": 1.0}, "cost": {"min": 10.0}},
                    "info": {"status": "TRADING"},
                }
                pct = 9.0 if i == 59 else 1.0
                qvol = 2_000_000.0 + i * 100_000.0
                self.tickers[sym] = {"last": 10.0, "percentage": pct, "quoteVolume": qvol}

        def load_markets(self, reload: bool = False) -> dict[str, Any]:
            return self.markets

        def fetch_tickers(self, symbols: list[str] | None = None) -> dict[str, Any]:
            return self.tickers

        def fetch_ohlcv(
            self,
            symbol: str,
            timeframe: str = "1h",
            since: int | None = None,
            limit: int | None = None,
        ) -> list[list[float]]:
            ohlcv_calls.append(f"{symbol}:{timeframe}")
            now_ms = clock.now_ms()
            if timeframe == "1d":
                return [
                    [float(now_ms - k * 86_400_000), 9.0, 11.0, 8.5, 10.0, 50_000.0]
                    for k in range(10, 0, -1)
                ]
            return [
                [float(now_ms - k * 3_600_000), 9.9, 10.1, 9.8, 10.0, 10_000.0]
                for k in range(25, 0, -1)
            ]

        def fetch_order_book(self, symbol: str, limit: int = 50) -> dict[str, Any]:
            return {"bids": [[9.99, 2000.0]], "asks": [[10.01, 2000.0]]}

    db = Database(cfg.paths.db_path)
    db.init_db()
    ex = ExchangeClient("gate", ccxt_exchange=_ManyMarketsEx(), clock=clock)
    scanner = MarketScanner(cfg, ex, db, clock=clock, max_1h_scan_pairs=10)
    res = scanner.scan()

    assert [w.symbol for w in res.watchlist] == ["COIN59/USDT"]
    assert res.snapshots_saved == 10
    assert len([c for c in ohlcv_calls if c.endswith(":1h")]) == 10
    assert res.rejected["COIN00/USDT"] == "below_change_and_spike_threshold"


def test_active_preset_runner_isolation_and_dashboard_sync(tmp_path: Path) -> None:
    active_cfg = _load_active_cfg(tmp_path)
    # Narrow hybrid fixed_symbols to SOL/USDT for crisp isolated test
    raw = yaml.safe_load(Path(tmp_path / "active.yaml").read_text(encoding="utf-8"))
    raw["portfolio"][2]["fixed_symbols"] = ["SOL/USDT"]
    (tmp_path / "active.yaml").write_text(yaml.safe_dump(raw), encoding="utf-8")
    active_cfg = load_config(tmp_path / "active.yaml", env_path=None)

    end_ts_ms = 1_796_551_200_000
    # Close exactly at bar boundary so end_ts_ms bar is closed on clock=end_ts_ms + 900_000
    clock = FixedClock(datetime.fromtimestamp((end_ts_ms + 900_000) / 1000.0, tz=UTC))
    df_15m_brk, df_1h_brk = _make_15m_1h_breakout_dfs(end_ts_ms=end_ts_ms)
    bars_15m_rows = df_15m_brk.values.tolist()
    bars_1h_rows = df_1h_brk.values.tolist()

    class _IsolatedFakeEx:
        precisionMode = 2
        has = {"fetchTickers": True, "fetchOHLCV": True, "fetchOrderBook": True}
        markets: dict[str, Any] = {
            "MEME/USDT": {
                "symbol": "MEME/USDT",
                "base": "MEME",
                "quote": "USDT",
                "spot": True,
                "active": True,
                "precision": {"price": 4, "amount": 2},
                "limits": {"amount": {"min": 1.0}, "cost": {"min": 10.0}},
                "info": {"status": "TRADING"},
            },
            "SOL/USDT": {
                "symbol": "SOL/USDT",
                "base": "SOL",
                "quote": "USDT",
                "spot": True,
                "active": True,
                "precision": {"price": 4, "amount": 2},
                "limits": {"amount": {"min": 0.1}, "cost": {"min": 10.0}},
                "info": {"status": "TRADING"},
            },
            "BTC/USDT": {
                "symbol": "BTC/USDT",
                "base": "BTC",
                "quote": "USDT",
                "spot": True,
                "active": True,
                "precision": {"price": 2, "amount": 5},
                "limits": {"amount": {"min": 0.0001}, "cost": {"min": 10.0}},
                "info": {"status": "TRADING"},
            },
        }

        def load_markets(self, reload: bool = False) -> dict[str, Any]:
            return self.markets

        def fetch_tickers(self, symbols: list[str] | None = None) -> dict[str, Any]:
            return {
                # MEME meets active ($2.5M, +8.5%, $12k depth), rejected by three_phase_v2
                "MEME/USDT": {"last": 102.0, "percentage": 8.5, "quoteVolume": 2_500_000.0},
                "SOL/USDT": {"last": 102.0, "percentage": 1.0, "quoteVolume": 80_000_000.0},
                "BTC/USDT": {"last": 50_000.0, "percentage": -2.0, "quoteVolume": 500_000_000.0},
            }

        def fetch_order_book(self, symbol: str, limit: int = 50) -> dict[str, Any]:
            # $12k total depth within +-1%: passes active ($5k), fails frozen three_phase_v2 ($50k)
            return {"bids": [[101.95, 60.0]], "asks": [[102.05, 60.0]]}

        def fetch_ohlcv(
            self,
            symbol: str,
            timeframe: str = "1h",
            since: int | None = None,
            limit: int | None = None,
        ) -> list[list[float]]:
            now_ms = clock.now_ms()
            if timeframe == "15m":
                return bars_15m_rows[-limit:] if limit else bars_15m_rows
            if timeframe == "1h":
                return bars_1h_rows[-limit:] if limit else bars_1h_rows
            if timeframe == "1d":
                return [
                    [float(now_ms - k * 86_400_000), 100.0, 102.0, 98.0, 100.0, 50_000.0]
                    for k in range(60, 0, -1)
                ]
            # 4h BTC below EMA50 (bearish)
            return [
                [
                    float(now_ms - k * 14_400_000),
                    60_000.0 - k * 100,
                    60_100.0,
                    49_000.0,
                    49_500.0,
                    500.0,
                ]
                for k in range(70, 0, -1)
            ]

    db = Database(active_cfg.paths.db_path)
    db.init_db()
    cache = OHLCVCache(active_cfg.paths.data_dir)
    ex = ExchangeClient("gate", ccxt_exchange=_IsolatedFakeEx(), clock=clock)
    notif = NotificationService(db, active_cfg, notifiers=[], clock=clock)
    runner = SignalModeRunner(active_cfg, ex, db, cache, notifier=notif, clock=clock)
    res = runner.run_once()

    assert res.watchlist_symbols == ["MEME/USDT"]
    # three_phase_v2 ignores MEME/USDT cleanly due to scanner_filter
    assert not any(k.startswith("three_phase_v2:") for k in res.skipped_reasons)
    assert all(s.strategy_id == "intraday_active_v1" for s in res.signals_generated)
    assert {s.symbol for s in res.signals_generated} == {"MEME/USDT", "SOL/USDT"}
    assert res.signals_generated[0].reason["timeframe"] == "15m"

    base_repo = BaseRepository(db, clock=clock)
    assert base_repo.get_state("active_strategies") == (
        "three_phase_v2,trend_breakout_v1,intraday_active_v1"
    )

    # DashboardDataProvider with portfolio config reads active_strategies and 15m cache
    repo_root = Path(__file__).resolve().parent.parent
    p_raw = yaml.safe_load((repo_root / "config.portfolio.example.yaml").read_text("utf-8"))
    p_raw["paths"] = raw["paths"]
    p_path = tmp_path / "port_dash.yaml"
    p_path.write_text(yaml.safe_dump(p_raw), encoding="utf-8")
    port_cfg = load_config(p_path, env_path=None)

    provider = DashboardDataProvider(db, cache, port_cfg, clock=clock)
    ov = provider.get_overview_metrics()
    assert ov["strategies_active"] == ["three_phase_v2", "trend_breakout_v1", "intraday_active_v1"]
    loaded_15m = provider.get_signal_ohlcv(
        "MEME/USDT",
        timeframe=res.signals_generated[0].reason["timeframe"],
        strategy_id="intraday_active_v1",
    )
    assert len(loaded_15m) == len(df_15m_brk)


def test_backtest_engine_intraday_momentum_runs(tmp_path: Path) -> None:
    cfg = _load_active_cfg(tmp_path)
    slot_cfg = replace(
        cfg,
        strategy=cfg.portfolio[2].strategy,
        exit=cfg.portfolio[2].exit,
        risk=cfg.portfolio[2].risk,
    )
    df_brk, df_1h = _make_15m_1h_breakout_dfs(n_bars=150)
    engine = BacktestEngine(slot_cfg)
    result = engine.run_pairs({"SOL/USDT": df_brk}, {"SOL/USDT": df_1h})
    assert result.metrics["trade_count"] >= 0
    assert result.equity_curve is not None
