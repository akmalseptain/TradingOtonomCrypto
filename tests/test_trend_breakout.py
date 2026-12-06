"""Offline tests for TrendBreakoutStrategy, causal indicators, Donchian exits, and B1-B4 guards."""

from __future__ import annotations

from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

from main import main
from src.backtest.engine import BacktestEngine
from src.backtest.validation import run_is_oos_split, run_sensitivity_analysis, run_walk_forward
from src.core.clock import FixedClock
from src.core.config import load_config
from src.core.errors import ConfigError
from src.core.models import Mode
from src.data.cache import OHLCV_COLUMNS, OHLCVCache
from src.exchange.client import ExchangeClient
from src.execution.paper_broker import PaperBroker
from src.execution.position_manager import PositionManager
from src.execution.repository import ExecutionRepository
from src.notify.service import NotificationService
from src.risk.manager import RiskManager
from src.storage.database import Database
from src.storage.repository import BaseRepository
from src.strategy import TrendBreakoutStrategy, build_strategy
from src.strategy.base import StrategyContext
from src.strategy.indicators import (
    align_confirm_timeframe,
    align_regime_timeframe,
    atr,
    donchian_high_prior,
    donchian_low_prior,
)
from src.strategy.three_phase import ThreePhasePullbackStrategy
from src.strategy.trend_breakout import (
    evaluate_trend_breakout_at_index,
    precompute_trend_breakout_data,
)
from tests.test_strategy import _build_valid_3phase_dfs


def _load_breakout_config():
    cfg_path = Path(__file__).resolve().parent.parent / "config.trend_breakout.example.yaml"
    return load_config(cfg_path, env_path=None)


def _local_cfg(cfg, tmp_path: Path):
    return replace(
        cfg,
        paths=replace(
            cfg.paths,
            db_path=str(tmp_path / "bot.db"),
            data_dir=str(tmp_path / "ohlcv"),
            logs_dir=str(tmp_path / "logs"),
            reports_dir=str(tmp_path / "reports"),
            lock_file=str(tmp_path / "bot.lock"),
            stop_file=str(tmp_path / "STOP"),
        ),
    )


def _build_synthetic_trend_dfs(
    *, bullish_regime: bool = True
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Build 126 4h bars and 120 1d bars aligned to UTC boundaries."""
    step_4h = 4 * 3600 * 1000
    step_1d = 24 * 3600 * 1000
    # 2025-06-15 00:00:00 UTC (exact UTC midnight so 4h/1d boundaries are clean)
    start_4h = 1_749_945_600_000

    rows_4h: list[list[float]] = []
    # Bars 0..79: gentle uptrend ranging 100..112 (so EMA50 < 110, Donchian40 high ~ 112.5)
    for i in range(80):
        ts = start_4h + i * step_4h
        base = 100.0 + i * 0.14
        rows_4h.append([float(ts), base, base + 1.4, base - 1.4, base + 0.2, 1000.0])

    # Bar 80: fresh Donchian40 breakout above prior highs (~112.5 -> close 116.0)
    ts80 = start_4h + 80 * step_4h
    rows_4h.append([float(ts80), 111.5, 117.0, 111.0, 116.0, 2500.0])

    # Bars 81..95: sustained rally 116 -> 138
    for k in range(1, 16):
        ts = start_4h + (80 + k) * step_4h
        base = 116.0 + k * 1.4
        rows_4h.append([float(ts), base - 0.5, base + 2.0, base - 1.2, base + 1.0, 1500.0])

    # Bars 96..125: reversal dropping cleanly below 15-bar low
    for k in range(30):
        ts = start_4h + (96 + k) * step_4h
        base = 136.0 - k * 1.4
        rows_4h.append([float(ts), base + 0.5, base + 1.0, base - 2.0, base - 1.0, 1400.0])

    df_4h = pd.DataFrame(rows_4h, columns=list(OHLCV_COLUMNS))

    # Daily confirm & regime starting 70 days before start_4h so EMA50 & 14d RS are warmed up
    start_1d = start_4h - 70 * step_1d
    rows_1d: list[list[float]] = []
    rows_btc: list[list[float]] = []
    for j in range(120):
        ts = start_1d + j * step_1d
        # Coin grows ~0.5% per day (stronger than BTC's ~0.2% per day -> RS > BTC)
        c = 70.0 * (1.005**j)
        rows_1d.append([float(ts), c * 0.995, c * 1.01, c * 0.99, c, 10_000.0])
        bc = 50_000.0 * (1.002**j) if bullish_regime else 90_000.0 - j * 300.0
        rows_btc.append([float(ts), bc - 100.0, bc + 300.0, bc - 300.0, bc, 50_000.0])

    df_1d = pd.DataFrame(rows_1d, columns=list(OHLCV_COLUMNS))
    df_btc = pd.DataFrame(rows_btc, columns=list(OHLCV_COLUMNS))
    return df_4h, df_1d, df_btc


def test_breakout_preset_config_and_causal_indicators() -> None:
    cfg = _load_breakout_config()
    assert cfg.live_enabled is False
    assert cfg.llm.enabled is False
    assert cfg.mode == Mode.SIGNAL
    assert cfg.strategy.name == "trend_breakout"
    assert cfg.strategy.entry_len == 40
    assert cfg.exit.donchian_exit_len == 15
    assert cfg.strategy.regime_symbol == "BTC/USDT"
    assert cfg.strategy.regime_slope_bars == 5
    assert cfg.strategy.rs_lookback_bars == 14
    assert isinstance(build_strategy(cfg), TrendBreakoutStrategy)

    df_4h, _df_1d, _df_btc = _build_synthetic_trend_dfs(bullish_regime=True)
    # Donchian channels strictly use prior bars (.shift(1))
    dh = donchian_high_prior(df_4h["high"], 5)
    dl = donchian_low_prior(df_4h["low"], 5)
    assert pd.isna(dh.iloc[4])
    assert float(dh.iloc[5]) == pytest.approx(float(df_4h["high"].iloc[:5].max()))
    assert float(dl.iloc[5]) == pytest.approx(float(df_4h["low"].iloc[:5].min()))

    # ATR is finite after warmup and causal
    a_full = atr(df_4h, 14)
    a_trunc = atr(df_4h.iloc[:81], 14)
    assert np.isfinite(float(a_full.iloc[80]))
    assert float(a_full.iloc[80]) == pytest.approx(float(a_trunc.iloc[80]), rel=1e-12)


def test_non_vacuous_anti_lookahead_and_4h_1d_boundary_alignment() -> None:
    """Mutate future signal, confirm, and regime bars WITHOUT pre-slicing; bar 80 must match."""
    cfg = _load_breakout_config()
    df_4h, df_1d, df_btc = _build_synthetic_trend_dfs(bullish_regime=True)

    step_4h = 4 * 3600 * 1000
    step_1d = 24 * 3600 * 1000
    bar80_close_ts = int(df_4h["timestamp"].iloc[80]) + step_4h

    # Strictly truncated datasets (only bars already closed at or before bar80_close_ts)
    df_4h_trunc = df_4h.iloc[:81].copy()
    df_1d_trunc = df_1d[df_1d["timestamp"] + step_1d <= bar80_close_ts].copy()
    df_btc_trunc = df_btc[df_btc["timestamp"] + step_1d <= bar80_close_ts].copy()

    # Full-length datasets with ALL future/unclosed bars aggressively mutated (NO pre-slicing!)
    df_4h_mut = df_4h.copy()
    df_4h_mut.loc[81:, ["open", "high", "low", "close", "volume"]] = [
        99_999.0,
        100_000.0,
        0.01,
        99_999.0,
        999_999.0,
    ]
    df_1d_mut = df_1d.copy()
    future_1d_mask = df_1d_mut["timestamp"] + step_1d > bar80_close_ts
    assert future_1d_mask.any()
    df_1d_mut.loc[future_1d_mask, ["open", "high", "low", "close", "volume"]] = [
        1.0,
        1.0,
        0.5,
        1.0,
        999_999.0,
    ]
    df_btc_mut = df_btc.copy()
    future_btc_mask = df_btc_mut["timestamp"] + step_1d > bar80_close_ts
    assert future_btc_mask.any()
    df_btc_mut.loc[future_btc_mask, ["open", "high", "low", "close", "volume"]] = [
        1.0,
        1.0,
        0.5,
        1.0,
        999_999.0,
    ]

    pre_trunc = precompute_trend_breakout_data(
        df_4h_trunc, df_1d_trunc, cfg, regime_df=df_btc_trunc
    )
    pre_mut = precompute_trend_breakout_data(df_4h_mut, df_1d_mut, cfg, regime_df=df_btc_mut)

    # Every causal precomputed feature at index 80 must be identical despite corrupted future bars
    for field_name in (
        "ema50",
        "atr14",
        "donchian_high",
        "donchian_low",
        "confirm_ema21",
        "confirm_ret",
        "regime_close",
        "regime_ema50",
        "regime_ema50_prev",
        "regime_ret",
    ):
        v_trunc = float(getattr(pre_trunc, field_name)[80])
        v_mut = float(getattr(pre_mut, field_name)[80])
        assert v_mut == pytest.approx(v_trunc, rel=1e-12, abs=1e-12), f"Leak in {field_name}"

    ctx_trunc = StrategyContext(
        symbol="SOL/USDT",
        timeframe="4h",
        confirm_df=df_1d_trunc,
        regime_df=df_btc_trunc,
        equity=1000.0,
        mode=Mode.SIGNAL,
    )
    ctx_mut = StrategyContext(
        symbol="SOL/USDT",
        timeframe="4h",
        confirm_df=df_1d_mut,
        regime_df=df_btc_mut,
        equity=1000.0,
        mode=Mode.SIGNAL,
    )
    sig_trunc, r_trunc = evaluate_trend_breakout_at_index(pre_trunc, 80, cfg, ctx_trunc)
    sig_mut, r_mut = evaluate_trend_breakout_at_index(pre_mut, 80, cfg, ctx_mut)
    assert r_trunc == "ok" and sig_trunc is not None
    assert r_mut == "ok" and sig_mut is not None
    assert sig_mut.fingerprint == sig_trunc.fingerprint
    assert sig_mut.entry == pytest.approx(sig_trunc.entry)
    assert sig_mut.stop == pytest.approx(sig_trunc.stop)
    assert sig_mut.tp1 == pytest.approx(sig_trunc.tp1)
    assert sig_mut.suggested_size == pytest.approx(sig_trunc.suggested_size)

    # Exact 4h -> 1d closed-bar boundary check:
    # Daily bar D opens 00:00 UTC and closes at D+1 00:00 UTC.
    # 4h bars opening 00:00, 04:00, 08:00, 12:00, 16:00 close at 04:00..20:00 (< D+1 00:00)
    # and MUST ONLY see day D-1. Only the 20:00 4h bar (closing at D+1 00:00) may see day D.
    day_d_open = 1_750_032_000_000  # 2025-06-16 00:00 UTC
    rows_d = []
    for k in range(60):
        ts = day_d_open - (58 - k) * step_1d
        # Set day D (k == 58) close to 9999.0; all prior days are 100.0
        c = 9999.0 if ts == day_d_open else 100.0
        rows_d.append([float(ts), c, c + 1.0, c - 1.0, c, 1000.0])
    df_daily = pd.DataFrame(rows_d, columns=list(OHLCV_COLUMNS))
    df_intraday = pd.DataFrame(
        [[float(day_d_open + h * step_4h), 100.0, 101.0, 99.0, 100.0, 100.0] for h in range(6)],
        columns=list(OHLCV_COLUMNS),
    )

    aligned_reg = align_regime_timeframe(
        df_intraday, df_daily, "4h", "1d", slope_bars=5, rs_bars=14
    )
    aligned_conf = align_confirm_timeframe(df_intraday, df_daily, "4h", "1d", rs_bars=14)
    # Bars 0..4 (00:00..16:00) must NOT leak day D's 9999.0 close
    for idx in range(5):
        assert float(aligned_reg["regime_close"].iloc[idx]) == pytest.approx(100.0)
        assert float(aligned_conf["confirm_close"].iloc[idx]) == pytest.approx(100.0)
    # Bar 5 (20:00, closes at D+1 00:00) is the first bar allowed to see day D
    assert float(aligned_reg["regime_close"].iloc[5]) == pytest.approx(9999.0)
    assert float(aligned_conf["confirm_close"].iloc[5]) == pytest.approx(9999.0)


def test_trend_breakout_regime_edges_and_btc_self_exemption() -> None:
    cfg = _load_breakout_config()
    strat = TrendBreakoutStrategy(cfg)
    df_4h, df_1d, df_btc_bull = _build_synthetic_trend_dfs(bullish_regime=True)
    _df_4h_b, _df_1d_b, df_btc_bear = _build_synthetic_trend_dfs(bullish_regime=False)

    # 1. Bearish BTC regime blocks entry cleanly
    ctx_bear = StrategyContext(
        symbol="SOL/USDT",
        timeframe="4h",
        confirm_df=df_1d,
        regime_df=df_btc_bear,
        equity=1000.0,
        mode=Mode.SIGNAL,
    )
    sig_bear, reason_bear = strat.evaluate_with_reason(df_4h.iloc[:81], ctx_bear)
    assert sig_bear is None and reason_bear == "regime_bearish"

    # 2. Missing or empty regime_df when regime_symbol is configured fails closed
    for missing_reg in (None, pd.DataFrame(columns=list(OHLCV_COLUMNS))):
        ctx_missing = StrategyContext(
            symbol="SOL/USDT",
            timeframe="4h",
            confirm_df=df_1d,
            regime_df=missing_reg,
            equity=1000.0,
            mode=Mode.SIGNAL,
        )
        sig_m, reason_m = strat.evaluate_with_reason(df_4h.iloc[:81], ctx_missing)
        assert sig_m is None and reason_m == "regime_bearish"

    # 3. regime_slope_bearish: BTC close > EMA50, but EMA50 is declining vs 5 bars ago
    step_4h = 4 * 3600 * 1000
    step_1d = 24 * 3600 * 1000
    bar80_close_ts = int(df_4h["timestamp"].iloc[80]) + step_4h
    closed_idx = df_btc_bull.index[df_btc_bull["timestamp"] + step_1d <= bar80_close_ts].tolist()
    last_closed = closed_idx[-1]

    df_btc_slope = df_btc_bull.copy()
    # Spike high earlier, then pull back so EMA50 declines, then rebound just above EMA50
    for idx in closed_idx[:-12]:
        df_btc_slope.loc[idx, ["open", "high", "low", "close"]] = [
            80_000.0,
            80_500.0,
            79_500.0,
            80_000.0,
        ]
    for idx in closed_idx[-12:-1]:
        df_btc_slope.loc[idx, ["open", "high", "low", "close"]] = [
            60_000.0,
            60_500.0,
            59_500.0,
            60_000.0,
        ]
    # Last closed day bounces above the falling EMA50 (~72k), keeping close > EMA50 while slope < 0
    df_btc_slope.loc[last_closed, ["open", "high", "low", "close"]] = [
        76_000.0,
        77_000.0,
        75_000.0,
        76_500.0,
    ]

    ctx_slope = StrategyContext(
        symbol="SOL/USDT",
        timeframe="4h",
        confirm_df=df_1d,
        regime_df=df_btc_slope,
        equity=1000.0,
        mode=Mode.SIGNAL,
    )
    sig_slope, reason_slope = strat.evaluate_with_reason(df_4h.iloc[:81], ctx_slope)
    assert sig_slope is None and reason_slope == "regime_slope_bearish"

    # 4. Underperforming altcoin blocked by RS filter
    df_1d_weak = df_1d.copy()
    df_1d_weak["close"] = 100.0
    ctx_weak = StrategyContext(
        symbol="SOL/USDT",
        timeframe="4h",
        confirm_df=df_1d_weak,
        regime_df=df_btc_bull,
        equity=1000.0,
        mode=Mode.SIGNAL,
    )
    sig_weak, reason_weak = strat.evaluate_with_reason(df_4h.iloc[:81], ctx_weak)
    assert sig_weak is None and reason_weak == "rs_below_benchmark"

    # 5. BTC/USDT self-exemption: confirm_df == regime_df (equal return, RS == 0) still passes!
    df_btc_confirm = df_btc_bull.copy()
    # Scale confirm close to ~100 so close_t (116) > confirm_ema21 while 14d return == BTC
    scale = 100.0 / float(df_btc_confirm["close"].iloc[last_closed])
    for col in ("open", "high", "low", "close"):
        df_btc_confirm[col] = df_btc_confirm[col] * scale
    ctx_btc_self = StrategyContext(
        symbol="BTC/USDT",
        timeframe="4h",
        confirm_df=df_btc_confirm,
        regime_df=df_btc_bull,
        equity=1000.0,
        mode=Mode.SIGNAL,
    )
    sig_btc, reason_btc = strat.evaluate_with_reason(df_4h.iloc[:81], ctx_btc_self)
    assert reason_btc == "ok" and sig_btc is not None


def test_b1_ieee754_sl_min_pct_floor_in_three_phase_and_engine() -> None:
    """Verify IEEE-754 edge prices do not spuriously reject clamped sl_min_pct=2.0%."""
    base_cfg = load_config(
        Path(__file__).resolve().parent.parent / "config.example.yaml", env_path=None
    )
    cfg_v2 = replace(
        base_cfg,
        strategy=replace(
            base_cfg.strategy,
            sl_min_pct=2.0,
            atr_sl_mult=0.1,  # Ensure sl_min_pct=2.0% binds (not ATR)
            regime_symbol="BTC/USDT",
            regime_tf="1h",
        ),
        exit=replace(base_cfg.exit, sl_max_pct=6.0, tp1_pct=8.0),
    )
    df_15m_base, df_1h_base = _build_valid_3phase_dfs()
    strat = ThreePhasePullbackStrategy(cfg_v2)

    # Build bullish BTC regime aligned with df_1h_base
    df_btc_bull = df_1h_base.copy()
    for i in range(len(df_btc_bull)):
        c = 50_000.0 + i * 100.0
        df_btc_bull.loc[i, ["open", "high", "low", "close"]] = [c - 50, c + 100, c - 100, c]
    # Add extra history so EMA50 on regime_df is warmed up
    step_1h = 3_600_000
    first_ts = int(df_btc_bull["timestamp"].iloc[0])
    extra_rows = []
    for k in range(40, 0, -1):
        c = 46_000.0 + (40 - k) * 90.0
        extra_rows.append([float(first_ts - k * step_1h), c - 50, c + 100, c - 100, c, 10_000.0])
    df_btc_bull = pd.concat(
        [pd.DataFrame(extra_rows, columns=list(OHLCV_COLUMNS)), df_btc_bull], ignore_index=True
    )

    # Prices where ((e - (e - e*0.02)) / e) * 100.0 < 2.0 in IEEE-754 float64
    base_entry = float(df_15m_base["close"].iloc[-1])
    for target_entry in (1.49604, 2.58804, 25.8804):
        assert ((target_entry - (target_entry - target_entry * 0.02)) / target_entry) * 100.0 < 2.0
        factor = target_entry / base_entry
        df_sig = df_15m_base.copy()
        df_conf = df_1h_base.copy()
        for col in ("open", "high", "low", "close"):
            df_sig[col] = df_sig[col] * factor
            df_conf[col] = df_conf[col] * factor

        ctx = StrategyContext(
            symbol="SOL/USDT",
            timeframe="15m",
            confirm_df=df_conf,
            regime_df=df_btc_bull,
            equity=1000.0,
            mode=Mode.SIGNAL,
        )
        sig, reason = strat.evaluate_with_reason(df_sig, ctx)
        assert reason == "ok", f"Unexpected rejection at price {target_entry}: {reason}"
        assert sig is not None

        # Append a follow-up bar at target_entry open so BacktestEngine enters at exact IEEE edge
        next_ts = float(df_sig["timestamp"].iloc[-1] + 900_000)
        df_sig_bt = pd.concat(
            [
                df_sig,
                pd.DataFrame(
                    [
                        [
                            next_ts,
                            target_entry,
                            target_entry * 1.09,
                            target_entry * 0.995,
                            target_entry * 1.085,
                            1000.0,
                        ]
                    ],
                    columns=list(OHLCV_COLUMNS),
                ),
            ],
            ignore_index=True,
        )
        res = BacktestEngine(cfg_v2).run_pairs(
            {"SOL/USDT": df_sig_bt}, {"SOL/USDT": df_conf}, regime_df=df_btc_bull
        )
        assert res.metrics["trade_count"] >= 1, f"Engine skipped IEEE edge price {target_entry}"

    # Verify bearish BTC regime also blocks ThreePhasePullbackStrategy when regime_symbol set
    df_btc_bear = df_btc_bull.copy()
    for i in range(len(df_btc_bear)):
        c = 80_000.0 - i * 300.0
        df_btc_bear.loc[i, ["open", "high", "low", "close"]] = [c + 50, c + 100, c - 100, c]
    ctx_bear = StrategyContext(
        symbol="SOL/USDT",
        timeframe="15m",
        confirm_df=df_1h_base,
        regime_df=df_btc_bear,
        equity=1000.0,
        mode=Mode.SIGNAL,
    )
    sig_b, reason_b = strat.evaluate_with_reason(df_15m_base, ctx_bear)
    assert sig_b is None and reason_b == "regime_bearish"


class _FakeDonchianExchange:
    """Minimal ccxt-like stub for offline PositionManager Donchian exit and recovery tests."""

    def __init__(self, bars_4h: list[list[float]]) -> None:
        self.bars_4h = bars_4h
        self.fetch_calls: list[dict[str, object]] = []
        self.markets = {
            "SOL/USDT": {
                "symbol": "SOL/USDT",
                "base": "SOL",
                "quote": "USDT",
                "spot": True,
                "active": True,
                "precision": {"price": 4, "amount": 4},
                "limits": {
                    "amount": {"min": 0.001},
                    "cost": {"min": 1.0},
                },
            }
        }

    def load_markets(self, reload: bool = False):
        return self.markets

    def fetch_ohlcv(
        self,
        symbol: str,
        timeframe: str = "4h",
        since: int | None = None,
        limit: int | None = None,
    ) -> list[list[float]]:
        self.fetch_calls.append(
            {"symbol": symbol, "timeframe": timeframe, "since": since, "limit": limit}
        )
        rows = self.bars_4h
        if since is not None:
            rows = [r for r in rows if int(r[0]) >= since]
        return rows[-limit:] if limit else rows


def test_position_manager_donchian_exit_sl_priority_and_downtime_lookback(tmp_path: Path) -> None:
    cfg = _local_cfg(_load_breakout_config(), tmp_path)
    cfg = replace(cfg, mode=Mode.PAPER)
    step_4h = 4 * 3600 * 1000
    base_ts = 1_749_945_600_000

    # Build 20 bars: bars 0..15 hold lows near 110.0; bar 16 closes at 107.0 (< donchian_low 110.0)
    # while staying ABOVE stop=100.0 -> must trigger donchian_exit.
    bars_don: list[list[float]] = []
    for i in range(16):
        ts = base_ts + i * step_4h
        bars_don.append([float(ts), 112.0, 125.0, 110.0, 114.0, 1000.0])
    bars_don.append([float(base_ts + 16 * step_4h), 113.0, 114.0, 106.5, 107.0, 1000.0])

    db = Database(cfg.paths.db_path)
    db.init_db()
    cache = OHLCVCache(cfg.paths.data_dir)
    last_close_ms = int(bars_don[-1][0]) + step_4h
    clock = FixedClock(datetime.fromtimestamp(last_close_ms / 1000.0, tz=UTC))
    fake = _FakeDonchianExchange(bars_don)
    client = ExchangeClient("okx", ccxt_exchange=fake, clock=clock)
    broker = PaperBroker(cfg, client, db, clock=clock)
    rm = RiskManager(cfg, db, clock=clock)
    notifier = NotificationService(db, cfg, notifiers=[], clock=clock)
    pm = PositionManager(cfg, client, cache, broker, db, rm, notifier, clock=clock)

    exec_repo = ExecutionRepository(db, clock=clock)
    opened_ts = int(bars_don[14][0] + step_4h) // 1000
    exec_repo.create_position(
        signal_id=None,
        symbol="SOL/USDT",
        qty=1.0,
        entry=112.0,
        stop=100.0,
        tp1=115.0,  # bar 15 high=125 >= tp1, MUST be ignored when donchian_exit_len >= 2
        trailing_state={"initial_stop": 100.0, "initial_qty": 1.0, "tp1_hit": False},
        opened_ts=opened_ts,
        mode="paper",
    )

    summary = pm.update_open_positions(now_ts=last_close_ms // 1000)
    assert summary.closed_positions == 1
    assert summary.partial_tp1_hits == 0
    trades = exec_repo.list_trades()
    assert len(trades) == 1
    assert trades[0]["exit_reason"] == "donchian_exit"

    # Priority 1 conservative SL MUST beat donchian_exit on the SAME candle in PositionManager
    bars_same = list(bars_don[:16])
    # Bar 16 hits BOTH low <= stop (100.0) AND close < donchian_low (110.0)
    bars_same.append([float(base_ts + 16 * step_4h), 112.0, 113.0, 98.0, 105.0, 1000.0])

    db2 = Database(str(tmp_path / "bot2.db"))
    db2.init_db()
    cache2 = OHLCVCache(str(tmp_path / "ohlcv2"))
    fake2 = _FakeDonchianExchange(bars_same)
    client2 = ExchangeClient("okx", ccxt_exchange=fake2, clock=clock)
    broker2 = PaperBroker(cfg, client2, db2, clock=clock)
    rm2 = RiskManager(cfg, db2, clock=clock)
    notifier2 = NotificationService(db2, cfg, notifiers=[], clock=clock)
    pm2 = PositionManager(cfg, client2, cache2, broker2, db2, rm2, notifier2, clock=clock)

    exec_repo2 = ExecutionRepository(db2, clock=clock)
    exec_repo2.create_position(
        signal_id=None,
        symbol="SOL/USDT",
        qty=1.0,
        entry=112.0,
        stop=100.0,
        tp1=130.0,
        trailing_state={"initial_stop": 100.0, "initial_qty": 1.0, "tp1_hit": False},
        opened_ts=opened_ts,
        mode="paper",
    )
    summary2 = pm2.update_open_positions(now_ts=last_close_ms // 1000)
    assert summary2.closed_positions == 1
    trades2 = exec_repo2.list_trades()
    assert len(trades2) == 1
    assert trades2[0]["exit_reason"] == "stop_loss"

    # Verify recover_from_downtime respects donchian_exit_len + 5 > 25 lookback
    cfg_long_don = replace(cfg, exit=replace(cfg.exit, donchian_exit_len=40))
    db3 = Database(str(tmp_path / "bot3.db"))
    db3.init_db()
    cache3 = OHLCVCache(str(tmp_path / "ohlcv3"))
    prev_hb = (base_ts // 1000) + 100 * 14_400
    now_after_gap = prev_hb + 10 * 14_400  # 40h sleep gap (> 4h threshold)
    clock3 = FixedClock(datetime.fromtimestamp(now_after_gap, tz=UTC))
    base_repo3 = BaseRepository(db3, clock=clock3)
    base_repo3.set_state("last_heartbeat_ts", str(prev_hb))
    exec_repo3 = ExecutionRepository(db3, clock=clock3)
    exec_repo3.create_position(
        signal_id=None,
        symbol="SOL/USDT",
        qty=1.0,
        entry=112.0,
        stop=100.0,
        tp1=130.0,
        trailing_state={"initial_stop": 100.0, "initial_qty": 1.0, "tp1_hit": False},
        opened_ts=prev_hb - 14_400,
        mode="paper",
    )
    fake3 = _FakeDonchianExchange([])
    client3 = ExchangeClient("okx", ccxt_exchange=fake3, clock=clock3)
    broker3 = PaperBroker(cfg_long_don, client3, db3, clock=clock3)
    rm3 = RiskManager(cfg_long_don, db3, clock=clock3)
    notifier3 = NotificationService(db3, cfg_long_don, notifiers=[], clock=clock3)
    pm3 = PositionManager(cfg_long_don, client3, cache3, broker3, db3, rm3, notifier3, clock=clock3)

    rec = pm3.recover_from_downtime(now_ts=now_after_gap)
    assert rec.gap_detected_sec == 10 * 14_400
    assert len(fake3.fetch_calls) == 1
    expected_since_ms = (prev_hb - 45 * 14_400) * 1000
    assert fake3.fetch_calls[0]["since"] == expected_since_ms


def test_backtest_engine_sl_beats_donchian_exit_same_candle(tmp_path: Path) -> None:
    """In BacktestEngine, Priority 1 SL must win over donchian_exit on the same candle."""
    cfg = _local_cfg(_load_breakout_config(), tmp_path)
    df_4h, df_1d, df_btc = _build_synthetic_trend_dfs(bullish_regime=True)
    # Bar 80 signals breakout -> entry on bar 81 open (~116.9, stop ~ 108.5).
    # Bar 82 crashes through BOTH stop (low=90.0 <= stop) AND donchian_low (close=95.0 < ~107).
    df_crash = df_4h.iloc[:85].copy()
    df_crash.loc[82, ["open", "high", "low", "close"]] = [116.0, 117.0, 90.0, 95.0]

    res = BacktestEngine(cfg).run_pairs(
        {"SOL/USDT": df_crash}, {"SOL/USDT": df_1d}, regime_df=df_btc
    )
    assert res.metrics["trade_count"] == 1
    assert res.trades[0].exit_reason == "stop_loss"


def test_b3_config_validation_regime_typing_and_rs_tf_match(tmp_path: Path) -> None:
    raw_base = yaml.safe_load(
        (Path(__file__).resolve().parent.parent / "config.trend_breakout.example.yaml").read_text(
            encoding="utf-8"
        )
    )

    def _try_load(mutator):
        data = yaml.safe_load(yaml.safe_dump(raw_base))
        mutator(data)
        p = tmp_path / "bad.yaml"
        p.write_text(yaml.safe_dump(data), encoding="utf-8")
        return load_config(p, env_path=None)

    # 1. rs_lookback_bars > 0 with tf_confirm != regime_tf must fail
    with pytest.raises(ConfigError, match="tf_confirm"):
        _try_load(lambda d: d["strategy"].update({"regime_tf": "4h", "rs_lookback_bars": 14}))

    # 2. regime_slope_bars > 0 with empty regime_symbol must fail
    with pytest.raises(ConfigError, match="regime_symbol"):
        _try_load(
            lambda d: d["strategy"].update(
                {"regime_symbol": "", "regime_slope_bars": 5, "rs_lookback_bars": 0}
            )
        )

    # 3. rs_lookback_bars > 0 with empty regime_symbol must fail
    with pytest.raises(ConfigError, match="regime_symbol"):
        _try_load(
            lambda d: d["strategy"].update(
                {"regime_symbol": "", "regime_slope_bars": 0, "rs_lookback_bars": 14}
            )
        )

    # 4. YAML boolean regime_symbol: true must fail
    with pytest.raises(ConfigError, match="regime_symbol"):
        _try_load(lambda d: d["strategy"].update({"regime_symbol": True}))


def test_b4_sensitivity_analysis_respects_donchian_exit_disabled(tmp_path: Path) -> None:
    cfg = _local_cfg(_load_breakout_config(), tmp_path)
    cfg_no_don = replace(cfg, exit=replace(cfg.exit, donchian_exit_len=0, tp1_pct=20.0))
    df_4h, df_1d, df_btc = _build_synthetic_trend_dfs(bullish_regime=True)

    sens = run_sensitivity_analysis(
        {"SOL/USDT": df_4h}, {"SOL/USDT": df_1d}, cfg_no_don, regime_df=df_btc
    )
    names = {r["scenario"] for r in sens}
    assert "donchian_exit_-20%" not in names
    assert "donchian_exit_+20%" not in names
    assert "tp1_-20%" in names
    assert "tp1_+20%" in names


def test_backtest_engine_and_cli_with_trend_breakout(tmp_path: Path) -> None:
    cfg = _local_cfg(_load_breakout_config(), tmp_path)
    df_4h, df_1d, df_btc = _build_synthetic_trend_dfs(bullish_regime=True)

    res = BacktestEngine(cfg).run_pairs({"SOL/USDT": df_4h}, {"SOL/USDT": df_1d}, regime_df=df_btc)
    assert res.metrics["trade_count"] == 1
    tr = res.trades[0]
    assert tr.exit_reason == "donchian_exit"
    assert tr.pnl_net > 0
    assert tr.entry_ts == int(df_4h["timestamp"].iloc[81]) // 1000

    # Validation helpers run cleanly with regime_df and trend_breakout scenarios
    split = run_is_oos_split({"SOL/USDT": df_4h}, {"SOL/USDT": df_1d}, cfg, regime_df=df_btc)
    assert "in_sample" in split and "out_of_sample" in split
    wf = run_walk_forward({"SOL/USDT": df_4h}, {"SOL/USDT": df_1d}, cfg, regime_df=df_btc)
    assert len(wf) == 4
    sens = run_sensitivity_analysis({"SOL/USDT": df_4h}, {"SOL/USDT": df_1d}, cfg, regime_df=df_btc)
    assert any(r["scenario"] == "entry_len_+20%" for r in sens)
    assert any(r["scenario"] == "donchian_exit_-20%" for r in sens)

    # CLI end-to-end with cached parquet + BTC regime file
    cache = OHLCVCache(cfg.paths.data_dir)
    cache.save("okx", "SOL/USDT", "4h", df_4h)
    cache.save("okx", "SOL/USDT", "1d", df_1d)
    cache.save("okx", "BTC/USDT", "1d", df_btc)

    raw_cfg = yaml.safe_load(
        (Path(__file__).resolve().parent.parent / "config.trend_breakout.example.yaml").read_text(
            encoding="utf-8"
        )
    )
    raw_cfg["paths"] = {
        "db_path": cfg.paths.db_path,
        "data_dir": cfg.paths.data_dir,
        "logs_dir": cfg.paths.logs_dir,
        "reports_dir": cfg.paths.reports_dir,
        "lock_file": cfg.paths.lock_file,
        "stop_file": cfg.paths.stop_file,
    }
    cfg_file = tmp_path / "tb.yaml"
    cfg_file.write_text(yaml.safe_dump(raw_cfg), encoding="utf-8")

    rc = main(
        [
            "--config",
            str(cfg_file),
            "backtest",
            "--exchange",
            "okx",
            "--pairs",
            "SOL/USDT",
            "--walk-forward",
            "--sensitivity",
        ]
    )
    assert rc == 0
    assert (tmp_path / "reports" / "backtest_pairs_trend_breakout_report.md").is_file()
