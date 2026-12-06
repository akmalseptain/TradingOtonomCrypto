"""Offline tests for causal indicators, 3-phase strategy, anti-lookahead, and warmup."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.core.config import load_config
from src.core.models import Mode
from src.data.cache import OHLCV_COLUMNS
from src.strategy.base import StrategyContext
from src.strategy.indicators import (
    align_confirm_timeframe,
    ema,
    rolling_volume_mean_prior,
    vwap_intraday,
)
from src.strategy.three_phase import ThreePhasePullbackStrategy


def _load_default_config():
    cfg_path = Path(__file__).resolve().parent.parent / "config.example.yaml"
    return load_config(cfg_path, env_path=None)


def _build_valid_3phase_dfs() -> tuple[pd.DataFrame, pd.DataFrame]:
    # Align 80 15m bars ending at 2026-12-06 19:45 UTC (close 20:00 UTC),
    # and 30 1h bars ending at 19:00 UTC (close 20:00 UTC).
    end_15m_open = 1_796_587_200_000 - 900_000
    step_15m = 900_000
    start_15m = end_15m_open - 78 * step_15m

    rows_15m: list[list[float]] = []
    for i in range(80):
        ts = start_15m + i * step_15m
        if i < 70:
            rows_15m.append([float(ts), 101.8, 102.5, 101.2, 102.0, 1000.0])
        elif i < 75:
            rows_15m.append([float(ts), 101.5, 102.2, 100.0, 102.0, 1000.0])
        elif i == 75:
            # Peak P: 10x volume, high=112.0, low_awal=100.0 -> H=12.0
            rows_15m.append([float(ts), 102.0, 112.0, 101.5, 110.0, 10_000.0])
        elif i == 76:
            rows_15m.append([float(ts), 109.5, 110.5, 109.0, 109.8, 6_000.0])
        elif i == 77:
            # Pullback low=107.8 -> (112 - 107.8)/12 = 0.35 in [0.20, 0.50]
            rows_15m.append([float(ts), 109.0, 109.6, 107.8, 108.7, 4_500.0])
        elif i == 78:
            # Last bar: higher low (108.4 >= 107.8), vol=3000 <= 0.5 * 10000
            rows_15m.append([float(ts), 108.5, 109.5, 108.4, 109.2, 3_000.0])
        else:
            # Keep index 79 available if needed, slice [:79] for baseline test
            rows_15m.append([float(ts), 109.2, 113.0, 109.0, 112.5, 2_800.0])

    df_15m = pd.DataFrame(rows_15m[:79], columns=list(OHLCV_COLUMNS))

    step_1h = 3_600_000
    last_1h_open = 1_796_587_200_000 - step_1h
    start_1h = last_1h_open - 29 * step_1h
    rows_1h: list[list[float]] = []
    for j in range(30):
        ts = start_1h + j * step_1h
        c = 100.0 + j * 0.15
        rows_1h.append([float(ts), c - 0.2, c + 0.5, c - 0.5, c, 10_000.0])
    df_1h = pd.DataFrame(rows_1h, columns=list(OHLCV_COLUMNS))

    return df_15m, df_1h


def test_indicator_reference_values() -> None:
    s = pd.Series([10.0, 11.0, 12.0, 13.0, 14.0])
    e3 = ema(s, 3)
    # pandas ewm(span=3, adjust=False, min_periods=3): NaN for first 2, exact alpha=0.5 afterward
    assert pd.isna(e3.iloc[0]) and pd.isna(e3.iloc[1])
    # Full EWM from idx 0: [10, 10.5, 11.25, 12.125, 13.0625]
    assert float(e3.iloc[2]) == pytest.approx(11.25)
    assert float(e3.iloc[4]) == pytest.approx(13.0625)

    # VWAP intraday resets cleanly on UTC midnight
    day1 = 1_796_515_200_000  # 2026-12-06 00:00 UTC
    day2 = day1 + 86_400_000
    df = pd.DataFrame(
        [
            [day1, 10.0, 10.0, 10.0, 10.0, 100.0],
            [day1 + 900_000, 20.0, 20.0, 20.0, 20.0, 300.0],
            [day2, 50.0, 50.0, 50.0, 50.0, 100.0],
        ],
        columns=list(OHLCV_COLUMNS),
    )
    vw = vwap_intraday(df)
    assert float(vw.iloc[0]) == pytest.approx(10.0)
    assert float(vw.iloc[1]) == pytest.approx((10 * 100 + 20 * 300) / 400.0)
    assert float(vw.iloc[2]) == pytest.approx(50.0)

    vols = pd.Series([float(i + 1) for i in range(6)])
    prior_mean = rolling_volume_mean_prior(vols, window=3)
    assert pd.isna(prior_mean.iloc[2])
    assert float(prior_mean.iloc[3]) == pytest.approx(2.0)  # mean(1, 2, 3)


def test_align_confirm_timeframe_prevents_lookahead() -> None:
    # 1h bars: 14:00 (idx 21, close=100) and 15:00 (idx 22, close=200)
    base_1h = 1_796_500_800_000  # aligned to hour
    rows_1h = [
        [float(base_1h + i * 3_600_000), 100.0, 101.0, 99.0, 100.0 if i < 22 else 200.0, 1000.0]
        for i in range(23)
    ]
    df_1h = pd.DataFrame(rows_1h, columns=list(OHLCV_COLUMNS))

    t14_00 = base_1h + 21 * 3_600_000
    t15_00 = base_1h + 22 * 3_600_000
    # 15m opens: 15:00, 15:15, 15:30 must see 14:00 1h bar (100.0), NOT 15:00 (200.0).
    # 15:45 (closes at 16:00) is the first bar allowed to see 15:00 1h bar (200.0).
    df_15m = pd.DataFrame(
        [
            [float(t15_00), 100.0, 101.0, 99.0, 100.0, 100.0],
            [float(t15_00 + 900_000), 100.0, 101.0, 99.0, 100.0, 100.0],
            [float(t15_00 + 1_800_000), 100.0, 101.0, 99.0, 100.0, 100.0],
            [float(t15_00 + 2_700_000), 100.0, 101.0, 99.0, 100.0, 100.0],
        ],
        columns=list(OHLCV_COLUMNS),
    )
    assert t14_00 < t15_00

    aligned = align_confirm_timeframe(df_15m, df_1h, "15m", "1h")
    assert list(aligned["confirm_close"]) == [100.0, 100.0, 100.0, 200.0]


def test_three_phase_positive_signal_and_vwap_variant() -> None:
    cfg = _load_default_config()
    df_15m, df_1h = _build_valid_3phase_dfs()
    strat = ThreePhasePullbackStrategy(cfg)

    ctx = StrategyContext(
        symbol="SOL/USDT",
        timeframe="15m",
        confirm_df=df_1h,
        equity=2000.0,
        mode=Mode.SIGNAL,
        change_24h_pct=25.0,
        scanner_score=4.5,
    )
    sig, reason = strat.evaluate_with_reason(df_15m, ctx)

    assert reason == "ok"
    assert sig is not None
    assert sig.symbol == "SOL/USDT"
    assert sig.entry == pytest.approx(109.2)
    assert sig.stop == pytest.approx(107.8 * 0.998)
    assert sig.tp1 == pytest.approx(109.2 * 1.04)
    assert sig.rr >= 1.5
    assert sig.suggested_size > 0
    assert sig.reason["pullback_pct"] == pytest.approx(35.0)
    assert sig.reason["scanner_score"] == 4.5
    assert len(sig.fingerprint) == 24

    # Check VWAP trend_filter mode also triggers cleanly
    from dataclasses import replace

    from src.core.models import TrendFilter

    cfg_vwap = replace(cfg, strategy=replace(cfg.strategy, trend_filter=TrendFilter.VWAP))
    sig_vwap, reason_vwap = ThreePhasePullbackStrategy(cfg_vwap).evaluate_with_reason(df_15m, ctx)
    assert reason_vwap == "ok"
    assert sig_vwap is not None


def test_three_phase_negative_and_skip_cases() -> None:
    cfg = _load_default_config()
    df_15m, df_1h = _build_valid_3phase_dfs()
    strat = ThreePhasePullbackStrategy(cfg)
    base_ctx = StrategyContext(symbol="SOL/USDT", timeframe="15m", confirm_df=df_1h)

    # 1. Active signal/position
    _, r1 = strat.evaluate_with_reason(
        df_15m,
        StrategyContext(
            symbol="SOL/USDT", timeframe="15m", confirm_df=df_1h, has_active_signal_or_position=True
        ),
    )
    assert r1 == "skip:active_signal_or_position"

    # 2. SL cooldown
    _, r2 = strat.evaluate_with_reason(
        df_15m,
        StrategyContext(symbol="SOL/USDT", timeframe="15m", confirm_df=df_1h, in_sl_cooldown=True),
    )
    assert r2 == "skip:sl_cooldown"

    # 3. 24h gain > max_24h_gain_pct (60%)
    _, r3 = strat.evaluate_with_reason(
        df_15m,
        StrategyContext(symbol="SOL/USDT", timeframe="15m", confirm_df=df_1h, change_24h_pct=85.0),
    )
    assert r3 == "skip:max_24h_gain_exceeded"

    # 4. No pump peak
    no_pump = df_15m.copy()
    no_pump.loc[75, "volume"] = 1_500.0
    _, r4 = strat.evaluate_with_reason(no_pump, base_ctx)
    assert r4 == "no_pump_peak"

    # 5. Volume not strictly declining
    not_dry = df_15m.copy()
    not_dry.loc[78, "volume"] = 4_800.0
    _, r5 = strat.evaluate_with_reason(not_dry, base_ctx)
    assert r5 == "volume_not_drying"

    # 6. Distribution (red candle with rising volume after peak)
    dist_df = df_15m.copy()
    dist_df.loc[77, "open"] = 109.5
    dist_df.loc[77, "close"] = 108.5
    dist_df.loc[77, "volume"] = 7_500.0
    _, r6 = strat.evaluate_with_reason(dist_df, base_ctx)
    assert r6 == "skip:distribution_volume_up_on_red"

    # 7. Pullback too deep (> 50%)
    deep_pb = df_15m.copy()
    deep_pb.loc[77, "low"] = 104.5  # (112 - 104.5) / 12 = 62.5%
    _, r7 = strat.evaluate_with_reason(deep_pb, base_ctx)
    assert r7 == "pullback_out_of_range"

    # 8. Making new low on last candle
    new_low = df_15m.copy()
    new_low.loc[78, "low"] = 107.5  # < low[77]=107.8
    _, r8 = strat.evaluate_with_reason(new_low, base_ctx)
    assert r8 == "making_new_low"

    # 9. Confirm 1h below EMA21
    bad_1h = df_1h.copy()
    bad_1h["close"] = 150.0  # confirm EMA21 ~150 > 109.2
    _, r9 = strat.evaluate_with_reason(
        df_15m, StrategyContext(symbol="SOL/USDT", timeframe="15m", confirm_df=bad_1h)
    )
    assert r9 == "confirm_below_ema21"

    # 10. Confirm 1h emergency red volume spike
    emerg_1h = df_1h.copy()
    emerg_1h.loc[len(emerg_1h) - 1, "open"] = 108.0
    emerg_1h.loc[len(emerg_1h) - 1, "close"] = 104.5
    emerg_1h.loc[len(emerg_1h) - 1, "volume"] = 50_000.0  # 5x > 3x
    _, r10 = strat.evaluate_with_reason(
        df_15m, StrategyContext(symbol="SOL/USDT", timeframe="15m", confirm_df=emerg_1h)
    )
    assert r10 == "confirm_emergency_red_volume"

    # 11. SL wider than sl_max_pct (or R/R < 1.5)
    from dataclasses import replace

    tight_sl_cfg = replace(cfg, exit=replace(cfg.exit, sl_max_pct=0.5))
    _, r11 = ThreePhasePullbackStrategy(tight_sl_cfg).evaluate_with_reason(df_15m, base_ctx)
    assert r11 == "skip:sl_too_wide"


def test_anti_lookahead_truncation_invariance_and_warmup_convergence() -> None:
    cfg = _load_default_config()
    df_15m, df_1h = _build_valid_3phase_dfs()
    strat = ThreePhasePullbackStrategy(cfg)
    ctx_base = StrategyContext(symbol="SOL/USDT", timeframe="15m", confirm_df=df_1h, equity=1000.0)

    sig_trunc, _ = strat.evaluate_with_reason(df_15m, ctx_base)
    assert sig_trunc is not None

    # Append extreme violent future candles to both 15m and 1h; re-evaluate strictly up to t=78
    last_ts = int(df_15m["timestamp"].iloc[-1])
    future_15m = pd.DataFrame(
        [
            [last_ts + 900_000, 109.2, 500.0, 1.0, 400.0, 999_999.0],
            [last_ts + 1_800_000, 400.0, 800.0, 10.0, 50.0, 999_999.0],
        ],
        columns=list(OHLCV_COLUMNS),
    )
    full_15m = pd.concat([df_15m, future_15m], ignore_index=True)

    last_1h = int(df_1h["timestamp"].iloc[-1])
    future_1h = pd.DataFrame(
        [[last_1h + 3_600_000, 105.0, 999.0, 1.0, 900.0, 999_999.0]],
        columns=list(OHLCV_COLUMNS),
    )
    full_1h = pd.concat([df_1h, future_1h], ignore_index=True)

    # Truncating full_15m back to index 78 and passing full_1h must yield identical signal
    # because align_confirm_timeframe ignores future 1h candles beyond sig_close_ts.
    sig_with_future_1h, _ = strat.evaluate_with_reason(
        full_15m.iloc[: len(df_15m)].copy(),
        StrategyContext(symbol="SOL/USDT", timeframe="15m", confirm_df=full_1h, equity=1000.0),
    )
    assert sig_with_future_1h == sig_trunc

    # Recursive warmup convergence check: EMA21 stabilizes within < 1e-6 after 150 bars
    rng = np.random.default_rng(42)
    closes_long = pd.Series(100.0 + np.cumsum(rng.normal(0.0, 0.5, size=400)))
    ema_full = ema(closes_long, 21).iloc[-1]
    ema_150 = ema(closes_long.iloc[-150:].reset_index(drop=True), 21).iloc[-1]
    assert abs(float(ema_full) - float(ema_150)) < 1e-6
