"""Offline tests for TrendBreakoutStrategy, causal regime/ATR/Donchian indicators, and exits."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from main import main
from src.backtest.engine import BacktestEngine
from src.backtest.validation import run_is_oos_split, run_sensitivity_analysis, run_walk_forward
from src.core.config import load_config
from src.core.models import Mode
from src.data.cache import OHLCV_COLUMNS, OHLCVCache
from src.strategy import TrendBreakoutStrategy, build_strategy
from src.strategy.base import StrategyContext
from src.strategy.indicators import (
    align_regime_timeframe,
    atr,
    donchian_high_prior,
    donchian_low_prior,
)


def _load_breakout_config():
    cfg_path = Path(__file__).resolve().parent.parent / "config.trend_breakout.example.yaml"
    return load_config(cfg_path, env_path=None)


def _build_synthetic_trend_dfs(
    *, bullish_regime: bool = True
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Build 140 4h bars and 90 1d bars with a clean breakout followed by rally and reversal."""
    step_4h = 4 * 3600 * 1000
    step_1d = 24 * 3600 * 1000
    start_4h = 1_750_000_800_000  # aligned to 4h boundary

    rows_4h: list[list[float]] = []
    # Bars 0..79: gentle uptrend ranging 100..112 (so EMA50 < 110, Donchian30 high ~ 112.5)
    for i in range(80):
        ts = start_4h + i * step_4h
        base = 100.0 + i * 0.14
        o = base
        h = base + 1.4
        low_p = base - 1.4
        c = base + 0.2
        rows_4h.append([float(ts), o, h, low_p, c, 1000.0])

    # Bar 80: fresh Donchian30 breakout above prior highs (~112.5 -> close 116.0)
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

    # Daily confirm & regime starting well before start_4h so EMA50 & 14d RS are warmed up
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

    df_4h, _df_1d, df_btc = _build_synthetic_trend_dfs(bullish_regime=True)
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

    # Regime alignment strictly avoids future daily candles
    reg_full = align_regime_timeframe(df_4h, df_btc, "4h", "1d", slope_bars=5, rs_bars=14)
    reg_trunc = align_regime_timeframe(
        df_4h.iloc[:81], df_btc, "4h", "1d", slope_bars=5, rs_bars=14
    )
    assert float(reg_full["regime_close"].iloc[80]) == pytest.approx(
        float(reg_trunc["regime_close"].iloc[80])
    )
    assert float(reg_full["regime_ema50_prev"].iloc[80]) == pytest.approx(
        float(reg_trunc["regime_ema50_prev"].iloc[80])
    )
    assert float(reg_full["regime_ret"].iloc[80]) == pytest.approx(
        float(reg_trunc["regime_ret"].iloc[80])
    )


def test_trend_breakout_signal_regime_gate_and_anti_lookahead() -> None:
    cfg = _load_breakout_config()
    strat = TrendBreakoutStrategy(cfg)

    df_4h, df_1d, df_btc_bull = _build_synthetic_trend_dfs(bullish_regime=True)
    _df_4h_b, _df_1d_b, df_btc_bear = _build_synthetic_trend_dfs(bullish_regime=False)

    ctx_bull = StrategyContext(
        symbol="SOL/USDT",
        timeframe="4h",
        confirm_df=df_1d,
        regime_df=df_btc_bull,
        equity=1000.0,
        mode=Mode.SIGNAL,
    )
    sig, reason = strat.evaluate_with_reason(df_4h.iloc[:81], ctx_bull)
    assert reason == "ok" and sig is not None
    assert sig.stop < sig.entry
    assert (
        cfg.strategy.sl_min_pct
        <= ((sig.entry - sig.stop) / sig.entry) * 100.0
        <= cfg.exit.sl_max_pct
    )

    # Bearish BTC regime blocks entry cleanly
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

    # Underperforming altcoin (flat 1d return vs rising BTC) blocked by RS filter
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

    # Truncation invariance: mutating future bars 81..end must not change bar 80 decision
    df_mut = df_4h.copy()
    df_mut.loc[81:, "close"] = 9999.0
    df_mut.loc[81:, "high"] = 10000.0
    sig_trunc, _ = strat.evaluate_with_reason(df_mut.iloc[:81], ctx_bull)
    assert sig_trunc is not None
    assert sig_trunc.fingerprint == sig.fingerprint
    assert sig_trunc.stop == pytest.approx(sig.stop)


def test_backtest_engine_and_cli_with_trend_breakout(tmp_path: Path) -> None:
    cfg = _load_breakout_config()
    cfg_local = replace(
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
    df_4h, df_1d, df_btc = _build_synthetic_trend_dfs(bullish_regime=True)

    res = BacktestEngine(cfg_local).run_pairs(
        {"SOL/USDT": df_4h}, {"SOL/USDT": df_1d}, regime_df=df_btc
    )
    assert res.metrics["trade_count"] == 1
    tr = res.trades[0]
    assert tr.exit_reason == "donchian_exit"
    assert tr.pnl_net > 0
    assert tr.entry_ts == int(df_4h["timestamp"].iloc[81]) // 1000

    # Validation helpers run cleanly with regime_df and trend_breakout scenarios
    split = run_is_oos_split({"SOL/USDT": df_4h}, {"SOL/USDT": df_1d}, cfg_local, regime_df=df_btc)
    assert "in_sample" in split and "out_of_sample" in split
    wf = run_walk_forward({"SOL/USDT": df_4h}, {"SOL/USDT": df_1d}, cfg_local, regime_df=df_btc)
    assert len(wf) == 4
    sens = run_sensitivity_analysis(
        {"SOL/USDT": df_4h}, {"SOL/USDT": df_1d}, cfg_local, regime_df=df_btc
    )
    assert any(r["scenario"] == "entry_len_+20%" for r in sens)
    assert any(r["scenario"] == "donchian_exit_-20%" for r in sens)

    # CLI end-to-end with cached parquet + BTC regime file
    cache = OHLCVCache(cfg_local.paths.data_dir)
    cache.save("okx", "SOL/USDT", "4h", df_4h)
    cache.save("okx", "SOL/USDT", "1d", df_1d)
    cache.save("okx", "BTC/USDT", "1d", df_btc)

    import yaml

    raw_cfg = yaml.safe_load(
        (Path(__file__).resolve().parent.parent / "config.trend_breakout.example.yaml").read_text(
            encoding="utf-8"
        )
    )
    raw_cfg["paths"] = {
        "db_path": cfg_local.paths.db_path,
        "data_dir": cfg_local.paths.data_dir,
        "logs_dir": cfg_local.paths.logs_dir,
        "reports_dir": cfg_local.paths.reports_dir,
        "lock_file": cfg_local.paths.lock_file,
        "stop_file": cfg_local.paths.stop_file,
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
