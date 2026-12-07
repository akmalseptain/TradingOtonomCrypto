"""Out-of-sample split, rolling walk-forward, and parameter/cost sensitivity validation."""

from __future__ import annotations

from dataclasses import replace
from typing import Any

import pandas as pd

from src.backtest.engine import BacktestEngine
from src.core.config import BotConfig


def _global_time_bounds(ohlcv_15m: dict[str, pd.DataFrame]) -> tuple[int, int]:
    starts = [int(df["timestamp"].min()) // 1000 for df in ohlcv_15m.values() if len(df) > 0]
    ends = [int(df["timestamp"].max()) // 1000 for df in ohlcv_15m.values() if len(df) > 0]
    if not starts or not ends:
        return 0, 0
    return min(starts), max(ends)


def run_is_oos_split(
    ohlcv_15m: dict[str, pd.DataFrame],
    ohlcv_1h: dict[str, pd.DataFrame],
    config: BotConfig,
    *,
    is_ratio: float = 0.70,
    regime_df: pd.DataFrame | None = None,
) -> dict[str, Any]:
    """Run 70% in-sample / 30% out-of-sample split and flag potential overfitting."""
    min_ts, max_ts = _global_time_bounds(ohlcv_15m)
    if max_ts <= min_ts:
        return {"in_sample": {}, "out_of_sample": {}, "split_ts": 0, "overfitting_warning": False}

    split_ts = int(min_ts + (max_ts - min_ts) * is_ratio)
    engine = BacktestEngine(config)
    is_res = engine.run_pairs(
        ohlcv_15m, ohlcv_1h, start_ts=min_ts, end_ts=split_ts, regime_df=regime_df
    )
    oos_res = engine.run_pairs(
        ohlcv_15m, ohlcv_1h, start_ts=split_ts + 1, end_ts=max_ts, regime_df=regime_df
    )

    is_exp = float(is_res.metrics.get("expectancy_r", 0.0))
    oos_exp = float(oos_res.metrics.get("expectancy_r", 0.0))
    is_ret = float(is_res.metrics.get("total_return_pct", 0.0))
    oos_ret = float(oos_res.metrics.get("total_return_pct", 0.0))

    overfit = False
    if is_exp > 0 and (oos_exp < 0 or oos_exp < 0.5 * is_exp):
        overfit = True
    if is_ret > 0 and oos_ret < 0:
        overfit = True

    return {
        "split_ts": split_ts,
        "in_sample": is_res.metrics,
        "out_of_sample": oos_res.metrics,
        "overfitting_warning": overfit,
    }


def run_walk_forward(
    ohlcv_15m: dict[str, pd.DataFrame],
    ohlcv_1h: dict[str, pd.DataFrame],
    config: BotConfig,
    *,
    n_folds: int = 4,
    train_ratio: float = 0.70,
    regime_df: pd.DataFrame | None = None,
) -> list[dict[str, Any]]:
    """Run rolling chronological walk-forward evaluation across n_folds windows."""
    min_ts, max_ts = _global_time_bounds(ohlcv_15m)
    if max_ts <= min_ts or n_folds < 1:
        return []

    span = max_ts - min_ts
    fold_span = span / n_folds
    engine = BacktestEngine(config)
    folds: list[dict[str, Any]] = []

    for fold_idx in range(n_folds):
        w_start = int(min_ts + fold_idx * fold_span)
        w_end = int(min_ts + (fold_idx + 1) * fold_span) if fold_idx + 1 < n_folds else max_ts
        w_split = int(w_start + (w_end - w_start) * train_ratio)
        train_res = engine.run_pairs(
            ohlcv_15m, ohlcv_1h, start_ts=w_start, end_ts=w_split, regime_df=regime_df
        )
        test_res = engine.run_pairs(
            ohlcv_15m, ohlcv_1h, start_ts=w_split + 1, end_ts=w_end, regime_df=regime_df
        )
        folds.append(
            {
                "fold": fold_idx + 1,
                "train_start": w_start,
                "train_end": w_split,
                "test_start": w_split + 1,
                "test_end": w_end,
                "train_trades": train_res.metrics["trade_count"],
                "train_return_pct": train_res.metrics["total_return_pct"],
                "train_expectancy_r": train_res.metrics["expectancy_r"],
                "test_trades": test_res.metrics["trade_count"],
                "test_return_pct": test_res.metrics["total_return_pct"],
                "test_expectancy_r": test_res.metrics["expectancy_r"],
                "test_pf": test_res.metrics["profit_factor"],
            }
        )
    return folds


def run_sensitivity_analysis(
    ohlcv_15m: dict[str, pd.DataFrame],
    ohlcv_1h: dict[str, pd.DataFrame],
    config: BotConfig,
    *,
    regime_df: pd.DataFrame | None = None,
) -> list[dict[str, Any]]:
    """Test robustness under +50% transaction costs and +/-20% key parameters."""
    scenarios: list[tuple[str, BotConfig]] = [
        ("baseline", config),
        (
            "costs_+50%",
            replace(
                config,
                costs=replace(
                    config.costs,
                    fee_pct=config.costs.fee_pct * 1.5,
                    slippage_pct=config.costs.slippage_pct * 1.5,
                ),
            ),
        ),
    ]

    if config.strategy.name in {"trend_breakout", "intraday_momentum"}:
        base_entry = config.strategy.entry_len
        scenarios.extend(
            [
                (
                    "entry_len_-20%",
                    replace(
                        config,
                        strategy=replace(config.strategy, entry_len=max(5, int(base_entry * 0.8))),
                    ),
                ),
                (
                    "entry_len_+20%",
                    replace(
                        config,
                        strategy=replace(config.strategy, entry_len=max(6, int(base_entry * 1.2))),
                    ),
                ),
            ]
        )
        if config.exit.donchian_exit_len >= 2:
            base_exit = config.exit.donchian_exit_len
            scenarios.extend(
                [
                    (
                        "donchian_exit_-20%",
                        replace(
                            config,
                            exit=replace(
                                config.exit, donchian_exit_len=max(2, int(base_exit * 0.8))
                            ),
                        ),
                    ),
                    (
                        "donchian_exit_+20%",
                        replace(
                            config,
                            exit=replace(
                                config.exit, donchian_exit_len=max(3, int(base_exit * 1.2))
                            ),
                        ),
                    ),
                ]
            )
        else:
            scenarios.extend(
                [
                    (
                        "tp1_-20%",
                        replace(
                            config,
                            exit=replace(config.exit, tp1_pct=max(0.5, config.exit.tp1_pct * 0.8)),
                        ),
                    ),
                    (
                        "tp1_+20%",
                        replace(
                            config,
                            exit=replace(config.exit, tp1_pct=config.exit.tp1_pct * 1.2),
                        ),
                    ),
                ]
            )
        scenarios.extend(
            [
                (
                    "atr_sl_mult_-20%",
                    replace(
                        config,
                        strategy=replace(
                            config.strategy, atr_sl_mult=max(0.5, config.strategy.atr_sl_mult * 0.8)
                        ),
                    ),
                ),
                (
                    "atr_sl_mult_+20%",
                    replace(
                        config,
                        strategy=replace(
                            config.strategy, atr_sl_mult=config.strategy.atr_sl_mult * 1.2
                        ),
                    ),
                ),
            ]
        )
    else:
        scenarios.extend(
            [
                (
                    "pump_vol_x_-20%",
                    replace(
                        config,
                        strategy=replace(
                            config.strategy, pump_vol_x=max(1.1, config.strategy.pump_vol_x * 0.8)
                        ),
                    ),
                ),
                (
                    "pump_vol_x_+20%",
                    replace(
                        config,
                        strategy=replace(
                            config.strategy, pump_vol_x=config.strategy.pump_vol_x * 1.2
                        ),
                    ),
                ),
                (
                    "pullback_-20%",
                    replace(
                        config,
                        strategy=replace(
                            config.strategy,
                            pullback_min=max(0.05, config.strategy.pullback_min * 0.8),
                            pullback_max=min(0.95, config.strategy.pullback_max * 0.8),
                        ),
                    ),
                ),
                (
                    "pullback_+20%",
                    replace(
                        config,
                        strategy=replace(
                            config.strategy,
                            pullback_min=min(0.90, config.strategy.pullback_min * 1.2),
                            pullback_max=min(0.98, config.strategy.pullback_max * 1.2),
                        ),
                    ),
                ),
                (
                    "tp1_-20%",
                    replace(
                        config,
                        exit=replace(config.exit, tp1_pct=max(0.5, config.exit.tp1_pct * 0.8)),
                    ),
                ),
                (
                    "tp1_+20%",
                    replace(
                        config,
                        exit=replace(config.exit, tp1_pct=config.exit.tp1_pct * 1.2),
                    ),
                ),
                (
                    "trailing_-20%",
                    replace(
                        config,
                        exit=replace(
                            config.exit, trailing_pct=max(0.5, config.exit.trailing_pct * 0.8)
                        ),
                    ),
                ),
                (
                    "trailing_+20%",
                    replace(
                        config,
                        exit=replace(config.exit, trailing_pct=config.exit.trailing_pct * 1.2),
                    ),
                ),
            ]
        )

    rows: list[dict[str, Any]] = []
    for name, cfg_variant in scenarios:
        res = BacktestEngine(cfg_variant).run_pairs(ohlcv_15m, ohlcv_1h, regime_df=regime_df)
        m = res.metrics
        rows.append(
            {
                "scenario": name,
                "trades": m["trade_count"],
                "win_rate_pct": m["win_rate_pct"],
                "return_pct": m["total_return_pct"],
                "profit_factor": m["profit_factor"],
                "expectancy_r": m["expectancy_r"],
                "max_dd_pct": m["max_drawdown_pct"],
            }
        )
    return rows
