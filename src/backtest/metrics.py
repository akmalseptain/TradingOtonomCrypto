"""Backtest performance metrics and anti-overfitting / sample-size warnings."""

from __future__ import annotations

import math
from datetime import UTC, datetime
from typing import Any

import numpy as np
import pandas as pd

from src.backtest.models import BacktestTrade


def compute_backtest_metrics(
    trades: list[BacktestTrade],
    equity_curve: pd.DataFrame,
    *,
    starting_equity: float,
    start_ts: int,
    end_ts: int,
    buy_and_hold_return_pct: float | None = None,
    exposure_bars: int = 0,
    total_bars: int = 0,
) -> tuple[dict[str, Any], list[str]]:
    """Compute risk/return metrics and automatic statistical warnings."""
    final_equity = (
        float(equity_curve["equity"].iloc[-1])
        if equity_curve is not None and len(equity_curve) > 0
        else float(starting_equity)
    )
    total_return_pct = (
        ((final_equity - starting_equity) / starting_equity) * 100.0 if starting_equity > 0 else 0.0
    )

    elapsed_days = max(1.0, (end_ts - start_ts) / 86_400.0) if end_ts > start_ts else 1.0
    years = elapsed_days / 365.0
    if starting_equity > 0 and final_equity > 0 and years > 0:
        cagr_pct = ((final_equity / starting_equity) ** (1.0 / years) - 1.0) * 100.0
    elif final_equity <= 0:
        cagr_pct = -100.0
    else:
        cagr_pct = 0.0

    max_dd_pct = 0.0
    max_dd_abs = 0.0
    sharpe = 0.0
    sortino = 0.0

    if equity_curve is not None and len(equity_curve) > 0:
        eq_vals = equity_curve["equity"].to_numpy(dtype=np.float64)
        peaks = np.maximum.accumulate(eq_vals)
        dd_abs_arr = peaks - eq_vals
        dd_pct_arr = np.where(peaks > 0, (dd_abs_arr / peaks) * 100.0, 0.0)
        max_dd_abs = float(np.max(dd_abs_arr))
        max_dd_pct = float(np.max(dd_pct_arr))

        # Resample equity curve to daily closes for annualized Sharpe/Sortino (365 crypto days).
        eq_tmp = equity_curve.copy()
        eq_tmp["dt"] = pd.to_datetime(eq_tmp["ts"], unit="s", utc=True)
        daily_eq = eq_tmp.set_index("dt")["equity"].resample("1D").last().dropna()
        daily_rets = daily_eq.pct_change().dropna()
        if len(daily_rets) >= 2:
            mean_ret = float(daily_rets.mean())
            std_ret = float(daily_rets.std(ddof=1))
            if std_ret > 0 and math.isfinite(std_ret):
                sharpe = (mean_ret / std_ret) * math.sqrt(365.0)
            downside = daily_rets[daily_rets < 0]
            if len(downside) >= 1:
                down_std = float(np.sqrt(np.mean(np.square(downside.to_numpy(dtype=float)))))
                if down_std > 0 and math.isfinite(down_std):
                    sortino = (mean_ret / down_std) * math.sqrt(365.0)

    trade_count = len(trades)
    wins = [t for t in trades if t.pnl_net > 0]
    losses = [t for t in trades if t.pnl_net <= 0]

    win_rate_pct = (len(wins) / trade_count) * 100.0 if trade_count > 0 else 0.0
    gross_win = sum(t.pnl_net for t in wins)
    gross_loss = abs(sum(t.pnl_net for t in losses))
    profit_factor = (
        round(gross_win / gross_loss, 3)
        if gross_loss > 0
        else (float("inf") if gross_win > 0 else 0.0)
    )

    win_pcts = [(t.pnl_net / t.notional_entry) * 100.0 for t in wins if t.notional_entry > 0]
    loss_pcts = [(t.pnl_net / t.notional_entry) * 100.0 for t in losses if t.notional_entry > 0]
    all_pcts = [(t.pnl_net / t.notional_entry) * 100.0 for t in trades if t.notional_entry > 0]

    avg_win_pct = float(np.mean(win_pcts)) if win_pcts else 0.0
    avg_loss_pct = float(np.mean(loss_pcts)) if loss_pcts else 0.0
    payoff_ratio = (
        abs(avg_win_pct / avg_loss_pct)
        if avg_loss_pct < 0
        else (float("inf") if avg_win_pct > 0 else 0.0)
    )
    expectancy_r = float(np.mean([t.r_multiple for t in trades])) if trades else 0.0
    expectancy_pct = float(np.mean(all_pcts)) if all_pcts else 0.0
    exposure_time_pct = (exposure_bars / total_bars) * 100.0 if total_bars > 0 else 0.0

    per_coin_map: dict[str, dict[str, Any]] = {}
    per_month_map: dict[str, dict[str, Any]] = {}
    for t in trades:
        c = per_coin_map.setdefault(
            t.symbol, {"symbol": t.symbol, "trades": 0, "wins": 0, "pnl_net": 0.0}
        )
        c["trades"] += 1
        c["wins"] += 1 if t.pnl_net > 0 else 0
        c["pnl_net"] += t.pnl_net

        m_key = datetime.fromtimestamp(t.exit_ts, tz=UTC).strftime("%Y-%m")
        m = per_month_map.setdefault(
            m_key, {"month": m_key, "trades": 0, "wins": 0, "pnl_net": 0.0}
        )
        m["trades"] += 1
        m["wins"] += 1 if t.pnl_net > 0 else 0
        m["pnl_net"] += t.pnl_net

    per_coin = [
        {
            "symbol": row["symbol"],
            "trades": row["trades"],
            "win_rate_pct": round((row["wins"] / row["trades"]) * 100.0, 2),
            "pnl_net": round(row["pnl_net"], 2),
        }
        for row in sorted(per_coin_map.values(), key=lambda x: (-x["trades"], x["symbol"]))
    ]
    per_month = [
        {
            "month": row["month"],
            "trades": row["trades"],
            "win_rate_pct": round((row["wins"] / row["trades"]) * 100.0, 2),
            "pnl_net": round(row["pnl_net"], 2),
        }
        for row in sorted(per_month_map.values(), key=lambda x: x["month"])
    ]

    warnings: list[str] = []
    if trade_count < 100:
        warnings.append(
            f"Jumlah trade ({trade_count}) < 100: hasil belum cukup kuat secara statistik."
        )

    top3_profit_share_pct = 0.0
    if wins:
        sorted_wins = sorted((t.pnl_net for t in wins), reverse=True)
        top3_sum = sum(sorted_wins[:3])
        if gross_win > 0:
            top3_profit_share_pct = (top3_sum / gross_win) * 100.0
        total_net_pnl = sum(t.pnl_net for t in trades)
        pnl_without_top3 = total_net_pnl - top3_sum
        if len(wins) >= 4 and (
            top3_profit_share_pct >= 50.0 or (total_net_pnl > 0 >= pnl_without_top3)
        ):
            warnings.append(
                f"Ketergantungan tinggi pada outlier: top 3 trade menyumbang "
                f"{top3_profit_share_pct:.1f}% dari total profit kotor."
            )

    excess_return_pct = (
        round(total_return_pct - buy_and_hold_return_pct, 2)
        if buy_and_hold_return_pct is not None
        else None
    )

    metrics: dict[str, Any] = {
        "trade_count": trade_count,
        "win_rate_pct": round(win_rate_pct, 2),
        "total_return_pct": round(total_return_pct, 2),
        "buy_and_hold_return_pct": (
            round(buy_and_hold_return_pct, 2) if buy_and_hold_return_pct is not None else None
        ),
        "excess_return_pct": excess_return_pct,
        "cagr_pct": round(cagr_pct, 2),
        "max_drawdown_pct": round(max_dd_pct, 2),
        "max_drawdown_abs": round(max_dd_abs, 2),
        "sharpe": round(sharpe, 3),
        "sortino": round(sortino, 3),
        "profit_factor": profit_factor,
        "avg_win_pct": round(avg_win_pct, 3),
        "avg_loss_pct": round(avg_loss_pct, 3),
        "payoff_ratio": round(payoff_ratio, 3) if math.isfinite(payoff_ratio) else payoff_ratio,
        "expectancy_r": round(expectancy_r, 4),
        "expectancy_pct": round(expectancy_pct, 3),
        "exposure_time_pct": round(exposure_time_pct, 2),
        "top3_profit_share_pct": round(top3_profit_share_pct, 2),
        "total_fees": round(sum(t.fee_total for t in trades), 4),
        "total_slippage_cost": round(sum(t.slippage_cost for t in trades), 4),
        "per_coin": per_coin,
        "per_month": per_month,
    }
    return metrics, warnings
