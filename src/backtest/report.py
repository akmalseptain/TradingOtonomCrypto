"""Markdown and CSV artifact writers for backtest results."""

from __future__ import annotations

from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pandas as pd

from src.backtest.models import BacktestResult


def render_backtest_markdown(
    result: BacktestResult,
    *,
    is_oos: dict[str, Any] | None = None,
    walk_forward: list[dict[str, Any]] | None = None,
    sensitivity: list[dict[str, Any]] | None = None,
) -> str:
    m = result.metrics
    start_str = datetime.fromtimestamp(result.start_ts, tz=UTC).strftime("%Y-%m-%d %H:%M UTC")
    end_str = datetime.fromtimestamp(result.end_ts, tz=UTC).strftime("%Y-%m-%d %H:%M UTC")
    pf = m["profit_factor"]
    pf_str = "inf" if pf == float("inf") else f"{pf:.3f}"

    lines = [
        f"# Laporan Backtest ({result.mode})",
        "",
        f"- Periode: {start_str} s/d {end_str}",
        f"- Pair ({len(result.symbols)}): {', '.join(result.symbols)}",
        f"- Modal awal: {result.starting_equity:.2f} USDT -> Akhir: {result.final_equity:.2f} USDT",
    ]
    for note in result.notes:
        lines.append(f"- Catatan: {note}")

    all_warnings = list(result.warnings)
    if is_oos and is_oos.get("overfitting_warning"):
        all_warnings.append(
            "Out-of-sample jauh lebih buruk dibanding in-sample (indikasi overfitting)."
        )

    if all_warnings:
        lines.extend(["", "## Peringatan Otomatis", ""])
        lines.extend([f"- **PERINGATAN:** {w}" for w in all_warnings])

    bh = m.get("buy_and_hold_return_pct")
    bh_str = f"{bh:+.2f}%" if bh is not None else "-"
    lines.extend(
        [
            "",
            "## Metrik Utama",
            "",
            f"- Total Return: **{m['total_return_pct']:+.2f}%** (Buy & Hold rata-rata: {bh_str})",
            f"- CAGR: {m['cagr_pct']:+.2f}% | Max Drawdown: {m['max_drawdown_pct']:.2f}% "
            f"({m['max_drawdown_abs']:.2f} USDT)",
            f"- Sharpe: {m['sharpe']:.3f} | Sortino: {m['sortino']:.3f} | Profit Factor: {pf_str}",
            f"- Jumlah Trade: {m['trade_count']} | Win Rate: {m['win_rate_pct']:.2f}%",
            f"- Avg Win: {m['avg_win_pct']:+.2f}% | Avg Loss: {m['avg_loss_pct']:+.2f}% | "
            f"Expectancy: {m['expectancy_r']:+.3f} R ({m['expectancy_pct']:+.2f}%)",
            f"- Exposure Time: {m['exposure_time_pct']:.2f}% | "
            f"Total Fee: {m['total_fees']:.2f} | Estimasi Slippage: {m['total_slippage_cost']:.2f}",
        ]
    )

    if m.get("per_coin"):
        lines.extend(
            [
                "",
                "## Hasil per Koin",
                "",
                "| Pair | Trades | Win Rate | Net PnL (USDT) |",
                "|---|---:|---:|---:|",
            ]
        )
        for row in m["per_coin"]:
            lines.append(
                f"| {row['symbol']} | {row['trades']} | {row['win_rate_pct']:.1f}% | "
                f"{row['pnl_net']:+.2f} |"
            )

    if m.get("per_month"):
        lines.extend(
            [
                "",
                "## Hasil per Bulan",
                "",
                "| Bulan | Trades | Win Rate | Net PnL (USDT) |",
                "|---|---:|---:|---:|",
            ]
        )
        for row in m["per_month"]:
            lines.append(
                f"| {row['month']} | {row['trades']} | {row['win_rate_pct']:.1f}% | "
                f"{row['pnl_net']:+.2f} |"
            )

    if is_oos and is_oos.get("in_sample"):
        is_m = is_oos["in_sample"]
        oos_m = is_oos["out_of_sample"]
        lines.extend(
            [
                "",
                "## Split 70% In-Sample / 30% Out-of-Sample",
                "",
                "| Segmen | Trades | Win Rate | Return | Expectancy (R) | Max DD |",
                "|---|---:|---:|---:|---:|---:|",
                f"| In-Sample (70%) | {is_m['trade_count']} | {is_m['win_rate_pct']:.1f}% | "
                f"{is_m['total_return_pct']:+.2f}% | {is_m['expectancy_r']:+.3f} | "
                f"{is_m['max_drawdown_pct']:.2f}% |",
                f"| Out-of-Sample (30%) | {oos_m['trade_count']} | {oos_m['win_rate_pct']:.1f}% | "
                f"{oos_m['total_return_pct']:+.2f}% | {oos_m['expectancy_r']:+.3f} | "
                f"{oos_m['max_drawdown_pct']:.2f}% |",
            ]
        )

    if walk_forward:
        lines.extend(
            [
                "",
                "## Walk-Forward Validation",
                "",
                "| Fold | Train Trades | Train Ret | Test Trades | Test Ret | Test Exp (R) |",
                "|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for f in walk_forward:
            lines.append(
                f"| {f['fold']} | {f['train_trades']} | {f['train_return_pct']:+.2f}% | "
                f"{f['test_trades']} | {f['test_return_pct']:+.2f}% | "
                f"{f['test_expectancy_r']:+.3f} |"
            )

    if sensitivity:
        lines.extend(
            [
                "",
                "## Uji Sensitivitas (Biaya +50%, Parameter +/-20%)",
                "",
                "| Skenario | Trades | Win Rate | Return | Profit Factor | Exp (R) | Max DD |",
                "|---|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for s in sensitivity:
            s_pf = "inf" if s["profit_factor"] == float("inf") else f"{s['profit_factor']:.2f}"
            lines.append(
                f"| {s['scenario']} | {s['trades']} | {s['win_rate_pct']:.1f}% | "
                f"{s['return_pct']:+.2f}% | {s_pf} | {s['expectancy_r']:+.3f} | "
                f"{s['max_dd_pct']:.2f}% |"
            )

    return "\n".join(lines) + "\n"


def save_backtest_artifacts(
    result: BacktestResult,
    output_dir: str | Path,
    *,
    is_oos: dict[str, Any] | None = None,
    walk_forward: list[dict[str, Any]] | None = None,
    sensitivity: list[dict[str, Any]] | None = None,
    prefix: str = "backtest",
) -> dict[str, Path]:
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    report_path = out_path / f"{prefix}_report.md"
    trades_path = out_path / f"{prefix}_trades.csv"
    equity_path = out_path / f"{prefix}_equity.csv"

    report_path.write_text(
        render_backtest_markdown(
            result, is_oos=is_oos, walk_forward=walk_forward, sensitivity=sensitivity
        ),
        encoding="utf-8",
    )

    trades_df = (
        pd.DataFrame([asdict(t) for t in result.trades])
        if result.trades
        else pd.DataFrame(
            columns=[
                "symbol",
                "entry_ts",
                "exit_ts",
                "entry_price",
                "exit_price",
                "qty",
                "notional_entry",
                "pnl_gross",
                "pnl_net",
                "fee_total",
                "slippage_cost",
                "r_multiple",
                "duration_sec",
                "mfe_pct",
                "mae_pct",
                "exit_reason",
                "tp1_hit",
                "initial_stop",
            ]
        )
    )
    trades_df.to_csv(trades_path, index=False)

    eq_df = (
        result.equity_curve
        if result.equity_curve is not None and len(result.equity_curve) > 0
        else pd.DataFrame(columns=["ts", "equity", "drawdown_pct"])
    )
    eq_df.to_csv(equity_path, index=False)

    return {"report": report_path, "trades": trades_path, "equity": equity_path}
