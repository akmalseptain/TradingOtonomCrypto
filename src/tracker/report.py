"""Automated daily/weekly signal validation report generator (Markdown + metrics)."""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import numpy as np

from src.core.clock import Clock, SystemClock
from src.core.config import BotConfig
from src.storage.database import Database
from src.tracker.outcomes import OUTCOME_HORIZONS
from src.tracker.repository import SignalRepository


class SignalReportGenerator:
    """Computes forward signal performance metrics and renders Markdown reports."""

    def __init__(
        self,
        config: BotConfig,
        db: Database,
        *,
        clock: Clock | None = None,
    ) -> None:
        self.config = config
        self.db = db
        self.clock: Clock = clock if clock is not None else SystemClock()
        self.repo = SignalRepository(db, clock=self.clock)

    def compute_metrics(self, *, strategy_id: str | None = None) -> dict[str, Any]:
        signals = self.repo.list_signals(strategy_id=strategy_id, limit=10_000)
        outcomes = self.repo.list_all_outcomes(strategy_id=strategy_id)
        total_signals = len(signals)
        roundtrip_cost_pct = 2.0 * (self.config.costs.fee_pct + self.config.costs.slippage_pct)

        by_horizon: dict[str, dict[str, Any]] = {}
        for label, _sec in OUTCOME_HORIZONS:
            rows = [o for o in outcomes if o["horizon"] == label and o["return_pct"] is not None]
            if not rows:
                by_horizon[label] = {
                    "count": 0,
                    "win_rate_pct": 0.0,
                    "avg_gross_return_pct": 0.0,
                    "avg_net_return_pct": 0.0,
                }
                continue
            net_rets = [float(r["return_pct"]) - roundtrip_cost_pct for r in rows]
            gross_rets = [float(r["return_pct"]) for r in rows]
            wins = sum(1 for r in net_rets if r > 0)
            by_horizon[label] = {
                "count": len(rows),
                "win_rate_pct": round((wins / len(rows)) * 100.0, 2),
                "avg_gross_return_pct": round(float(np.mean(gross_rets)), 4),
                "avg_net_return_pct": round(float(np.mean(net_rets)), 4),
            }

        # Primary 48h outcome (fallback to longest available horizon per signal).
        horizon_priority = [h for h, _ in reversed(OUTCOME_HORIZONS)]
        outcomes_by_sig: dict[int, dict[str, dict[str, Any]]] = {}
        for o in outcomes:
            outcomes_by_sig.setdefault(int(o["signal_id"]), {})[str(o["horizon"])] = o

        primary_rows: list[dict[str, Any]] = []
        for sig in signals:
            sid = int(sig["id"])
            hmap = outcomes_by_sig.get(sid, {})
            for h in horizon_priority:
                if h in hmap:
                    primary_rows.append(hmap[h])
                    break

        tp_count = sum(1 for r in primary_rows if r["first_touch"] == "tp")
        sl_count = sum(1 for r in primary_rows if r["first_touch"] == "sl")
        resolved_touch_total = tp_count + sl_count

        net_returns: list[float] = []
        r_multiples: list[float] = []
        mfe_list: list[float] = []
        mae_list: list[float] = []
        per_coin: dict[str, dict[str, Any]] = {}
        per_hour: dict[int, list[float]] = {}
        per_weekday: dict[str, list[float]] = {}

        tz = ZoneInfo(self.config.timezone)
        for r in primary_rows:
            if r["return_pct"] is None:
                continue
            entry = float(r["entry"])
            stop = float(r["stop"])
            risk_pct = ((entry - stop) / entry) * 100.0 if entry > 0 and stop < entry else 0.0

            if r["first_touch"] == "tp":
                gross_r = float(r["rr"])
                gross_pct = gross_r * risk_pct
            elif r["first_touch"] == "sl":
                gross_pct = -risk_pct
            else:
                gross_pct = float(r["return_pct"])

            net_pct = gross_pct - roundtrip_cost_pct
            net_r = (net_pct / risk_pct) if risk_pct > 0 else 0.0
            net_returns.append(net_pct)
            r_multiples.append(net_r)

            if r["mfe_pct"] is not None:
                mfe_list.append(float(r["mfe_pct"]))
            if r["mae_pct"] is not None:
                mae_list.append(float(r["mae_pct"]))

            sym = str(r["symbol"])
            coin_bucket = per_coin.setdefault(sym, {"count": 0, "wins": 0, "net_sum": 0.0})
            coin_bucket["count"] += 1
            coin_bucket["wins"] += 1 if net_pct > 0 else 0
            coin_bucket["net_sum"] += net_pct

            dt_local = datetime.fromtimestamp(int(r["signal_ts"]), tz=UTC).astimezone(tz)
            per_hour.setdefault(dt_local.hour, []).append(net_pct)
            per_weekday.setdefault(dt_local.strftime("%A"), []).append(net_pct)

        gross_profit = sum(x for x in net_returns if x > 0)
        gross_loss = abs(sum(x for x in net_returns if x < 0))
        profit_factor = (
            round(gross_profit / gross_loss, 3)
            if gross_loss > 0
            else (float("inf") if gross_profit > 0 else 0.0)
        )
        expectancy_pct = round(float(np.mean(net_returns)), 4) if net_returns else 0.0
        expectancy_r = round(float(np.mean(r_multiples)), 4) if r_multiples else 0.0

        win_rate_pct = (
            round((tp_count / resolved_touch_total) * 100.0, 2)
            if resolved_touch_total > 0
            else (
                round((sum(1 for x in net_returns if x > 0) / len(net_returns)) * 100.0, 2)
                if net_returns
                else 0.0
            )
        )

        def _dist_stats(vals: list[float]) -> dict[str, float]:
            if not vals:
                return {"min": 0.0, "p25": 0.0, "median": 0.0, "mean": 0.0, "p75": 0.0, "max": 0.0}
            arr = np.asarray(vals, dtype=float)
            return {
                "min": round(float(np.min(arr)), 2),
                "p25": round(float(np.percentile(arr, 25)), 2),
                "median": round(float(np.median(arr)), 2),
                "mean": round(float(np.mean(arr)), 2),
                "p75": round(float(np.percentile(arr, 75)), 2),
                "max": round(float(np.max(arr)), 2),
            }

        per_coin_summary = [
            {
                "symbol": sym,
                "count": stats["count"],
                "win_rate_pct": round((stats["wins"] / stats["count"]) * 100.0, 1),
                "avg_net_return_pct": round(stats["net_sum"] / stats["count"], 3),
            }
            for sym, stats in sorted(per_coin.items(), key=lambda kv: (-kv[1]["count"], kv[0]))
        ]
        per_hour_summary = {
            h: round(float(np.mean(vals)), 3) for h, vals in sorted(per_hour.items())
        }
        per_day_summary = {
            d: round(float(np.mean(vals)), 3) for d, vals in sorted(per_weekday.items())
        }

        sample_warning = total_signals < 50
        gate_passed = (total_signals >= 50) and (expectancy_pct > 0.0)

        return {
            "generated_ts": int(self.clock.now_ts()),
            "total_signals": total_signals,
            "resolved_signals": len(primary_rows),
            "tp_first_count": tp_count,
            "sl_first_count": sl_count,
            "win_rate_pct": win_rate_pct,
            "roundtrip_cost_pct": round(roundtrip_cost_pct, 4),
            "expectancy_pct": expectancy_pct,
            "expectancy_r": expectancy_r,
            "profit_factor": profit_factor,
            "by_horizon": by_horizon,
            "per_coin": per_coin_summary,
            "per_hour": per_hour_summary,
            "per_weekday": per_day_summary,
            "mfe_dist": _dist_stats(mfe_list),
            "mae_dist": _dist_stats(mae_list),
            "sample_warning": sample_warning,
            "signal_to_paper_gate_passed": gate_passed,
        }

    def render_markdown(self, metrics: dict[str, Any]) -> str:
        ts_str = (
            datetime.fromtimestamp(int(metrics["generated_ts"]), tz=UTC)
            .astimezone(ZoneInfo(self.config.timezone))
            .strftime("%Y-%m-%d %H:%M %Z")
        )
        lines: list[str] = [
            "# Laporan Performa Sinyal",
            "",
            f"- Waktu laporan: {ts_str}",
            f"- Biaya asumsi PP (2 x (fee + slippage)): {metrics['roundtrip_cost_pct']:.2f}%",
            (
                f"- Total sinyal: {metrics['total_signals']} "
                f"(terselesaikan: {metrics['resolved_signals']})"
            ),
        ]

        if metrics["sample_warning"]:
            lines.extend(
                [
                    "",
                    f"> **PERINGATAN SAMPEL:** Jumlah sinyal saat ini ({metrics['total_signals']}) "
                    "< 50: hasil **belum signifikan** secara statistik.",
                ]
            )

        pf = metrics["profit_factor"]
        pf_str = "inf" if pf == float("inf") else f"{pf:.3f}"
        lines.extend(
            [
                "",
                "## Ringkasan Utama",
                "",
                f"- Win rate (TP1 vs SL): **{metrics['win_rate_pct']:.2f}%** "
                f"(TP dulu: {metrics['tp_first_count']}, SL dulu: {metrics['sl_first_count']})",
                f"- Expectancy bersih setelah fee & slippage: "
                f"**{metrics['expectancy_pct']:+.3f}%** ({metrics['expectancy_r']:+.3f} R)",
                f"- Profit factor: **{pf_str}**",
                f"- Kriteria lolos signal -> paper (>= 50 sinyal & expectancy > 0): "
                f"**{'LOLOS' if metrics['signal_to_paper_gate_passed'] else 'BELUM LOLOS'}**",
                "",
                "## Performa per Horizon",
                "",
                "| Horizon | Sampel | Win Rate | Avg Return Kotor | Avg Return Bersih |",
                "|---|---:|---:|---:|---:|",
            ]
        )

        for label, _ in OUTCOME_HORIZONS:
            row = metrics["by_horizon"][label]
            lines.append(
                f"| +{label} | {row['count']} | {row['win_rate_pct']:.1f}% | "
                f"{row['avg_gross_return_pct']:+.3f}% | {row['avg_net_return_pct']:+.3f}% |"
            )

        mfe = metrics["mfe_dist"]
        mae = metrics["mae_dist"]
        mfe_row = (
            f"| MFE | {mfe['min']:.2f} | {mfe['p25']:.2f} | {mfe['median']:.2f} | "
            f"{mfe['mean']:.2f} | {mfe['p75']:.2f} | {mfe['max']:.2f} |"
        )
        mae_row = (
            f"| MAE | {mae['min']:.2f} | {mae['p25']:.2f} | {mae['median']:.2f} | "
            f"{mae['mean']:.2f} | {mae['p75']:.2f} | {mae['max']:.2f} |"
        )
        lines.extend(
            [
                "",
                "## Distribusi MFE & MAE (%)",
                "",
                "| Metrik | Min | P25 | Median | Mean | P75 | Max |",
                "|---|---:|---:|---:|---:|---:|---:|",
                mfe_row,
                mae_row,
                "",
                "## Hasil per Koin",
                "",
            ]
        )
        if not metrics["per_coin"]:
            lines.append("Belum ada data outcome per koin.")
        else:
            lines.append("| Pair | Jumlah | Win Rate | Avg Return Bersih |")
            lines.append("|---|---:|---:|---:|")
            for c in metrics["per_coin"]:
                lines.append(
                    f"| {c['symbol']} | {c['count']} | {c['win_rate_pct']:.1f}% | "
                    f"{c['avg_net_return_pct']:+.3f}% |"
                )

        lines.extend(["", "## Rata-rata Return Bersih per Jam (Lokal)", ""])
        if not metrics["per_hour"]:
            lines.append("Belum ada data jam.")
        else:
            lines.extend(
                [f"- Jam {h:02d}:00: {val:+.3f}%" for h, val in metrics["per_hour"].items()]
            )

        lines.extend(["", "## Rata-rata Return Bersih per Hari", ""])
        if not metrics["per_weekday"]:
            lines.append("Belum ada data hari.")
        else:
            lines.extend([f"- {day}: {val:+.3f}%" for day, val in metrics["per_weekday"].items()])

        return "\n".join(lines) + "\n"

    def generate(
        self,
        output_path: str | Path | None = None,
    ) -> tuple[Path, dict[str, Any]]:
        metrics = self.compute_metrics()
        markdown = self.render_markdown(metrics)
        if output_path is not None:
            target = Path(output_path)
        else:
            date_key = self.clock.trading_day_key(self.config.timezone)
            target = Path(self.config.paths.reports_dir) / f"signal_report_{date_key}.md"
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(markdown, encoding="utf-8")
        return target, metrics
