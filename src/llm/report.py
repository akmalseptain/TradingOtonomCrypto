"""A/B comparison report generator grouped per LLM provider/model for Advisor and Strategy."""

from __future__ import annotations

from collections import defaultdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from src.core.clock import Clock, SystemClock
from src.core.config import BotConfig
from src.storage.database import Database


def _summarize_group(rows: list[dict[str, Any]]) -> dict[str, Any]:
    total = len(rows)
    if total == 0:
        return {
            "count": 0,
            "win_rate_pct": 0.0,
            "expectancy_pct": 0.0,
            "avg_mfe_pct": 0.0,
            "avg_mae_pct": 0.0,
            "avg_latency_ms": 0.0,
            "avg_cost_usd": 0.0,
        }
    wins = sum(1 for r in rows if r.get("first_touch") == "tp")
    resolved = sum(1 for r in rows if r.get("first_touch") in {"tp", "sl"})
    wr = (wins / resolved) * 100.0 if resolved > 0 else 0.0
    rets = [float(r["return_pct"]) for r in rows if r.get("return_pct") is not None]
    mfes = [float(r["mfe_pct"]) for r in rows if r.get("mfe_pct") is not None]
    maes = [float(r["mae_pct"]) for r in rows if r.get("mae_pct") is not None]
    lats = [float(r["latency_ms"]) for r in rows if r.get("latency_ms") is not None]
    costs = [float(r["cost_usd"]) for r in rows if r.get("cost_usd") is not None]

    return {
        "count": total,
        "resolved": resolved,
        "win_rate_pct": round(wr, 2),
        "expectancy_pct": round(sum(rets) / len(rets), 3) if rets else 0.0,
        "avg_mfe_pct": round(sum(mfes) / len(mfes), 3) if mfes else 0.0,
        "avg_mae_pct": round(sum(maes) / len(maes), 3) if maes else 0.0,
        "avg_latency_ms": round(sum(lats) / len(lats), 1) if lats else 0.0,
        "avg_cost_usd": round(sum(costs) / len(costs), 6) if costs else 0.0,
    }


class LLMABReportGenerator:
    """Computes A/B evaluations grouped per provider/model with < 50 sample warnings."""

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

    def compute_metrics(self) -> dict[str, Any]:
        with self.db.connection() as conn:
            outcome_rows = conn.execute(
                """
                SELECT signal_id, horizon, return_pct, mfe_pct, mae_pct, first_touch
                FROM signal_outcomes
                ORDER BY CASE horizon
                    WHEN '48h' THEN 1 WHEN '24h' THEN 2 WHEN '4h' THEN 3
                    WHEN '1h' THEN 4 ELSE 5 END ASC;
                """
            ).fetchall()
            outcomes_by_sig: dict[int, dict[str, Any]] = {}
            for r in outcome_rows:
                sid = int(r["signal_id"])
                if sid not in outcomes_by_sig:
                    outcomes_by_sig[sid] = dict(r)

            signal_rows = conn.execute("SELECT id, fingerprint FROM signals;").fetchall()
            llm_rows = conn.execute(
                """
                SELECT signal_id, role, provider, model, risk_score, latency_ms, cost_usd, status
                FROM llm_decisions
                WHERE status = 'ok' AND role IN ('advisor', 'strategy');
                """
            ).fetchall()

        advisor_buckets: dict[tuple[str, str], dict[str, list[dict[str, Any]]]] = defaultdict(
            lambda: {"low_risk": [], "high_risk": []}
        )
        strategy_llm_buckets: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)

        for lr in llm_rows:
            sid = int(lr["signal_id"]) if lr["signal_id"] is not None else None
            out = outcomes_by_sig.get(sid, {}) if sid is not None else {}
            item = {
                "first_touch": out.get("first_touch", "none"),
                "return_pct": out.get("return_pct"),
                "mfe_pct": out.get("mfe_pct"),
                "mae_pct": out.get("mae_pct"),
                "latency_ms": lr["latency_ms"],
                "cost_usd": lr["cost_usd"],
            }
            key = (str(lr["provider"]), str(lr["model"]))
            if lr["role"] == "advisor":
                bucket = "low_risk" if float(lr["risk_score"]) < 50.0 else "high_risk"
                advisor_buckets[key][bucket].append(item)
            elif lr["role"] == "strategy" and sid is not None:
                strategy_llm_buckets[key].append(item)

        three_phase_rows = []
        for sr in signal_rows:
            if not str(sr["fingerprint"]).startswith("llm:"):
                out = outcomes_by_sig.get(int(sr["id"]), {})
                three_phase_rows.append(
                    {
                        "first_touch": out.get("first_touch", "none"),
                        "return_pct": out.get("return_pct"),
                        "mfe_pct": out.get("mfe_pct"),
                        "mae_pct": out.get("mae_pct"),
                        "latency_ms": 0.0,
                        "cost_usd": 0.0,
                    }
                )

        advisor_by_model: list[dict[str, Any]] = []
        for (prov, model), groups in sorted(advisor_buckets.items()):
            low_stats = _summarize_group(groups["low_risk"])
            high_stats = _summarize_group(groups["high_risk"])
            total_n = low_stats["count"] + high_stats["count"]
            advisor_by_model.append(
                {
                    "provider": prov,
                    "model": model,
                    "total_signals": total_n,
                    "sample_warning": total_n < 50,
                    "low_risk": low_stats,
                    "high_risk": high_stats,
                }
            )

        strategy_by_model: list[dict[str, Any]] = []
        for (prov, model), items in sorted(strategy_llm_buckets.items()):
            stats = _summarize_group(items)
            strategy_by_model.append(
                {
                    "provider": prov,
                    "model": model,
                    "sample_warning": stats["count"] < 50,
                    "stats": stats,
                }
            )

        baseline_3phase = _summarize_group(three_phase_rows)
        return {
            "generated_ts": int(self.clock.now_ts()),
            "advisor_by_model": advisor_by_model,
            "strategy_by_model": strategy_by_model,
            "baseline_three_phase": baseline_3phase,
            "total_llm_ok_calls": len(llm_rows),
            "sample_warning": len(llm_rows) < 50,
        }

    def render_markdown(self, metrics: dict[str, Any]) -> str:
        ts_str = datetime.fromtimestamp(metrics["generated_ts"], tz=UTC).isoformat()
        lines = [
            "# Laporan Evaluasi A/B Modul LLM",
            "",
            f"- Dihasilkan (UTC): `{ts_str}`",
            f"- Total panggilan LLM sukses (advisor/strategy): **{metrics['total_llm_ok_calls']}**",
            "",
        ]
        if metrics["sample_warning"]:
            lines.append(
                f"> **Peringatan Sampel:** Jumlah evaluasi LLM masih "
                f"{metrics['total_llm_ok_calls']} (< 50), belum signifikan secara statistik.\n"
            )

        lines.extend(["## 1. Peran Advisor (Risiko Rendah < 50 vs Tinggi >= 50 per Model)", ""])
        if not metrics["advisor_by_model"]:
            lines.append("Belum ada data keputusan advisor di `llm_decisions`.\n")
        else:
            lines.append(
                "| Provider | Model | Sampel | WR LowRisk | Exp LowRisk | "
                "WR HighRisk | Exp HighRisk | Latensi (ms) | Biaya Avg (USD) |"
            )
            lines.append("| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
            for item in metrics["advisor_by_model"]:
                lo = item["low_risk"]
                hi = item["high_risk"]
                tot = item["total_signals"]
                avg_lat = (
                    (lo["avg_latency_ms"] * lo["count"] + hi["avg_latency_ms"] * hi["count"]) / tot
                    if tot > 0
                    else 0.0
                )
                avg_cost = (
                    (lo["avg_cost_usd"] * lo["count"] + hi["avg_cost_usd"] * hi["count"]) / tot
                    if tot > 0
                    else 0.0
                )
                warn = " (<50)" if item["sample_warning"] else ""
                lines.append(
                    f"| {item['provider']} | `{item['model']}` | {tot}{warn} | "
                    f"{lo['win_rate_pct']:.2f}% ({lo['count']}) | {lo['expectancy_pct']:+.3f}% | "
                    f"{hi['win_rate_pct']:.2f}% ({hi['count']}) | {hi['expectancy_pct']:+.3f}% | "
                    f"{avg_lat:.1f} | ${avg_cost:.6f} |"
                )
            lines.append("")

        base = metrics["baseline_three_phase"]
        lines.extend(
            [
                "## 2. Peran Strategy vs Baseline 3 Fase",
                "",
                f"- **Baseline 3 Fase:** count={base['count']}, WR={base['win_rate_pct']:.2f}%, "
                f"Exp={base['expectancy_pct']:+.3f}%, MFE={base['avg_mfe_pct']:+.2f}%, "
                f"MAE={base['avg_mae_pct']:+.2f}%",
                "",
            ]
        )
        if not metrics["strategy_by_model"]:
            lines.append("Belum ada data sinyal dari `LLMStrategy`.\n")
        else:
            lines.append(
                "| Provider | Model | Sampel | Win Rate | Expectancy | "
                "MFE | MAE | Latensi (ms) | Biaya Avg (USD) |"
            )
            lines.append("| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
            for item in metrics["strategy_by_model"]:
                st = item["stats"]
                warn = " (<50)" if item["sample_warning"] else ""
                lines.append(
                    f"| {item['provider']} | `{item['model']}` | {st['count']}{warn} | "
                    f"{st['win_rate_pct']:.2f}% | {st['expectancy_pct']:+.3f}% | "
                    f"{st['avg_mfe_pct']:+.2f}% | {st['avg_mae_pct']:+.2f}% | "
                    f"{st['avg_latency_ms']:.1f} | ${st['avg_cost_usd']:.6f} |"
                )
            lines.append("")

        return "\n".join(lines)

    def generate(self, output_path: str | Path | None = None) -> tuple[Path, dict[str, Any]]:
        metrics = self.compute_metrics()
        md = self.render_markdown(metrics)
        out = (
            Path(output_path)
            if output_path is not None
            else Path(self.config.paths.reports_dir) / "llm_ab_report.md"
        )
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(md, encoding="utf-8")
        return out, metrics
