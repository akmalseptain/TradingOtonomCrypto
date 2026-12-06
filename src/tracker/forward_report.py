"""Evidence-first forward test statistical report generator with 10,000+ bootstrap resamples."""

from __future__ import annotations

import json
import math
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from statistics import NormalDist
from typing import Any
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import yaml

from src.core.clock import Clock, SystemClock
from src.core.config import BotConfig
from src.storage.database import Database
from src.tracker.repository import SignalRepository

DEFAULT_FROZEN_PARAMS_PATH = Path(__file__).resolve().parents[2] / "docs" / "frozen_params.yaml"
_EULER_MASCHERONI = 0.5772156649015329
_STD_NORMAL = NormalDist(mu=0.0, sigma=1.0)
_HORIZON_ORDER = ("15m", "1h", "4h", "24h", "48h")


def parse_frozen_after_ts(value: str | int | float | None) -> int:
    """Parse an ISO-8601 UTC timestamp string or epoch seconds into Unix seconds."""
    if value is None:
        return 0
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        if not math.isfinite(float(value)):
            raise ValueError(f"Timestamp tidak finite: {value}")
        return max(0, int(value))
    text = str(value).strip()
    if not text:
        return 0
    if text.isdigit():
        return max(0, int(text))
    iso = text[:-1] + "+00:00" if text.endswith("Z") else text
    dt = datetime.fromisoformat(iso)
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=UTC)
    return max(0, int(dt.astimezone(UTC).timestamp()))


def load_frozen_governance_metadata(
    frozen_params_path: str | Path | None = None,
) -> dict[str, Any]:
    """Load frozen_at_utc, historical variant count, and Section 1 thresholds from YAML."""
    defaults: dict[str, Any] = {
        "frozen_at_utc": "",
        "frozen_after_ts": 0,
        "minimum_forward_signals_per_strategy": 100,
        "total_historical_variants_tested": 43,
        "acceptance_criteria": {
            "expectancy_net_gt": 0.0,
            "profit_factor_gte": 1.3,
            "max_drawdown_pct_lte": 10.0,
            "bootstrap_resamples_min": 10_000,
            "bootstrap_prob_positive_gte": 0.80,
            "bootstrap_ci80_lower_gte": 0.0,
            "profit_without_top3_gt": 0.0,
            "positive_time_windows_min": 3,
            "time_windows_total": 4,
        },
    }
    path = (
        Path(frozen_params_path) if frozen_params_path is not None else DEFAULT_FROZEN_PARAMS_PATH
    )
    if not path.is_file():
        return defaults
    try:
        raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    except Exception:
        return defaults
    if not isinstance(raw, dict):
        return defaults

    frozen_utc = str(raw.get("frozen_at_utc") or "").strip()
    defaults["frozen_at_utc"] = frozen_utc
    defaults["frozen_after_ts"] = parse_frozen_after_ts(frozen_utc)
    if isinstance(raw.get("minimum_forward_signals_per_strategy"), int):
        defaults["minimum_forward_signals_per_strategy"] = max(
            1, int(raw["minimum_forward_signals_per_strategy"])
        )
    if isinstance(raw.get("total_historical_variants_tested"), int):
        defaults["total_historical_variants_tested"] = max(
            1, int(raw["total_historical_variants_tested"])
        )
    acc = raw.get("acceptance_criteria")
    if isinstance(acc, dict):
        defaults["acceptance_criteria"].update(acc)
    return defaults


def bootstrap_expectancy(
    values: Sequence[float],
    *,
    resamples: int = 10_000,
    seed: int = 42,
) -> dict[str, float]:
    """Run deterministic nonparametric bootstrap (>= 10,000 resamples) for mean expectancy."""
    eff_resamples = max(10_000, int(resamples))
    arr = np.asarray(list(values), dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    n = len(arr)
    if n == 0:
        return {
            "resamples": float(eff_resamples),
            "mean": 0.0,
            "prob_positive": 0.0,
            "ci80_low": 0.0,
            "ci80_high": 0.0,
            "ci95_low": 0.0,
            "ci95_high": 0.0,
        }

    rng = np.random.default_rng(seed)
    boot_means = np.empty(eff_resamples, dtype=np.float64)
    chunk = 2000
    pos = 0
    while pos < eff_resamples:
        take = min(chunk, eff_resamples - pos)
        idx = rng.integers(0, n, size=(take, n))
        boot_means[pos : pos + take] = arr[idx].mean(axis=1)
        pos += take

    # Keep full float64 precision so tiny negative bounds never round up to 0.0 at gate checks.
    return {
        "resamples": float(eff_resamples),
        "mean": float(np.mean(boot_means)),
        "prob_positive": float(np.mean(boot_means > 0.0)),
        "ci80_low": float(np.percentile(boot_means, 10.0)),
        "ci80_high": float(np.percentile(boot_means, 90.0)),
        "ci95_low": float(np.percentile(boot_means, 2.5)),
        "ci95_high": float(np.percentile(boot_means, 97.5)),
    }


def compute_deflated_sharpe(
    values: Sequence[float],
    *,
    num_trials: int = 43,
) -> dict[str, float]:
    """Compute per-trade Sharpe, expected max null Sharpe across N trials, and DSR probability.

    Uses Bailey & Lopez de Prado (2014) Eq. 2 with population-standardized Pearson kurtosis
    gamma_4 (guaranteeing gamma_4 >= gamma_3^2 + 1) and stdlib NormalDist.
    """
    arr = np.asarray(list(values), dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    n = len(arr)
    trials = max(1, int(num_trials))
    bonf_alpha = round(0.05 / trials, 6)

    if n < 3:
        return {
            "variants_tested": float(trials),
            "bonferroni_alpha": bonf_alpha,
            "trade_sharpe": 0.0,
            "null_max_sharpe": 0.0,
            "dsr_prob": 0.0,
        }

    mean_v = float(np.mean(arr))
    std_v = float(np.std(arr, ddof=1))
    std_pop = float(np.std(arr, ddof=0))
    if not math.isfinite(std_v) or std_v <= 1e-12 or std_pop <= 1e-12:
        return {
            "variants_tested": float(trials),
            "bonferroni_alpha": bonf_alpha,
            "trade_sharpe": 0.0,
            "null_max_sharpe": 0.0,
            "dsr_prob": 0.0,
        }

    sr_hat = mean_v / std_v
    z_pop = (arr - mean_v) / std_pop
    skew = float(np.mean(z_pop**3))
    pearson_kurt = float(np.mean(z_pop**4))

    if trials > 1:
        p1 = min(1.0 - 1e-12, max(1e-12, 1.0 - (1.0 / trials)))
        p2 = min(1.0 - 1e-12, max(1e-12, 1.0 - (1.0 / (trials * math.e))))
        z_max = (1.0 - _EULER_MASCHERONI) * _STD_NORMAL.inv_cdf(
            p1
        ) + _EULER_MASCHERONI * _STD_NORMAL.inv_cdf(p2)
        sr_null_max = z_max / math.sqrt(float(n - 1))
    else:
        sr_null_max = 0.0

    # Mertens (2002) / Bailey & Lopez de Prado (2014) variance of sample Sharpe ratio.
    var_num = 1.0 - skew * sr_hat + ((pearson_kurt - 1.0) / 4.0) * (sr_hat**2)
    se_sr = math.sqrt(max(1e-12, var_num) / float(n - 1))
    z_score = (sr_hat - sr_null_max) / se_sr
    dsr_prob = _STD_NORMAL.cdf(z_score)

    return {
        "variants_tested": float(trials),
        "bonferroni_alpha": bonf_alpha,
        "trade_sharpe": round(sr_hat, 4),
        "null_max_sharpe": round(sr_null_max, 4),
        "dsr_prob": round(float(dsr_prob), 4),
    }


def _select_resolved_outcome(hmap: dict[str, dict[str, Any]]) -> dict[str, Any] | None:
    """Return resolved outcome: 48h horizon, or earlier horizon if TP/SL already hit."""
    if not hmap:
        return None
    if "48h" in hmap:
        return hmap["48h"]
    for h in reversed(_HORIZON_ORDER):
        row = hmap.get(h)
        if row is not None and row.get("first_touch") in {"tp", "sl"}:
            return row
    return None


def _compute_annualized_sharpe(
    raw_equity_points: list[tuple[int, float]],
    *,
    starting_equity: float,
) -> float:
    """Compute calendar-day annualized Sharpe (365d) on unrounded forward-filled daily equity.

    Anchors starting_equity one UTC day prior to the first resolved trade so Day 1's return
    is preserved, and forward-fills flat non-trading calendar days to prevent sparse-trade
    Sharpe inflation.
    """
    if len(raw_equity_points) < 2 or not math.isfinite(starting_equity) or starting_equity <= 0.0:
        return 0.0

    first_ts = min(ts for ts, _ in raw_equity_points)
    last_ts = max(ts for ts, _ in raw_equity_points)
    if (last_ts // 86_400) == (first_ts // 86_400):
        # All resolved trades occurred on a single UTC calendar day -> < 2 daily return points.
        return 0.0

    anchor_ts = ((first_ts // 86_400) - 1) * 86_400
    pts = [(anchor_ts, float(starting_equity)), *raw_equity_points]
    df = pd.DataFrame(pts, columns=["ts", "equity"])
    df["dt"] = pd.to_datetime(df["ts"], unit="s", utc=True)
    daily_eq = df.set_index("dt")["equity"].resample("1D").last().ffill()
    daily_rets = daily_eq.pct_change().dropna()
    if len(daily_rets) < 2:
        return 0.0

    mean_r = float(daily_rets.mean())
    std_r = float(daily_rets.std(ddof=1))
    if (
        not math.isfinite(mean_r)
        or not math.isfinite(std_r)
        or std_r <= 1e-9
        or (abs(mean_r) > 0.0 and std_r <= 1e-9 * abs(mean_r))
    ):
        return 0.0
    return round((mean_r / std_r) * math.sqrt(365.0), 3)


class ForwardReportGenerator:
    """Generates evidence-first forward validation metrics and Markdown reports per strategy."""

    def __init__(
        self,
        config: BotConfig,
        db: Database,
        *,
        clock: Clock | None = None,
        frozen_params_path: str | Path | None = None,
    ) -> None:
        self.config = config
        self.db = db
        self.clock: Clock = clock if clock is not None else SystemClock()
        self.repo = SignalRepository(db, clock=self.clock)
        self.frozen_params_path = frozen_params_path

    def _risk_for_strategy(self, strategy_id: str) -> tuple[float, float]:
        for slot in self.config.portfolio:
            if slot.strategy_id == strategy_id:
                return slot.risk.risk_per_trade_pct, slot.risk.max_exposure_per_coin_pct
        return self.config.risk.risk_per_trade_pct, self.config.risk.max_exposure_per_coin_pct

    def _query_llm_cost(self, strategy_id: str, frozen_after_ts: int) -> dict[str, Any]:
        """Read-only SQLite query for actual LLM API cost tied to a strategy (no src.llm import)."""
        with self.db.connection() as conn:
            row = conn.execute(
                """
                SELECT COUNT(*) AS calls, COALESCE(SUM(d.cost_usd), 0.0) AS total_cost_usd
                FROM llm_decisions d
                JOIN signals s ON s.id = d.signal_id
                WHERE s.strategy_id = ? AND s.ts > ?;
                """,
                (strategy_id, int(frozen_after_ts)),
            ).fetchone()
        return {
            "calls": int(row["calls"]) if row is not None else 0,
            "total_cost_usd": round(float(row["total_cost_usd"]) if row is not None else 0.0, 6),
        }

    def _discover_strategy_ids(self) -> list[str]:
        ids = set(self.repo.list_strategy_ids())
        for slot in self.config.portfolio:
            if slot.enabled:
                ids.add(slot.strategy_id)
        if not ids:
            ids.add(self.config.strategy.name)
        return sorted(ids)

    def _evaluate_strategy(
        self,
        strategy_id: str,
        *,
        frozen_after_ts: int,
        resamples: int,
        seed: int,
        meta: dict[str, Any],
    ) -> dict[str, Any]:
        all_signals = self.repo.list_signals(strategy_id=strategy_id, limit=50_000)
        forward_signals = [s for s in all_signals if int(s["ts"]) > frozen_after_ts]
        pre_freeze_excluded = len(all_signals) - len(forward_signals)

        # Sort chronologically ascending for equity curve, drawdown, and 4 time windows.
        forward_signals.sort(key=lambda s: (int(s["ts"]), int(s["id"])))

        outcomes = self.repo.list_all_outcomes(strategy_id=strategy_id, since_ts=frozen_after_ts)
        outcomes_by_sig: dict[int, dict[str, dict[str, Any]]] = {}
        for o in outcomes:
            outcomes_by_sig.setdefault(int(o["signal_id"]), {})[str(o["horizon"])] = o

        fee_rt_pct = 2.0 * self.config.costs.fee_pct
        slip_rt_pct = 2.0 * self.config.costs.slippage_pct
        roundtrip_cost_pct = fee_rt_pct + slip_rt_pct
        risk_pct_cfg, max_exp_pct_cfg = self._risk_for_strategy(strategy_id)

        parsed_trades: list[dict[str, Any]] = []
        tp_first = 0
        sl_first = 0
        none_touch = 0

        for sig in forward_signals:
            sig_id = int(sig["id"])
            resolved = _select_resolved_outcome(outcomes_by_sig.get(sig_id, {}))
            if resolved is None or resolved.get("return_pct") is None:
                continue

            entry = float(sig["entry"])
            stop = float(sig["stop"])
            tp1 = float(sig["tp1"])
            rr = float(sig["rr"])
            raw_ret_pct = float(resolved["return_pct"])
            if not (
                math.isfinite(entry)
                and math.isfinite(stop)
                and math.isfinite(tp1)
                and math.isfinite(rr)
                and math.isfinite(raw_ret_pct)
            ):
                continue

            risk_pct = ((entry - stop) / entry) * 100.0 if entry > 0 and stop < entry else 0.0
            touch = str(resolved.get("first_touch") or "none")

            if touch == "tp":
                gross_pct = ((tp1 - entry) / entry) * 100.0 if entry > 0 and tp1 > entry else 0.0
                if gross_pct <= 0 and risk_pct > 0 and rr > 0:
                    gross_pct = rr * risk_pct
            elif touch == "sl":
                gross_pct = -risk_pct
            else:
                gross_pct = raw_ret_pct

            net_pct = gross_pct - roundtrip_cost_pct
            net_r = (net_pct / risk_pct) if risk_pct > 0 else 0.0
            if not (math.isfinite(gross_pct) and math.isfinite(net_pct) and math.isfinite(net_r)):
                continue

            if touch == "tp":
                tp_first += 1
            elif touch == "sl":
                sl_first += 1
            else:
                none_touch += 1

            reason = sig.get("reason")
            if not isinstance(reason, dict):
                try:
                    parsed_reason = json.loads(str(sig.get("reason_json") or "{}"))
                except (TypeError, json.JSONDecodeError):
                    parsed_reason = {}
                reason = parsed_reason if isinstance(parsed_reason, dict) else {}
            btc_regime = str(reason.get("btc_regime") or "unknown").lower()
            if btc_regime not in {"bullish", "bearish", "unknown"}:
                btc_regime = "unknown"

            sig_ts = int(sig["ts"])
            raw_res_ts = int(resolved.get("resolved_ts") or sig_ts)
            res_ts = max(sig_ts, raw_res_ts)
            parsed_trades.append(
                {
                    "signal_id": sig_id,
                    "signal_ts": sig_ts,
                    "resolved_ts": res_ts,
                    "symbol": str(sig["symbol"]),
                    "first_touch": touch,
                    "risk_pct": risk_pct,
                    "gross_pct": gross_pct,
                    "net_pct": net_pct,
                    "net_r": net_r,
                    "pnl_net_usdt": 0.0,
                    "fee_usdt": 0.0,
                    "slip_usdt": 0.0,
                    "btc_regime": btc_regime,
                    "frozen_config_hash": str(sig.get("frozen_config_hash") or ""),
                }
            )

        # Causal event simulation: EXIT (0) settles before ENTRY (1) at equal timestamps,
        # so every trade is sized strictly off equity realized at resolved_ts <= signal_ts,
        # and equity_curve / drawdown strictly follow monotonic resolved_ts order.
        equity = float(self.config.starting_equity)
        peak_equity = equity
        equity_curve: list[dict[str, Any]] = []
        raw_equity_points: list[tuple[int, float]] = []
        total_fee_usdt = 0.0
        total_slip_usdt = 0.0

        if parsed_trades:
            first_entry_ts = min(int(t["signal_ts"]) for t in parsed_trades)
            equity_curve.append(
                {
                    "ts": first_entry_ts,
                    "equity": round(equity, 4),
                    "drawdown_pct": 0.0,
                }
            )

        events: list[tuple[int, int, int, int]] = []
        for idx, tr in enumerate(parsed_trades):
            events.append((int(tr["signal_ts"]), 1, int(tr["signal_id"]), idx))
            events.append((int(tr["resolved_ts"]), 0, int(tr["signal_id"]), idx))
        events.sort(key=lambda ev: (ev[0], ev[1], ev[2]))

        def _size_trade(tr: dict[str, Any]) -> None:
            if tr.get("_sized"):
                return
            risk_pct = float(tr["risk_pct"])
            if risk_pct > 0 and equity > 0:
                risk_budget = equity * (risk_pct_cfg / 100.0)
                notional_risk = risk_budget / (risk_pct / 100.0)
                notional_cap = equity * (max_exp_pct_cfg / 100.0)
                notional = min(notional_risk, notional_cap)
            else:
                notional = 0.0
            tr["pnl_net_usdt"] = notional * (float(tr["net_pct"]) / 100.0)
            tr["fee_usdt"] = notional * (fee_rt_pct / 100.0)
            tr["slip_usdt"] = notional * (slip_rt_pct / 100.0)
            tr["_sized"] = True

        trades: list[dict[str, Any]] = []
        for _ev_ts, ev_kind, _sig_id, idx in events:
            tr = parsed_trades[idx]
            if ev_kind == 1:
                # ENTRY: compute notional strictly from already-realized equity.
                _size_trade(tr)
            else:
                # EXIT: ensure sized if signal_ts == resolved_ts, then realize PnL monotonically.
                _size_trade(tr)
                total_fee_usdt += float(tr["fee_usdt"])
                total_slip_usdt += float(tr["slip_usdt"])
                equity = max(0.0, equity + float(tr["pnl_net_usdt"]))
                peak_equity = max(peak_equity, equity)
                dd_pct = ((peak_equity - equity) / peak_equity) * 100.0 if peak_equity > 0 else 0.0
                res_ts = int(tr["resolved_ts"])
                raw_equity_points.append((res_ts, equity))
                equity_curve.append(
                    {
                        "ts": res_ts,
                        "equity": round(equity, 4),
                        "drawdown_pct": round(dd_pct, 4),
                    }
                )
                trades.append(tr)

        resolved_count = len(trades)
        touch_total = tp_first + sl_first
        hit_rate_pct = round((tp_first / touch_total) * 100.0, 2) if touch_total > 0 else 0.0

        net_r_list = [float(t["net_r"]) for t in trades]
        net_pct_list = [float(t["net_pct"]) for t in trades]
        pnl_list = [float(t["pnl_net_usdt"]) for t in trades]

        expectancy_r = round(float(np.mean(net_r_list)), 4) if net_r_list else 0.0
        expectancy_pct = round(float(np.mean(net_pct_list)), 4) if net_pct_list else 0.0

        gross_profit = sum(p for p in pnl_list if p > 0.0)
        gross_loss = abs(sum(p for p in pnl_list if p < 0.0))
        if gross_loss > 0.0:
            profit_factor = round(gross_profit / gross_loss, 3)
        elif gross_profit > 0.0:
            profit_factor = float("inf")
        else:
            profit_factor = 0.0

        max_drawdown_pct = (
            round(max(float(pt["drawdown_pct"]) for pt in equity_curve), 2) if equity_curve else 0.0
        )
        total_return_pct = (
            round(((equity - self.config.starting_equity) / self.config.starting_equity) * 100.0, 2)
            if self.config.starting_equity > 0
            else 0.0
        )
        sharpe_annualized = _compute_annualized_sharpe(
            raw_equity_points, starting_equity=float(self.config.starting_equity)
        )

        boot_r = bootstrap_expectancy(net_r_list, resamples=resamples, seed=seed)
        boot_pct = bootstrap_expectancy(net_pct_list, resamples=resamples, seed=seed)

        # Ex-top-3 trades robustness check.
        if resolved_count > 3:
            sorted_desc = sorted(trades, key=lambda t: float(t["pnl_net_usdt"]), reverse=True)
            top3 = sorted_desc[:3]
            rem = sorted_desc[3:]
            top3_pnl_usdt = round(sum(float(t["pnl_net_usdt"]) for t in top3), 4)
            profit_ex_top3_usdt = round(sum(float(t["pnl_net_usdt"]) for t in rem), 4)
            total_r_ex_top3 = round(sum(float(t["net_r"]) for t in rem), 4)
            exp_r_ex_top3 = round(float(np.mean([float(t["net_r"]) for t in rem])), 4)
            exp_pct_ex_top3 = round(float(np.mean([float(t["net_pct"]) for t in rem])), 4)
        else:
            top3_pnl_usdt = round(sum(pnl_list), 4)
            profit_ex_top3_usdt = 0.0
            total_r_ex_top3 = 0.0
            exp_r_ex_top3 = 0.0
            exp_pct_ex_top3 = 0.0

        # 4 chronological time windows.
        acc = meta["acceptance_criteria"]
        n_windows = int(acc.get("time_windows_total", 4))
        time_windows: list[dict[str, Any]] = []
        if resolved_count >= n_windows:
            chunks = np.array_split(np.arange(resolved_count), n_windows)
            for idx_w, idxs in enumerate(chunks, start=1):
                sub = [trades[int(i)] for i in idxs]
                w_pnl = round(sum(float(t["pnl_net_usdt"]) for t in sub), 4)
                w_r = round(sum(float(t["net_r"]) for t in sub), 4)
                w_exp_r = round(float(np.mean([float(t["net_r"]) for t in sub])), 4)
                w_exp_pct = round(float(np.mean([float(t["net_pct"]) for t in sub])), 4)
                time_windows.append(
                    {
                        "window": idx_w,
                        "count": len(sub),
                        "start_ts": int(sub[0]["signal_ts"]),
                        "end_ts": int(sub[-1]["signal_ts"]),
                        "total_pnl_usdt": w_pnl,
                        "total_r": w_r,
                        "expectancy_r": w_exp_r,
                        "expectancy_pct": w_exp_pct,
                        "positive": (w_pnl > 0.0 and w_exp_r > 0.0),
                    }
                )
        positive_windows = sum(1 for w in time_windows if w["positive"])

        # Per-coin and per-BTC-regime breakdowns.
        per_coin_map: dict[str, list[dict[str, Any]]] = {}
        per_regime_map: dict[str, list[dict[str, Any]]] = {}
        for tr in trades:
            per_coin_map.setdefault(tr["symbol"], []).append(tr)
            per_regime_map.setdefault(tr["btc_regime"], []).append(tr)

        def _summarize_group(rows: list[dict[str, Any]]) -> dict[str, Any]:
            t_tp = sum(1 for x in rows if x["first_touch"] == "tp")
            t_sl = sum(1 for x in rows if x["first_touch"] == "sl")
            hr = round((t_tp / (t_tp + t_sl)) * 100.0, 2) if (t_tp + t_sl) > 0 else 0.0
            return {
                "count": len(rows),
                "hit_rate_pct": hr,
                "expectancy_r": round(float(np.mean([float(x["net_r"]) for x in rows])), 4),
                "expectancy_pct": round(float(np.mean([float(x["net_pct"]) for x in rows])), 4),
                "total_pnl_usdt": round(sum(float(x["pnl_net_usdt"]) for x in rows), 4),
            }

        per_coin = [
            {"symbol": sym, **_summarize_group(rows)}
            for sym, rows in sorted(per_coin_map.items(), key=lambda kv: (-len(kv[1]), kv[0]))
        ]
        per_btc_regime = [
            {"regime": reg, **_summarize_group(rows)}
            for reg, rows in sorted(per_regime_map.items(), key=lambda kv: kv[0])
        ]

        variants_tested = int(meta["total_historical_variants_tested"])
        multiple_testing = compute_deflated_sharpe(net_r_list, num_trials=variants_tested)
        llm_cost = self._query_llm_cost(strategy_id, frozen_after_ts)

        # Section 2 suspicious-result detector (bug / look-ahead / leakage guard).
        suspicious_reasons: list[str] = []
        if resolved_count >= 20:
            if touch_total >= 20 and hit_rate_pct > 70.0:
                suspicious_reasons.append(f"hit_rate ({hit_rate_pct:.1f}%) > 70%")
            if profit_factor > 3.0:
                pf_lbl = "inf" if math.isinf(profit_factor) else f"{profit_factor:.2f}"
                suspicious_reasons.append(f"profit_factor ({pf_lbl}) > 3.0")
            if sharpe_annualized > 3.0:
                suspicious_reasons.append(f"sharpe ({sharpe_annualized:.2f}) > 3.0")
        suspicious_flag = len(suspicious_reasons) > 0

        # Strict 3-tier Section 1 & Section 7 verdict.
        min_signals = int(meta["minimum_forward_signals_per_strategy"])
        exp_gt = float(acc.get("expectancy_net_gt", 0.0))
        pf_gte = float(acc.get("profit_factor_gte", 1.3))
        dd_lte = float(acc.get("max_drawdown_pct_lte", 10.0))
        prob_gte = float(acc.get("bootstrap_prob_positive_gte", 0.80))
        ci80_gte = float(acc.get("bootstrap_ci80_lower_gte", 0.0))
        ex3_gt = float(acc.get("profit_without_top3_gt", 0.0))
        win_min = int(acc.get("positive_time_windows_min", 3))

        failed_criteria: list[str] = []
        if resolved_count < min_signals:
            verdict = "BELUM SIGNIFIKAN"
            recommendation = (
                f"Sampel forward baru {resolved_count}/{min_signals} trade terselesaikan. "
                "Lanjutkan pengumpulan data tanpa mengubah parameter beku."
            )
        else:
            if not (expectancy_r > exp_gt and expectancy_pct > exp_gt):
                failed_criteria.append(
                    f"expectancy bersih <= {exp_gt} ({expectancy_r:+.4f} R, {expectancy_pct:+.3f}%)"
                )
            if not (profit_factor >= pf_gte):
                failed_criteria.append(f"profit_factor ({profit_factor:.3f}) < {pf_gte}")
            if not (max_drawdown_pct <= dd_lte):
                failed_criteria.append(f"max_drawdown ({max_drawdown_pct:.2f}%) > {dd_lte}%")
            if not (boot_r["prob_positive"] >= prob_gte):
                failed_criteria.append(
                    f"bootstrap P(exp > 0) = {boot_r['prob_positive'] * 100:.1f}% "
                    f"< {prob_gte * 100:.0f}%"
                )
            if not (boot_r["ci80_low"] >= ci80_gte):
                failed_criteria.append(
                    f"batas bawah CI 80% ({boot_r['ci80_low']:+.4f} R) < {ci80_gte}"
                )
            if not (profit_ex_top3_usdt > ex3_gt and total_r_ex_top3 > ex3_gt):
                failed_criteria.append(
                    f"profit tanpa 3 trade terbaik <= {ex3_gt} "
                    f"({profit_ex_top3_usdt:+.2f} USDT, {total_r_ex_top3:+.2f} R)"
                )
            if positive_windows < win_min:
                failed_criteria.append(
                    f"konsistensi jendela waktu ({positive_windows}/{n_windows}) "
                    f"< {win_min}/{n_windows}"
                )
            if suspicious_flag:
                failed_criteria.append(
                    "hasil terlalu bagus / mencurigakan ("
                    + ", ".join(suspicious_reasons)
                    + "): wajib audit look-ahead, recursive, & data leakage"
                )

            if not failed_criteria:
                verdict = "LOLOS KE PAPER"
                recommendation = (
                    "Seluruh kriteria statistik Bagian 1 terpenuhi. "
                    "Strategi layak dilanjutkan ke mode paper minimal 4 minggu."
                )
            else:
                verdict = "TIDAK LOLOS"
                recommendation = (
                    "Kriteria Bagian 1 tidak terpenuhi setelah >= 100 trade forward. "
                    "Rekomendasi: HENTIKAN strategi ini, jangan menyetel ulang parameter "
                    "pada data yang sama."
                )

        hashes = sorted({t["frozen_config_hash"] for t in trades if t["frozen_config_hash"]})

        return {
            "strategy_id": strategy_id,
            "frozen_config_hashes": hashes,
            "total_forward_signals": len(forward_signals),
            "pre_freeze_excluded_signals": pre_freeze_excluded,
            "resolved_trades": resolved_count,
            "pending_signals": len(forward_signals) - resolved_count,
            "minimum_required": min_signals,
            "tp_first_count": tp_first,
            "sl_first_count": sl_first,
            "none_touch_count": none_touch,
            "hit_rate_pct": hit_rate_pct,
            "expectancy_r": expectancy_r,
            "expectancy_pct": expectancy_pct,
            "profit_factor": profit_factor,
            "total_return_pct": total_return_pct,
            "final_equity_usdt": round(equity, 2),
            "max_drawdown_pct": max_drawdown_pct,
            "sharpe_annualized": sharpe_annualized,
            "equity_curve": equity_curve,
            "bootstrap_r": boot_r,
            "bootstrap_pct": boot_pct,
            "ex_top3": {
                "top3_pnl_usdt": top3_pnl_usdt,
                "profit_ex_top3_usdt": profit_ex_top3_usdt,
                "total_r_ex_top3": total_r_ex_top3,
                "expectancy_r_ex_top3": exp_r_ex_top3,
                "expectancy_pct_ex_top3": exp_pct_ex_top3,
            },
            "time_windows": time_windows,
            "positive_windows": positive_windows,
            "total_windows": n_windows,
            "per_coin": per_coin,
            "per_btc_regime": per_btc_regime,
            "multiple_testing": multiple_testing,
            "costs": {
                "fee_pct_per_side": self.config.costs.fee_pct,
                "slippage_pct_per_side": self.config.costs.slippage_pct,
                "roundtrip_cost_pct": round(roundtrip_cost_pct, 4),
                "total_fee_usdt": round(total_fee_usdt, 4),
                "total_slippage_usdt": round(total_slip_usdt, 4),
                "llm_calls": llm_cost["calls"],
                "llm_api_cost_usd": llm_cost["total_cost_usd"],
            },
            "suspicious_flag": suspicious_flag,
            "suspicious_reasons": suspicious_reasons,
            "failed_criteria": failed_criteria,
            "verdict": verdict,
            "recommendation": recommendation,
        }

    def compute_report(
        self,
        *,
        frozen_after_ts: int | None = None,
        resamples: int = 10_000,
        seed: int = 42,
        variants_tested: int | None = None,
    ) -> dict[str, Any]:
        """Compute full forward test evidence report across all strategies."""
        meta = load_frozen_governance_metadata(self.frozen_params_path)
        if variants_tested is not None:
            meta["total_historical_variants_tested"] = max(1, int(variants_tested))
        eff_frozen_after = (
            max(0, int(frozen_after_ts))
            if frozen_after_ts is not None
            else int(meta["frozen_after_ts"])
        )
        eff_resamples = max(
            int(meta["acceptance_criteria"].get("bootstrap_resamples_min", 10_000)),
            int(resamples),
        )

        strategies: dict[str, dict[str, Any]] = {}
        for sid in self._discover_strategy_ids():
            strategies[sid] = self._evaluate_strategy(
                sid,
                frozen_after_ts=eff_frozen_after,
                resamples=eff_resamples,
                seed=seed,
                meta=meta,
            )

        return {
            "generated_ts": int(self.clock.now_ts()),
            "timezone": self.config.timezone,
            "frozen_at_utc": meta["frozen_at_utc"] or None,
            "frozen_after_ts": eff_frozen_after,
            "bootstrap_resamples": eff_resamples,
            "total_historical_variants_tested": int(meta["total_historical_variants_tested"]),
            "minimum_forward_signals_per_strategy": int(
                meta["minimum_forward_signals_per_strategy"]
            ),
            "strategies": strategies,
        }

    def render_markdown(self, report: dict[str, Any]) -> str:
        """Render Master Prompt v3 Section 7 Markdown report honestly without hype."""
        tz = ZoneInfo(self.config.timezone)
        gen_str = (
            datetime.fromtimestamp(int(report["generated_ts"]), tz=UTC)
            .astimezone(tz)
            .strftime("%Y-%m-%d %H:%M %Z")
        )
        frozen_ts = int(report["frozen_after_ts"])
        frozen_str = (
            datetime.fromtimestamp(frozen_ts, tz=UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
            if frozen_ts > 0
            else "tidak difilter (semua sinyal)"
        )
        n_variants = int(report["total_historical_variants_tested"])
        bonf_alpha = 0.05 / max(1, n_variants)

        lines: list[str] = [
            "# Laporan Forward Test Evidence-First (Master Prompt v3)",
            "",
            f"- Waktu laporan: {gen_str}",
            f"- Batas mulai forward (`ts > frozen_at_utc`): `{frozen_str}`",
            f"- Bootstrap resampel: `{report['bootstrap_resamples']:,}` (seed deterministik)",
            f"- Minimum bukti per strategi: `{report['minimum_forward_signals_per_strategy']}` "
            "trade forward terselesaikan",
            f"- Total varian historis yang pernah diuji (lihat `docs/experiment_log.md`): "
            f"**{n_variants} varian** (Bonferroni alpha = `{bonf_alpha:.5f}`)",
            "",
            "> **Peringatan Data Mining & Multiple Testing:** Sebanyak "
            f"{n_variants} varian historis pernah dieksplorasi sebelum parameter dibekukan. "
            "Hanya sinyal forward baru setelah pembekuan yang dihitung di bawah ini. "
            "Hit rate hanya dilaporkan untuk transparansi dan TIDAK dijadikan target optimasi.",
            "",
            "## Ringkasan Keputusan Per Strategi",
            "",
            "| Strategi | Sinyal Forward | Trade Selesai | Expectancy (R) | PF | MaxDD | "
            "P(Exp > 0) | CI 80% Bawah (R) | Jendela Positif | Kesimpulan |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|---|",
        ]

        for sid, st in report["strategies"].items():
            pf_val = st["profit_factor"]
            pf_str = "inf" if math.isinf(pf_val) else f"{pf_val:.3f}"
            br = st["bootstrap_r"]
            lines.append(
                f"| `{sid}` | {st['total_forward_signals']} | "
                f"{st['resolved_trades']}/{st['minimum_required']} | "
                f"{st['expectancy_r']:+.4f} R | {pf_str} | {st['max_drawdown_pct']:.2f}% | "
                f"{br['prob_positive'] * 100:.1f}% | {br['ci80_low']:+.4f} R | "
                f"{st['positive_windows']}/{st['total_windows']} | **{st['verdict']}** |"
            )

        for sid, st in report["strategies"].items():
            pf_val = st["profit_factor"]
            pf_str = "inf" if math.isinf(pf_val) else f"{pf_val:.3f}"
            br = st["bootstrap_r"]
            bp = st["bootstrap_pct"]
            ex3 = st["ex_top3"]
            mt = st["multiple_testing"]
            cst = st["costs"]
            hashes_str = ", ".join(st["frozen_config_hashes"]) or "-"

            lines.extend(
                [
                    "",
                    "---",
                    "",
                    f"## Strategi: `{sid}`",
                    "",
                    f"- **Kesimpulan Otomatis:** **{st['verdict']}**",
                    f"- **Rekomendasi:** {st['recommendation']}",
                    f"- **Hash Konfigurasi Beku:** `{hashes_str}`",
                    f"- **Sampel Forward:** {st['total_forward_signals']} sinyal "
                    f"(selesai: **{st['resolved_trades']}**, pending: {st['pending_signals']}, "
                    f"pra-beku dikecualikan: {st['pre_freeze_excluded_signals']})",
                ]
            )

            if st["suspicious_flag"]:
                lines.extend(
                    [
                        "",
                        "> **PERINGATAN HASIL MENCURIGAKAN (Bagian 2):** "
                        + "; ".join(st["suspicious_reasons"])
                        + ". Anggap ini sebagai indikasi bug sampai pemeriksaan look-ahead, "
                        "recursive, dan data leakage membuktikan sebaliknya.",
                    ]
                )

            if st["failed_criteria"]:
                lines.extend(["", "### Kriteria Bagian 1 yang Tidak Terpenuhi", ""])
                for reason in st["failed_criteria"]:
                    lines.append(f"- {reason}")

            win_hdr = (
                f"### Konsistensi 4 Jendela Waktu "
                f"({st['positive_windows']}/{st['total_windows']} Positif)"
            )
            lines.extend(
                [
                    "",
                    "### Metrik Performa & Risiko",
                    "",
                    f"- Hit rate (TP1 sebelum SL, hanya dilaporkan): **{st['hit_rate_pct']:.2f}%** "
                    f"(TP: {st['tp_first_count']}, SL: {st['sl_first_count']}, "
                    f"48h none: {st['none_touch_count']})",
                    f"- Expectancy bersih: **{st['expectancy_r']:+.4f} R** "
                    f"({st['expectancy_pct']:+.3f}%)",
                    f"- Profit factor: **{pf_str}**",
                    f"- Simulasi ekuitas portofolio: `{self.config.starting_equity:.2f}` -> "
                    f"**`{st['final_equity_usdt']:.2f}` USDT** ({st['total_return_pct']:+.2f}%)",
                    f"- Max drawdown: **{st['max_drawdown_pct']:.2f}%** (batas <= 10.0%)",
                    f"- Sharpe (annualized 365d): **{st['sharpe_annualized']:.3f}** | "
                    f"Sharpe per-trade: `{mt['trade_sharpe']:.4f}`",
                    "",
                    "### Keyakinan Statistik (Bootstrap)",
                    "",
                    f"- `P(expectancy R > 0)`: **{br['prob_positive'] * 100:.2f}%** "
                    "(syarat >= 80.0%)",
                    f"- CI 80% Expectancy (R): `[{br['ci80_low']:+.4f}, {br['ci80_high']:+.4f}]` "
                    "(syarat batas bawah >= 0.0)",
                    f"- CI 95% Expectancy (R): `[{br['ci95_low']:+.4f}, {br['ci95_high']:+.4f}]`",
                    f"- `P(expectancy % > 0)`: **{bp['prob_positive'] * 100:.2f}%** | "
                    f"CI 80%: `[{bp['ci80_low']:+.3f}%, {bp['ci80_high']:+.3f}%]` | "
                    f"CI 95%: `[{bp['ci95_low']:+.3f}%, {bp['ci95_high']:+.3f}%]`",
                    f"- Multiple testing (N={int(mt['variants_tested'])}): "
                    f"Bonferroni alpha=`{mt['bonferroni_alpha']:.5f}`, "
                    f"Null Max SR=`{mt['null_max_sharpe']:.4f}`, "
                    f"Deflated Sharpe Prob=`{mt['dsr_prob'] * 100:.1f}%`",
                    "",
                    "### Uji Ketahanan Outlier (Tanpa 3 Trade Terbaik)",
                    "",
                    f"- Kontribusi 3 trade terbaik: `{ex3['top3_pnl_usdt']:+.2f} USDT`",
                    f"- Total profit tanpa 3 trade terbaik: "
                    f"**`{ex3['profit_ex_top3_usdt']:+.2f} USDT`** "
                    f"(`{ex3['total_r_ex_top3']:+.2f} R`, "
                    f"rata-rata `{ex3['expectancy_r_ex_top3']:+.4f} R` "
                    f"/ `{ex3['expectancy_pct_ex_top3']:+.3f}%`)",
                    "",
                    win_hdr,
                    "",
                ]
            )

            if not st["time_windows"]:
                lines.append("Belum cukup trade untuk membagi 4 jendela waktu.")
            else:
                lines.append(
                    "| Jendela | Periode | Trade | Expectancy (R) | Total PnL (USDT) | Positif |"
                )
                lines.append("|---:|---|---:|---:|---:|---|")
                for w in st["time_windows"]:
                    d0 = datetime.fromtimestamp(w["start_ts"], tz=UTC).strftime("%Y-%m-%d")
                    d1 = datetime.fromtimestamp(w["end_ts"], tz=UTC).strftime("%Y-%m-%d")
                    lines.append(
                        f"| W{w['window']} | {d0} .. {d1} | {w['count']} | "
                        f"{w['expectancy_r']:+.4f} R | {w['total_pnl_usdt']:+.2f} | "
                        f"{'YA' if w['positive'] else 'TIDAK'} |"
                    )

            lines.extend(["", "### Hasil per Koin", ""])
            if not st["per_coin"]:
                lines.append("Belum ada trade terselesaikan per koin.")
            else:
                lines.append(
                    "| Pair | Trade | Hit Rate | Expectancy (R) | Expectancy (%) | PnL (USDT) |"
                )
                lines.append("|---|---:|---:|---:|---:|---:|")
                for c in st["per_coin"]:
                    lines.append(
                        f"| {c['symbol']} | {c['count']} | {c['hit_rate_pct']:.1f}% | "
                        f"{c['expectancy_r']:+.4f} R | {c['expectancy_pct']:+.3f}% | "
                        f"{c['total_pnl_usdt']:+.2f} |"
                    )

            lines.extend(["", "### Hasil per Rezim BTC", ""])
            if not st["per_btc_regime"]:
                lines.append("Belum ada trade terselesaikan per rezim BTC.")
            else:
                lines.append("| Rezim BTC | Trade | Hit Rate | Exp (R) | Exp (%) | PnL (USDT) |")
                lines.append("|---|---:|---:|---:|---:|---:|")
                for r in st["per_btc_regime"]:
                    lines.append(
                        f"| {r['regime']} | {r['count']} | {r['hit_rate_pct']:.1f}% | "
                        f"{r['expectancy_r']:+.4f} R | {r['expectancy_pct']:+.3f}% | "
                        f"{r['total_pnl_usdt']:+.2f} |"
                    )

            lines.extend(
                [
                    "",
                    "### Biaya Nyata (Fee, Slippage, & API LLM)",
                    "",
                    f"- Asumsi biaya PP: `{cst['roundtrip_cost_pct']:.2f}%` "
                    f"(fee `{cst['fee_pct_per_side']:.2f}%`/sisi + "
                    f"slippage `{cst['slippage_pct_per_side']:.2f}%`/sisi)",
                    f"- Total estimasi fee simulasi: `{cst['total_fee_usdt']:.4f} USDT` | "
                    f"slippage: `{cst['total_slippage_usdt']:.4f} USDT`",
                    f"- Biaya API LLM aktual (tabel `llm_decisions`): "
                    f"`${cst['llm_api_cost_usd']:.6f}` ({cst['llm_calls']} panggilan)",
                ]
            )

        return "\n".join(lines) + "\n"

    def generate(
        self,
        output_path: str | Path | None = None,
        *,
        frozen_after_ts: int | None = None,
        resamples: int = 10_000,
        seed: int = 42,
        variants_tested: int | None = None,
    ) -> tuple[Path, dict[str, Any]]:
        """Compute forward report and write Markdown to reports/forward_report.md by default."""
        report = self.compute_report(
            frozen_after_ts=frozen_after_ts,
            resamples=resamples,
            seed=seed,
            variants_tested=variants_tested,
        )
        markdown = self.render_markdown(report)
        target = (
            Path(output_path)
            if output_path is not None
            else Path(self.config.paths.reports_dir) / "forward_report.md"
        )
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(markdown, encoding="utf-8")
        return target, report
