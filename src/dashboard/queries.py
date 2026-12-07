"""Read-only SQLite WAL data provider and Plotly chart builder for Streamlit dashboard."""

from __future__ import annotations

import json
from collections import deque
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from src.core.clock import Clock, SystemClock, trading_day_key
from src.core.config import BotConfig
from src.data.cache import OHLCVCache
from src.notify.service import NotificationService
from src.scanner.watchlist import WatchlistManager
from src.storage.database import Database
from src.storage.repository import BaseRepository
from src.strategy.indicators import ema
from src.tracker.forward_report import ForwardReportGenerator
from src.tracker.report import SignalReportGenerator
from src.tracker.repository import SignalRepository


class DashboardDataProvider:
    """Provides read-only SQLite WAL views and notification read toggles (zero API keys)."""

    def __init__(
        self,
        db: Database,
        cache: OHLCVCache,
        config: BotConfig,
        *,
        clock: Clock | None = None,
    ) -> None:
        self.db = db
        self.cache = cache
        self.config = config
        self.clock: Clock = clock if clock is not None else SystemClock()
        self.base_repo = BaseRepository(db, clock=self.clock)
        self.watchlist_mgr = WatchlistManager(db, clock=self.clock)
        self.signal_repo = SignalRepository(db, clock=self.clock)
        self.notif_service = NotificationService(db, config, notifiers=[], clock=self.clock)
        self.report_gen = SignalReportGenerator(config, db, clock=self.clock)
        self.forward_report_gen = ForwardReportGenerator(config, db, clock=self.clock)

    def get_overview_metrics(self) -> dict[str, Any]:
        state = self.base_repo.get_all_state()
        status = state.get("status", "RUNNING")
        equity = float(state.get("equity", self.config.starting_equity))
        peak_equity = float(state.get("peak_equity", max(equity, self.config.starting_equity)))
        drawdown_pct = (
            ((peak_equity - equity) / peak_equity) * 100.0
            if peak_equity > 0 and equity < peak_equity
            else 0.0
        )

        day_key = trading_day_key(self.config.timezone, self.clock.now_utc())
        tz = ZoneInfo(self.config.timezone)
        day_start_dt = datetime.strptime(day_key, "%Y-%m-%d").replace(tzinfo=tz)
        day_start_ts = int(day_start_dt.astimezone(UTC).timestamp())

        with self.db.connection() as conn:
            pnl_row = conn.execute(
                """
                SELECT COALESCE(SUM(t.pnl_net), 0.0) AS pnl_today
                FROM trades t
                JOIN positions p ON p.id = t.position_id
                WHERE p.closed_ts >= ?;
                """,
                (day_start_ts,),
            ).fetchone()
            open_row = conn.execute(
                "SELECT COUNT(*) AS cnt FROM positions WHERE status IN ('open', 'partial_tp1');"
            ).fetchone()
            unread_row = conn.execute(
                "SELECT COUNT(*) AS cnt FROM notifications WHERE read = 0;"
            ).fetchone()
            sig_row = conn.execute("SELECT COUNT(*) AS cnt FROM signals;").fetchone()
            pend_row = conn.execute(
                "SELECT COUNT(*) AS cnt FROM signals WHERE status = 'pending';"
            ).fetchone()
            gap_row = conn.execute("SELECT COUNT(*) AS cnt FROM downtime_gaps;").fetchone()

        state_strats = state.get("active_strategies", "")
        if state_strats.strip():
            strategies_active = [s.strip() for s in state_strats.split(",") if s.strip()]
        else:
            strategies_active = (
                [s.strategy_id for s in self.config.portfolio if s.enabled]
                if self.config.portfolio
                else [self.config.strategy.name]
            )

        return {
            "status": status,
            "mode": state.get("active_mode", self.config.mode.value),
            "exchange_id": state.get("active_exchange_id") or self.config.exchange_id,
            "equity": round(equity, 2),
            "peak_equity": round(peak_equity, 2),
            "drawdown_pct": round(drawdown_pct, 2),
            "pnl_today": round(float(pnl_row["pnl_today"] if pnl_row else 0.0), 2),
            "open_positions_count": int(open_row["cnt"] if open_row else 0),
            "unread_notifications": int(unread_row["cnt"] if unread_row else 0),
            "total_signals": int(sig_row["cnt"] if sig_row else 0),
            "pending_signals_count": int(pend_row["cnt"] if pend_row else 0),
            "downtime_gaps_count": int(gap_row["cnt"] if gap_row else 0),
            "strategies_active": strategies_active,
            "last_scan_ts": int(state["last_scan_ts"]) if state.get("last_scan_ts") else None,
            "halt_reason": state.get("halt_reason", ""),
            "pause_until_day": state.get("pause_until_day", ""),
            "last_unmonitored_gap": state.get("last_unmonitored_gap", ""),
            "stop_file_present": Path(self.config.paths.stop_file).exists(),
        }

    def get_strategy_ids(self) -> list[str]:
        ids = set(self.signal_repo.list_strategy_ids())
        for slot in self.config.portfolio:
            if slot.enabled:
                ids.add(slot.strategy_id)
        return sorted(ids)

    def get_watchlist_df(self) -> pd.DataFrame:
        items = self.watchlist_mgr.get_current_watchlist()
        return pd.DataFrame(items) if items else pd.DataFrame()

    def get_watchlist_events_df(self, limit: int = 100) -> pd.DataFrame:
        events = self.watchlist_mgr.get_recent_events(limit=limit)
        return pd.DataFrame(events) if events else pd.DataFrame()

    def get_signals_df(
        self,
        limit: int = 200,
        *,
        strategy_id: str | None = None,
    ) -> pd.DataFrame:
        signals = self.signal_repo.list_signals(strategy_id=strategy_id, limit=limit)
        return pd.DataFrame(signals) if signals else pd.DataFrame()

    def get_signal_ohlcv(
        self,
        symbol: str,
        *,
        timeframe: str | None = None,
        strategy_id: str | None = None,
    ) -> pd.DataFrame:
        tf = timeframe
        if tf is None and strategy_id:
            for slot in self.config.portfolio:
                if slot.strategy_id == strategy_id:
                    tf = slot.strategy.tf_signal
                    break
        if tf is None:
            tf = self.config.strategy.tf_signal
        state = self.base_repo.get_all_state()
        active_exchange = state.get("active_exchange_id") or self.config.exchange_id
        df = self.cache.load(active_exchange, symbol, tf)
        if df.empty and active_exchange != self.config.exchange_id:
            df = self.cache.load(self.config.exchange_id, symbol, tf)
        if df.empty and timeframe is None:
            for ex_cand in (
                active_exchange,
                *([self.config.exchange_id] if self.config.exchange_id != active_exchange else []),
            ):
                for tf_cand in ("15m", "1h", "4h"):
                    if tf_cand == tf:
                        continue
                    probe = self.cache.load(ex_cand, symbol, tf_cand)
                    if not probe.empty:
                        return probe
        return df

    def get_open_positions_df(self) -> pd.DataFrame:
        with self.db.connection() as conn:
            rows = conn.execute(
                """
                SELECT * FROM positions
                WHERE status IN ('open', 'partial_tp1')
                ORDER BY opened_ts DESC;
                """
            ).fetchall()
        return pd.DataFrame([dict(r) for r in rows]) if rows else pd.DataFrame()

    def get_trades_df(self, limit: int = 200) -> pd.DataFrame:
        with self.db.connection() as conn:
            rows = conn.execute(
                """
                SELECT t.*, p.symbol, p.strategy_id, p.opened_ts, p.closed_ts, p.mode
                FROM trades t
                JOIN positions p ON p.id = t.position_id
                ORDER BY p.closed_ts DESC, t.id DESC
                LIMIT ?;
                """,
                (limit,),
            ).fetchall()
        return pd.DataFrame([dict(r) for r in rows]) if rows else pd.DataFrame()

    def get_equity_curve_df(self) -> pd.DataFrame:
        with self.db.connection() as conn:
            rows = conn.execute(
                "SELECT ts, equity, drawdown, mode FROM equity_curve ORDER BY ts ASC;"
            ).fetchall()
        return pd.DataFrame([dict(r) for r in rows]) if rows else pd.DataFrame()

    def get_signal_performance(self, *, strategy_id: str | None = None) -> dict[str, Any]:
        return self.report_gen.compute_metrics(strategy_id=strategy_id)

    def get_forward_report(
        self,
        *,
        frozen_after_ts: int | None = None,
        resamples: int = 10_000,
    ) -> dict[str, Any]:
        return self.forward_report_gen.compute_report(
            frozen_after_ts=frozen_after_ts,
            resamples=resamples,
        )

    def get_notifications_df(self, *, unread_only: bool = False, limit: int = 100) -> pd.DataFrame:
        items = self.notif_service.list_notifications(unread_only=unread_only, limit=limit)
        return pd.DataFrame(items) if items else pd.DataFrame()

    def mark_notification_read(self, notif_id: int) -> None:
        self.notif_service.mark_read(notif_id)

    def mark_all_notifications_read(self) -> None:
        self.notif_service.mark_all_read()

    def get_errors_df(self, limit: int = 100) -> pd.DataFrame:
        rows = self.base_repo.list_errors(limit=limit)
        return pd.DataFrame(rows) if rows else pd.DataFrame()

    def get_downtime_gaps_df(self, limit: int = 100) -> pd.DataFrame:
        rows = self.base_repo.list_downtime_gaps(limit=limit)
        return pd.DataFrame(rows) if rows else pd.DataFrame()

    def read_recent_logs(self, lines: int = 100) -> str:
        log_path = Path(self.config.paths.logs_dir) / "bot.log"
        if not log_path.is_file():
            return ""
        with log_path.open("r", encoding="utf-8", errors="replace") as fh:
            tail = deque(fh, maxlen=lines)
        return "".join(tail)

    def get_pending_signals_df(self, ttl_sec: int = 300) -> pd.DataFrame:
        with self.db.connection() as conn:
            rows = conn.execute(
                "SELECT * FROM signals WHERE status = 'pending' ORDER BY ts DESC, id DESC;"
            ).fetchall()
        if not rows:
            return pd.DataFrame()
        now_sec = int(self.clock.now_ts())
        items: list[dict[str, Any]] = []
        for row in rows:
            item = dict(row)
            reason = json.loads(item["reason_json"]) if item.get("reason_json") else {}
            item["reason"] = reason
            created_ts = int(reason.get("created_ts") or item["ts"])
            item["created_ts"] = created_ts
            item["remaining_sec"] = max(0, (created_ts + ttl_sec) - now_sec)
            items.append(item)
        return pd.DataFrame(items)

    def get_recent_commands_df(self, limit: int = 50) -> pd.DataFrame:
        with self.db.connection() as conn:
            rows = conn.execute(
                "SELECT id, ts, command, args, status FROM commands ORDER BY id DESC LIMIT ?;",
                (limit,),
            ).fetchall()
        return pd.DataFrame([dict(r) for r in rows]) if rows else pd.DataFrame()

    def enqueue_stop(self) -> int:
        return self.base_repo.enqueue_command("STOP", {"source": "dashboard"})

    def enqueue_resume(self) -> int:
        return self.base_repo.enqueue_command("RESUME", {"source": "dashboard"})

    def enqueue_buy(self, signal_id: int) -> int:
        return self.base_repo.enqueue_command(
            "BUY", {"signal_id": int(signal_id), "source": "dashboard"}
        )

    def enqueue_ignore(self, signal_id: int) -> int:
        return self.base_repo.enqueue_command(
            "IGNORE", {"signal_id": int(signal_id), "source": "dashboard"}
        )

    def enqueue_set_mode(self, mode: str) -> int:
        norm = mode.strip().lower()
        if norm == "live" or norm not in {"signal", "paper", "semi"}:
            raise ValueError(
                f"Mode '{mode}' tidak diperbolehkan dari dashboard (pilih signal|paper|semi)."
            )
        return self.base_repo.enqueue_command("SET_MODE", {"mode": norm, "source": "dashboard"})

    def get_llm_decisions_df(self, limit: int = 100) -> pd.DataFrame:
        with self.db.connection() as conn:
            rows = conn.execute(
                """
                SELECT id, ts, signal_id, symbol, role, provider, model,
                       decision, confidence, risk_score, reasons_json,
                       latency_ms, input_tokens, output_tokens, cost_usd, status, error
                FROM llm_decisions
                ORDER BY ts DESC, id DESC
                LIMIT ?;
                """,
                (limit,),
            ).fetchall()
        return pd.DataFrame([dict(r) for r in rows]) if rows else pd.DataFrame()

    def get_llm_decision_for_signal(self, signal_id: int) -> dict[str, Any] | None:
        with self.db.connection() as conn:
            row = conn.execute(
                """
                SELECT * FROM llm_decisions
                WHERE signal_id = ?
                ORDER BY id DESC LIMIT 1;
                """,
                (int(signal_id),),
            ).fetchone()
        if row is None:
            return None
        item = dict(row)
        item["reasons"] = json.loads(item["reasons_json"]) if item.get("reasons_json") else []
        return item


def build_signal_chart(df: pd.DataFrame, signal_row: dict[str, Any]) -> go.Figure:
    """Create Plotly candlestick chart with EMA21, peak/pullback markers, Entry, SL, and TP1."""
    fig = make_subplots(
        rows=2,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.04,
        row_heights=[0.74, 0.26],
    )

    symbol = str(signal_row.get("symbol", ""))
    if df is None or len(df) == 0:
        fig.update_layout(
            title=f"{symbol} (Data candle belum tersedia di cache)",
            height=420,
            template="plotly_dark",
        )
        return fig

    work = df.sort_values("timestamp").tail(120).reset_index(drop=True)
    times = pd.to_datetime(work["timestamp"], unit="ms", utc=True)
    ema21_vals = ema(work["close"], 21)

    fig.add_trace(
        go.Candlestick(
            x=times,
            open=work["open"],
            high=work["high"],
            low=work["low"],
            close=work["close"],
            name=symbol,
        ),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=times,
            y=ema21_vals,
            mode="lines",
            name="EMA21",
            line={"color": "#f59e0b", "width": 1.6},
        ),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Bar(
            x=times,
            y=work["volume"],
            name="Volume",
            marker_color="#64748b",
            opacity=0.65,
        ),
        row=2,
        col=1,
    )

    entry = float(signal_row["entry"])
    stop = float(signal_row["stop"])
    tp1 = float(signal_row["tp1"])

    fig.add_hline(
        y=entry, line_color="#38bdf8", line_dash="dash", annotation_text="Entry", row=1, col=1
    )
    fig.add_hline(y=stop, line_color="#ef4444", line_dash="dot", annotation_text="SL", row=1, col=1)
    fig.add_hline(y=tp1, line_color="#22c55e", line_dash="dot", annotation_text="TP1", row=1, col=1)

    raw_reason = signal_row.get("reason")
    if raw_reason is None and isinstance(signal_row.get("reason_json"), str):
        try:
            raw_reason = json.loads(signal_row["reason_json"])
        except json.JSONDecodeError:
            raw_reason = {}
    reason = raw_reason if isinstance(raw_reason, dict) else {}

    peak_ts = reason.get("peak_ts")
    peak_high = reason.get("peak_high")
    if peak_ts and peak_high:
        fig.add_trace(
            go.Scatter(
                x=[pd.to_datetime(int(peak_ts), unit="s", utc=True)],
                y=[float(peak_high)],
                mode="markers+text",
                text=["Puncak"],
                textposition="top center",
                marker={"color": "#f97316", "size": 10, "symbol": "triangle-down"},
                name="Puncak Pump",
            ),
            row=1,
            col=1,
        )

    pullback_low = reason.get("pullback_low")
    sig_ts = signal_row.get("ts")
    if pullback_low and sig_ts:
        fig.add_trace(
            go.Scatter(
                x=[pd.to_datetime(int(sig_ts), unit="s", utc=True)],
                y=[float(pullback_low)],
                mode="markers+text",
                text=["Low Pullback"],
                textposition="bottom center",
                marker={"color": "#38bdf8", "size": 10, "symbol": "triangle-up"},
                name="Low Pullback",
            ),
            row=1,
            col=1,
        )

    don_hi = reason.get("donchian_high")
    if don_hi:
        fig.add_hline(
            y=float(don_hi),
            line_color="#a855f7",
            line_dash="dashdot",
            annotation_text="Donchian High",
            row=1,
            col=1,
        )

    strat_label = str(
        signal_row.get("strategy_id")
        or reason.get("strategy_id")
        or reason.get("strategy")
        or "three_phase"
    )
    fig.update_layout(
        title=f"{symbol} | {strat_label}",
        height=540,
        xaxis_rangeslider_visible=False,
        template="plotly_dark",
        margin={"l": 40, "r": 20, "t": 50, "b": 30},
    )
    return fig
