"""Idempotent forward signal outcome tracker (+15m, +1h, +4h, +24h, +48h first-touch)."""

from __future__ import annotations

import logging
import math

import pandas as pd

from src.core.clock import Clock, SystemClock, parse_timeframe_seconds
from src.core.config import BotConfig
from src.core.models import FirstTouch
from src.data.cache import OHLCV_COLUMNS, OHLCVCache
from src.data.validator import drop_unclosed_candle
from src.exchange.client import ExchangeClient
from src.storage.database import Database
from src.tracker.repository import SignalRepository

OUTCOME_HORIZONS: tuple[tuple[str, int], ...] = (
    ("15m", 900),
    ("1h", 3_600),
    ("4h", 14_400),
    ("24h", 86_400),
    ("48h", 172_800),
)


def evaluate_first_touch(
    candles: pd.DataFrame,
    entry: float,
    stop: float,
    tp1: float,
) -> tuple[FirstTouch, float, float]:
    """Scan chronological fine candles for MFE%, MAE%, and conservative SL-first touch."""
    if candles is None or len(candles) == 0 or entry <= 0:
        return FirstTouch.NONE, 0.0, 0.0

    highs = candles["high"].to_numpy(dtype=float)
    lows = candles["low"].to_numpy(dtype=float)

    max_high = float(highs.max())
    min_low = float(lows.min())
    mfe_pct = ((max_high - entry) / entry) * 100.0
    mae_pct = ((min_low - entry) / entry) * 100.0

    touch = FirstTouch.NONE
    for h_val, l_val in zip(highs, lows, strict=True):
        hit_sl = math.isfinite(l_val) and l_val <= stop
        hit_tp = math.isfinite(h_val) and h_val >= tp1
        # Conservative tie-break: assume SL triggers first if both hit in the same candle.
        if hit_sl:
            touch = FirstTouch.SL
            break
        if hit_tp:
            touch = FirstTouch.TP
            break

    return touch, float(mfe_pct), float(mae_pct)


class SignalOutcomeTracker:
    """Resolves pending horizon returns and TP1/SL first-touch outcomes idempotently."""

    def __init__(
        self,
        config: BotConfig,
        db: Database,
        exchange: ExchangeClient,
        cache: OHLCVCache,
        *,
        clock: Clock | None = None,
        detail_timeframe: str = "5m",
        logger: logging.Logger | None = None,
    ) -> None:
        self.config = config
        self.db = db
        self.exchange = exchange
        self.cache = cache
        self.clock: Clock = clock if clock is not None else SystemClock()
        self.detail_timeframe = detail_timeframe
        self.repo = SignalRepository(db, clock=self.clock)
        self._logger = logger or logging.getLogger("trading_bot.tracker")

    def _load_candles_window(
        self,
        symbol: str,
        start_ms: int,
        end_ms: int,
        now_ms: int,
    ) -> pd.DataFrame:
        tf = self.detail_timeframe
        tf_ms = parse_timeframe_seconds(tf) * 1000
        cached = self.cache.load(self.config.exchange_id, symbol, tf)
        cached = drop_unclosed_candle(cached, tf, now_ms)

        need_fetch = len(cached) == 0
        if not need_fetch:
            first_ts = int(cached["timestamp"].iloc[0])
            last_ts = int(cached["timestamp"].iloc[-1])
            if first_ts > start_ms or last_ts + tf_ms < end_ms:
                need_fetch = True

        if need_fetch:
            try:
                cursor = start_ms
                collected: list[list[float | int]] = []
                while cursor < end_ms:
                    batch = self.exchange.fetch_ohlcv(
                        symbol, timeframe=tf, since=cursor, limit=1000
                    )
                    if not batch:
                        break
                    collected.extend(batch)
                    max_ts = max(int(row[0]) for row in batch)
                    next_cursor = max_ts + tf_ms
                    if next_cursor <= cursor:
                        break
                    cursor = next_cursor
                if collected:
                    new_df = pd.DataFrame(collected, columns=list(OHLCV_COLUMNS))
                    new_df = drop_unclosed_candle(new_df, tf, now_ms)
                    cached = self.cache.merge_and_save(self.config.exchange_id, symbol, tf, new_df)
            except Exception as exc:
                self._logger.warning("Gagal mengambil candle detail %s (%s): %s", symbol, tf, exc)

        if len(cached) == 0:
            return cached
        mask = (cached["timestamp"] >= start_ms) & (cached["timestamp"] < end_ms)
        return cached.loc[mask].sort_values("timestamp").reset_index(drop=True)

    def update_pending_outcomes(self) -> int:
        now_ts = int(self.clock.now_ts())
        now_ms = now_ts * 1000
        signals = self.repo.list_signals(limit=1000)
        resolved_count = 0

        for sig in reversed(signals):
            sig_id = int(sig["id"])
            sig_ts = int(sig["ts"])
            entry = float(sig["entry"])
            stop = float(sig["stop"])
            tp1 = float(sig["tp1"])

            existing = {o["horizon"] for o in self.repo.get_outcomes_for_signal(sig_id)}
            due_horizons = [
                (label, sec)
                for label, sec in OUTCOME_HORIZONS
                if label not in existing and now_ts >= sig_ts + sec
            ]
            if not due_horizons:
                continue

            max_sec = max(sec for _label, sec in due_horizons)
            window_df = self._load_candles_window(
                str(sig["symbol"]),
                start_ms=sig_ts * 1000,
                end_ms=(sig_ts + max_sec) * 1000,
                now_ms=now_ms,
            )
            if len(window_df) == 0:
                continue

            for label, sec in due_horizons:
                target_ms = (sig_ts + sec) * 1000
                sub = window_df.loc[window_df["timestamp"] < target_ms]
                if len(sub) == 0:
                    continue
                close_price = float(sub["close"].iloc[-1])
                ret_pct = ((close_price - entry) / entry) * 100.0 if entry > 0 else 0.0
                touch, mfe_pct, mae_pct = evaluate_first_touch(sub, entry, stop, tp1)

                # Record resolved_ts based on the bar that triggered TP/SL or horizon end.
                resolved_ts = sig_ts + sec
                if touch is not FirstTouch.NONE:
                    for row_ts, row_h, row_l in zip(
                        sub["timestamp"].to_numpy(dtype=int),
                        sub["high"].to_numpy(dtype=float),
                        sub["low"].to_numpy(dtype=float),
                        strict=True,
                    ):
                        if (touch is FirstTouch.SL and row_l <= stop) or (
                            touch is FirstTouch.TP and row_h >= tp1
                        ):
                            resolved_ts = int(row_ts // 1000)
                            break

                inserted = self.repo.save_outcome(
                    signal_id=sig_id,
                    horizon=label,
                    price=close_price,
                    return_pct=round(ret_pct, 4),
                    mfe_pct=round(mfe_pct, 4),
                    mae_pct=round(mae_pct, 4),
                    first_touch=touch,
                    resolved_ts=resolved_ts,
                )
                if inserted:
                    resolved_count += 1

        return resolved_count
