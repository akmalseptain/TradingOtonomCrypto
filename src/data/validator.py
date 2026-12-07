"""OHLCV integrity validator (gaps, duplicates, monotonic order, and candle consistency)."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from src.core.clock import parse_timeframe_seconds
from src.data.cache import OHLCV_COLUMNS


@dataclass(frozen=True)
class DataCheckReport:
    """Validation summary for a cached OHLCV dataset."""

    symbol: str
    timeframe: str
    path: str
    row_count: int
    start_ts: int | None
    end_ts: int | None
    duplicate_count: int
    gap_count: int
    gaps: list[tuple[int, int, int]] = field(default_factory=list)
    invalid_ohlc_count: int = 0
    non_monotonic_count: int = 0
    ok: bool = False


def drop_unclosed_candle(df: pd.DataFrame, timeframe: str, now_ms: int) -> pd.DataFrame:
    """Keep only fully closed candles where bar_open_ts + tf_ms <= now_ms."""
    if df is None or len(df) == 0:
        return df.copy() if df is not None else pd.DataFrame(columns=list(OHLCV_COLUMNS))
    tf_ms = parse_timeframe_seconds(timeframe) * 1000
    mask = df["timestamp"].astype("int64") + tf_ms <= now_ms
    return df.loc[mask].copy().reset_index(drop=True)


def validate_ohlcv(
    df: pd.DataFrame,
    timeframe: str,
    *,
    symbol: str = "",
    path: str = "",
) -> DataCheckReport:
    """Inspect an OHLCV DataFrame for missing bars, duplicates, ordering, and invalid prices."""
    tf_ms = parse_timeframe_seconds(timeframe) * 1000
    if df is None or any(col not in df.columns for col in OHLCV_COLUMNS) or len(df) == 0:
        return DataCheckReport(
            symbol=symbol,
            timeframe=timeframe,
            path=path,
            row_count=0,
            start_ts=None,
            end_ts=None,
            duplicate_count=0,
            gap_count=0,
            gaps=[],
            invalid_ohlc_count=0,
            non_monotonic_count=0,
            ok=False,
        )

    ts = df["timestamp"].to_numpy(dtype=np.int64)
    row_count = int(len(ts))
    duplicate_count = int(df["timestamp"].duplicated().sum())

    gaps: list[tuple[int, int, int]] = []
    non_monotonic_count = 0
    if row_count > 1:
        diffs = np.diff(ts)
        non_monotonic_count = int(np.sum(diffs <= 0))
        gap_indices = np.flatnonzero(diffs > tf_ms)
        for idx in gap_indices:
            prev_ts = int(ts[idx])
            next_ts = int(ts[idx + 1])
            diff = next_ts - prev_ts
            missing_bars = max(1, (diff // tf_ms) - 1)
            gaps.append((prev_ts, next_ts, int(missing_bars)))

    o = df["open"].to_numpy(dtype=np.float64)
    h = df["high"].to_numpy(dtype=np.float64)
    low = df["low"].to_numpy(dtype=np.float64)
    c = df["close"].to_numpy(dtype=np.float64)
    v = df["volume"].to_numpy(dtype=np.float64)

    finite_mask = (
        np.isfinite(o) & np.isfinite(h) & np.isfinite(low) & np.isfinite(c) & np.isfinite(v)
    )
    positive_mask = (o > 0) & (h > 0) & (low > 0) & (c > 0) & (v >= 0)
    candle_bounds = (h >= np.maximum(np.maximum(o, c), low)) & (
        low <= np.minimum(np.minimum(o, c), h)
    )
    valid_mask = finite_mask & positive_mask & candle_bounds
    invalid_ohlc_count = int(np.sum(~valid_mask))

    ok = (
        row_count > 0
        and duplicate_count == 0
        and len(gaps) == 0
        and invalid_ohlc_count == 0
        and non_monotonic_count == 0
    )
    return DataCheckReport(
        symbol=symbol,
        timeframe=timeframe,
        path=path,
        row_count=row_count,
        start_ts=int(ts[0]),
        end_ts=int(ts[-1]),
        duplicate_count=duplicate_count,
        gap_count=len(gaps),
        gaps=gaps,
        invalid_ohlc_count=invalid_ohlc_count,
        non_monotonic_count=non_monotonic_count,
        ok=ok,
    )
