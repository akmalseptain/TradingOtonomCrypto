"""Resumable historical OHLCV downloader with closed-bar guard and integrity checks."""

from __future__ import annotations

import logging
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from src.core.clock import Clock, SystemClock, parse_timeframe_seconds
from src.data.cache import OHLCV_COLUMNS, OHLCVCache
from src.data.validator import DataCheckReport, drop_unclosed_candle, validate_ohlcv
from src.exchange.client import ExchangeClient

DEFAULT_TIMEFRAMES: tuple[str, ...] = ("1m", "5m", "15m", "1h")


@dataclass(frozen=True)
class DownloadResult:
    """Summary of one symbol/timeframe historical download job."""

    symbol: str
    timeframe: str
    fetched_bars: int
    total_bars: int
    resumed_from_ts: int | None
    path: Path
    error: str | None = None


class OHLCVDownloader:
    """Paginated OHLCV downloader supporting incremental resume and rate-limit pacing."""

    def __init__(
        self,
        exchange: ExchangeClient,
        cache: OHLCVCache,
        *,
        clock: Clock | None = None,
        sleep_fn: Callable[[float], None] = time.sleep,
        batch_limit: int = 1000,
        request_delay_sec: float = 0.0,
        fmt: str = "parquet",
        checkpoint_every: int = 5,
        logger: logging.Logger | None = None,
    ) -> None:
        self.exchange = exchange
        self.cache = cache
        self.clock: Clock = clock if clock is not None else SystemClock()
        self._sleep = sleep_fn
        self.batch_limit = max(1, int(batch_limit))
        self.request_delay_sec = max(0.0, float(request_delay_sec))
        self.fmt = fmt
        self.checkpoint_every = max(1, int(checkpoint_every))
        self._logger = logger or logging.getLogger("trading_bot.data")

    def download_symbol(
        self,
        symbol: str,
        timeframe: str,
        *,
        days: int = 365,
        since_ms: int | None = None,
        until_ms: int | None = None,
    ) -> DownloadResult:
        tf_ms = parse_timeframe_seconds(timeframe) * 1000
        now_ms = self.clock.now_ms()
        end_ms = until_ms if until_ms is not None else ((now_ms // tf_ms) - 1) * tf_ms
        start_ms = since_ms if since_ms is not None else end_ms - (days * 86_400_000)

        target_path = self.cache.path_for(
            self.exchange.exchange_id, symbol, timeframe, fmt=self.fmt
        )
        last_cached = self.cache.get_last_timestamp(
            self.exchange.exchange_id, symbol, timeframe, fmt=self.fmt
        )

        if last_cached is not None and last_cached >= start_ms:
            cursor = last_cached + tf_ms
            resumed_from_ts: int | None = last_cached
        else:
            cursor = start_ms
            resumed_from_ts = None

        if cursor > end_ms:
            existing = self.cache.load(self.exchange.exchange_id, symbol, timeframe, fmt=self.fmt)
            return DownloadResult(
                symbol=symbol,
                timeframe=timeframe,
                fetched_bars=0,
                total_bars=len(existing),
                resumed_from_ts=resumed_from_ts,
                path=target_path,
            )

        pending_rows: list[list[float | int]] = []
        fetched_bars = 0
        batch_counter = 0

        while cursor <= end_ms:
            raw_batch = self.exchange.fetch_ohlcv(
                symbol,
                timeframe=timeframe,
                since=cursor,
                limit=self.batch_limit,
            )
            if not raw_batch:
                break

            raw_max_ts = max(int(row[0]) for row in raw_batch)
            batch_df = pd.DataFrame(raw_batch, columns=list(OHLCV_COLUMNS))
            batch_df = drop_unclosed_candle(batch_df, timeframe, now_ms)
            batch_df = batch_df.loc[
                (batch_df["timestamp"] >= cursor) & (batch_df["timestamp"] <= end_ms)
            ]

            if len(batch_df) > 0:
                rows = batch_df.values.tolist()
                pending_rows.extend(rows)
                fetched_bars += len(rows)

            batch_counter += 1
            if pending_rows and batch_counter % self.checkpoint_every == 0:
                chunk_df = pd.DataFrame(pending_rows, columns=list(OHLCV_COLUMNS))
                self.cache.merge_and_save(
                    self.exchange.exchange_id, symbol, timeframe, chunk_df, fmt=self.fmt
                )
                pending_rows.clear()

            next_cursor = raw_max_ts + tf_ms
            if next_cursor <= cursor:
                self._logger.warning(
                    "Pagination %s (%s) tidak maju (cursor=%d, max=%d); hentikan loop.",
                    symbol,
                    timeframe,
                    cursor,
                    raw_max_ts,
                )
                break
            cursor = next_cursor

            if self.request_delay_sec > 0 and cursor <= end_ms:
                self._sleep(self.request_delay_sec)

        if pending_rows:
            chunk_df = pd.DataFrame(pending_rows, columns=list(OHLCV_COLUMNS))
            merged = self.cache.merge_and_save(
                self.exchange.exchange_id, symbol, timeframe, chunk_df, fmt=self.fmt
            )
            total_bars = len(merged)
        else:
            total_bars = len(
                self.cache.load(self.exchange.exchange_id, symbol, timeframe, fmt=self.fmt)
            )

        return DownloadResult(
            symbol=symbol,
            timeframe=timeframe,
            fetched_bars=fetched_bars,
            total_bars=total_bars,
            resumed_from_ts=resumed_from_ts,
            path=target_path,
        )

    def download_many(
        self,
        symbols: Sequence[str],
        timeframes: Sequence[str] = DEFAULT_TIMEFRAMES,
        *,
        days: int = 365,
    ) -> list[DownloadResult]:
        results: list[DownloadResult] = []
        for symbol in symbols:
            for tf in timeframes:
                path = self.cache.path_for(self.exchange.exchange_id, symbol, tf, fmt=self.fmt)
                try:
                    res = self.download_symbol(symbol, tf, days=days)
                    results.append(res)
                except Exception as exc:
                    self._logger.error("Gagal mengunduh %s (%s): %s", symbol, tf, exc)
                    results.append(
                        DownloadResult(
                            symbol=symbol,
                            timeframe=tf,
                            fetched_bars=0,
                            total_bars=0,
                            resumed_from_ts=None,
                            path=path,
                            error=str(exc),
                        )
                    )
        return results

    def check_all(self, exchange_id: str | None = None) -> list[DataCheckReport]:
        reports: list[DataCheckReport] = []
        cached_entries = self.cache.list_cached_files(exchange_id=exchange_id)
        for _ex, tf, symbol, _fmt, file_path in cached_entries:
            df = self.cache.load_path(file_path)
            reports.append(validate_ohlcv(df, tf, symbol=symbol, path=str(file_path)))
        return reports
