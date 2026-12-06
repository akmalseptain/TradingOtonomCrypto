"""Offline tests for OHLCV cache, validator, downloader resume, and snapshot collector."""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pandas as pd
import pytest

from src.core.clock import FixedClock
from src.core.models import TickerSnapshot
from src.data.cache import OHLCV_COLUMNS, OHLCVCache
from src.data.downloader import OHLCVDownloader
from src.data.snapshot_collector import SnapshotCollector
from src.data.validator import drop_unclosed_candle, validate_ohlcv
from src.exchange.client import ExchangeClient
from src.storage.database import Database


def _make_bars(start_ms: int, count: int, step_ms: int = 900_000) -> list[list[float]]:
    bars: list[list[float]] = []
    for i in range(count):
        ts = start_ms + i * step_ms
        base = 100.0 + i * 0.5
        bars.append([float(ts), base, base + 2.0, base - 1.0, base + 1.0, 1000.0 + i * 10.0])
    return bars


def test_cache_roundtrip_parquet_and_csv_dedup_sort(tmp_path: Path) -> None:
    cache = OHLCVCache(tmp_path / "ohlcv")
    rows = _make_bars(1_700_000_400_000, 3)
    # Deliberately out of order with duplicate timestamp (newer close wins on keep='last').
    unordered = [rows[2], rows[0], rows[1], [rows[0][0], 100.0, 105.0, 99.0, 104.5, 2222.0]]
    df = pd.DataFrame(unordered, columns=list(OHLCV_COLUMNS))

    for fmt in ("parquet", "csv"):
        path = cache.save("binance", "BTC/USDT", "15m", df, fmt=fmt)
        assert path.is_file()
        loaded = cache.load("binance", "BTC/USDT", "15m", fmt=fmt)
        assert len(loaded) == 3
        assert loaded["timestamp"].is_monotonic_increasing
        assert float(loaded["close"].iloc[0]) == pytest.approx(104.5)

    # merge_and_save adds newer candles without duplicating existing ones
    newer = pd.DataFrame(
        _make_bars(1_700_000_400_000 + 2 * 900_000, 3), columns=list(OHLCV_COLUMNS)
    )
    merged = cache.merge_and_save("binance", "BTC/USDT", "15m", newer, fmt="parquet")
    assert len(merged) == 5
    assert cache.get_first_timestamp("binance", "BTC/USDT", "15m") == int(rows[0][0])
    assert cache.get_last_timestamp("binance", "BTC/USDT", "15m") == int(
        1_700_000_400_000 + 4 * 900_000
    )

    listed = cache.list_cached_files("binance")
    assert len(listed) == 2
    assert {item[2] for item in listed} == {"BTC/USDT"}


def test_validator_detects_gaps_duplicates_non_mono_and_invalid_ohlc() -> None:
    step = 900_000
    base_ts = 1_700_000_400_000
    clean_df = pd.DataFrame(_make_bars(base_ts, 5, step_ms=step), columns=list(OHLCV_COLUMNS))
    ok_report = validate_ohlcv(clean_df, "15m", symbol="BTC/USDT")
    assert ok_report.ok is True
    assert ok_report.gap_count == 0
    assert ok_report.duplicate_count == 0
    assert ok_report.invalid_ohlc_count == 0

    # Inject gap (skip index 2)
    gapped_df = clean_df.drop(index=[2]).reset_index(drop=True)
    gap_report = validate_ohlcv(gapped_df, "15m", symbol="BTC/USDT")
    assert gap_report.ok is False
    assert gap_report.gap_count == 1
    assert gap_report.gaps[0][2] == 1

    # Inject duplicate & invalid high < close
    bad_df = clean_df.copy()
    bad_df = pd.concat([bad_df, bad_df.iloc[[1]]], ignore_index=True)
    bad_df.loc[0, "high"] = 50.0  # lower than open/close
    bad_report = validate_ohlcv(bad_df, "15m", symbol="BTC/USDT")
    assert bad_report.ok is False
    assert bad_report.duplicate_count == 1
    assert bad_report.non_monotonic_count >= 1
    assert bad_report.invalid_ohlc_count == 1


def test_drop_unclosed_candle() -> None:
    step = 900_000
    start = 1_700_000_400_000
    df = pd.DataFrame(_make_bars(start, 4, step_ms=step), columns=list(OHLCV_COLUMNS))
    # now_ms is halfway into bar 3 -> only bars 0, 1, 2 are closed.
    now_ms = start + 3 * step + 120_000
    closed = drop_unclosed_candle(df, "15m", now_ms)
    assert len(closed) == 3
    assert int(closed["timestamp"].iloc[-1]) == start + 2 * step


class _FakePaginatedExchange:
    def __init__(self, bars_by_symbol: dict[str, list[list[float]]]) -> None:
        self.precisionMode = 2
        self.has = {"fetchTickers": True, "fetchOHLCV": True, "fetchOrderBook": True}
        self.markets = {
            sym: {
                "symbol": sym,
                "base": sym.split("/")[0],
                "quote": "USDT",
                "spot": True,
                "active": True,
                "precision": {"price": 2, "amount": 4},
                "limits": {"amount": {"min": 0.001}, "cost": {"min": 10.0}},
            }
            for sym in bars_by_symbol
        }
        self._bars = bars_by_symbol
        self.calls: list[tuple[str, str, int | None, int | None]] = []

    def load_markets(self, reload: bool = False) -> dict[str, Any]:
        return self.markets

    def fetch_ohlcv(
        self,
        symbol: str,
        timeframe: str = "15m",
        since: int | None = None,
        limit: int | None = None,
    ) -> list[list[float]]:
        self.calls.append((symbol, timeframe, since, limit))
        if symbol == "BROKEN/USDT":
            raise RuntimeError("exchange symbol glitch")
        series = self._bars.get(symbol, [])
        filtered = [b for b in series if since is None or int(b[0]) >= since]
        return filtered[: (limit or len(filtered))]


def test_downloader_pagination_resume_unclosed_drop_and_isolation(tmp_path: Path) -> None:
    step = 900_000  # 15m
    # Align start_ms cleanly on 15m boundary
    start_ms = 1_796_400_000_000
    # 10 closed bars + 1 currently forming bar at index 10
    all_bars = _make_bars(start_ms, 11, step_ms=step)
    now_ms = start_ms + 10 * step + 60_000  # bar 10 is still open

    fake = _FakePaginatedExchange({"BTC/USDT": all_bars, "BROKEN/USDT": []})
    clock = FixedClock(datetime.fromtimestamp(now_ms / 1000.0, tz=UTC))
    client = ExchangeClient("binance", ccxt_exchange=fake, clock=clock)
    cache = OHLCVCache(tmp_path / "ohlcv")
    downloader = OHLCVDownloader(
        client,
        cache,
        clock=clock,
        batch_limit=4,
        checkpoint_every=2,
        fmt="parquet",
    )

    # First download: fetches bars 0..9 across paginated calls, drops unclosed bar 10
    res1 = downloader.download_symbol(
        "BTC/USDT",
        "15m",
        since_ms=start_ms,
        until_ms=start_ms + 9 * step,
    )
    assert res1.error is None
    assert res1.fetched_bars == 10
    assert res1.total_bars == 10
    assert res1.resumed_from_ts is None

    # Advance clock by 2 bars (bars 10 and 11 now closed) and resume
    fake._bars["BTC/USDT"] = _make_bars(start_ms, 12, step_ms=step)
    clock.advance(2 * 900.0)
    res2 = downloader.download_symbol(
        "BTC/USDT",
        "15m",
        since_ms=start_ms,
        until_ms=start_ms + 11 * step,
    )
    assert res2.resumed_from_ts == start_ms + 9 * step
    assert res2.fetched_bars == 2
    assert res2.total_bars == 12

    # download_many isolates BROKEN/USDT error without aborting BTC/USDT
    many = downloader.download_many(["BROKEN/USDT", "BTC/USDT"], ["15m"], days=1)
    assert len(many) == 2
    assert many[0].error is not None
    assert many[1].error is None

    reports = downloader.check_all("binance")
    assert len(reports) == 1
    assert reports[0].ok is True


def test_snapshot_collector_batch_save_and_query(tmp_path: Path) -> None:
    db = Database(tmp_path / "bot.db")
    db.init_db()
    collector = SnapshotCollector(db)

    snaps = [
        TickerSnapshot(
            ts=1000,
            symbol="SOL/USDT",
            price=200.0,
            change_24h=22.5,
            vol_24h=80_000_000.0,
            vol_1h=12_000_000.0,
            spread=0.05,
            depth_1pct=50_000.0,
            passed_filter=True,
        ),
        TickerSnapshot(
            ts=1000,
            symbol="DOGE/USDT",
            price=0.35,
            change_24h=4.0,
            vol_24h=25_000_000.0,
            vol_1h=1_000_000.0,
            spread=None,
            depth_1pct=None,
            passed_filter=False,
        ),
    ]
    saved = collector.save_snapshots(snaps)
    assert saved == 2
    assert collector.count_snapshots() == 2

    latest = collector.get_latest_snapshots(limit=5)
    assert len(latest) == 2
    sol_only = collector.get_snapshots_range(900, 1100, symbol="SOL/USDT")
    assert len(sol_only) == 1
    assert sol_only[0]["passed_filter"] == 1
