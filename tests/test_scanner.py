"""Offline tests for scanner filters, JUP/SUPER protection, scoring, and multi-cycle scan."""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest

from src.core.clock import FixedClock
from src.core.config import load_config
from src.data.snapshot_collector import SnapshotCollector
from src.exchange.client import ExchangeClient
from src.scanner.filters import (
    compute_anomaly_score,
    compute_listing_age_days,
    compute_orderbook_metrics,
    compute_volume_spike_stats,
    is_excluded_base,
)
from src.scanner.scanner import MarketScanner
from src.storage.database import Database


def test_is_excluded_base_protects_jup_and_super() -> None:
    stable = ["USDT", "USDC", "FDUSD"]
    patterns = ["UP", "DOWN", "BULL", "BEAR"]
    safe = ["JUP", "SUPER"]

    assert is_excluded_base(
        "USDC", stablecoins=stable, blacklist_patterns=patterns, safe_whitelist=safe
    ) == (
        True,
        "stablecoin",
    )
    assert is_excluded_base(
        "BTCUP", stablecoins=stable, blacklist_patterns=patterns, safe_whitelist=safe
    ) == (
        True,
        "blacklist:UP",
    )
    assert is_excluded_base(
        "ETHDOWN", stablecoins=stable, blacklist_patterns=patterns, safe_whitelist=safe
    ) == (
        True,
        "blacklist:DOWN",
    )
    assert is_excluded_base(
        "SOL3L", stablecoins=stable, blacklist_patterns=patterns, safe_whitelist=safe
    ) == (
        True,
        "leveraged_token",
    )
    # Critical regression check from research.md: JUP and SUPER must NOT be filtered out!
    assert is_excluded_base(
        "JUP", stablecoins=stable, blacklist_patterns=patterns, safe_whitelist=safe
    ) == (
        False,
        None,
    )
    assert is_excluded_base(
        "SUPER", stablecoins=stable, blacklist_patterns=patterns, safe_whitelist=safe
    ) == (
        False,
        None,
    )
    # Even without explicit whitelist, endswith('UP') won't catch SUPER ('SUPER' ends with 'ER')
    assert is_excluded_base(
        "SUPER", stablecoins=stable, blacklist_patterns=patterns, safe_whitelist=()
    ) == (
        False,
        None,
    )


def test_orderbook_metrics_and_volume_spike_stats() -> None:
    ob = {
        "bids": [[99.95, 100.0], [99.20, 150.0], [95.00, 1000.0]],
        "asks": [[100.05, 120.0], [100.80, 100.0], [105.00, 1000.0]],
    }
    metrics = compute_orderbook_metrics(ob)
    assert metrics is not None
    spread_pct, total_depth, bid_depth, ask_depth = metrics
    assert spread_pct == pytest.approx((0.10 / 100.05) * 100.0)
    # Levels at 95.0 and 105.0 are outside +-1% from mid=100.0 and must be excluded
    assert bid_depth == pytest.approx(99.95 * 100.0 + 99.20 * 150.0)
    assert ask_depth == pytest.approx(100.05 * 120.0 + 100.80 * 100.0)
    assert total_depth == pytest.approx(bid_depth + ask_depth)

    assert compute_orderbook_metrics({"bids": [], "asks": [[100.0, 1.0]]}) is None

    # Build 25 closed 1h bars: 24 baseline bars ~100k quote vol, last bar 600k quote vol (6x spike)
    bars: list[list[float]] = []
    for i in range(24):
        vol = 1000.0 + (i % 3) * 50.0
        bars.append([float(i * 3_600_000), 99.0, 101.0, 98.0, 100.0, vol])
    bars.append([float(24 * 3_600_000), 100.0, 112.0, 99.0, 100.0, 6000.0])

    vol_1h, vol_ratio, zscore = compute_volume_spike_stats(bars, quote_vol_24h=3_000_000.0)
    assert vol_1h == pytest.approx(600_000.0)
    assert vol_ratio > 5.0
    assert zscore > 5.0

    score = compute_anomaly_score(
        vol_zscore=zscore,
        change_24h_pct=25.0,
        vol_ratio=vol_ratio,
        min_change_24h_pct=15.0,
        min_vol_spike_x=4.0,
    )
    assert score > 2.0


def test_listing_age_drops_unclosed_today_bar() -> None:
    day_ms = 86_400_000
    base = 1_796_000_000_000
    daily = [[float(base + i * day_ms), 1.0, 1.1, 0.9, 1.0, 100.0] for i in range(8)]
    # now_ms falls inside day 7 -> only days 0..6 (7 days) are closed
    now_ms = base + 7 * day_ms + 3_600_000
    assert compute_listing_age_days(daily, now_ms) == 7.0


class _FakeScannerExchange:
    def __init__(self, now_ms: int) -> None:
        self.precisionMode = 2
        self.has = {"fetchTickers": True, "fetchOHLCV": True, "fetchOrderBook": True}
        self.now_ms = now_ms
        self.markets: dict[str, dict[str, Any]] = {
            "JUP/USDT": self._mkt("JUP/USDT", "JUP"),
            "WIDE/USDT": self._mkt("WIDE/USDT", "WIDE"),
            "SHALLOW/USDT": self._mkt("SHALLOW/USDT", "SHALLOW"),
            "NEWCOIN/USDT": self._mkt("NEWCOIN/USDT", "NEWCOIN"),
            "QUIET/USDT": self._mkt("QUIET/USDT", "QUIET"),
            "ERRORPAIR/USDT": self._mkt("ERRORPAIR/USDT", "ERRORPAIR"),
            "BTCUP/USDT": self._mkt("BTCUP/USDT", "BTCUP"),
            "USDC/USDT": self._mkt("USDC/USDT", "USDC"),
        }
        self.tickers: dict[str, dict[str, Any]] = {
            "JUP/USDT": {"last": 1.50, "percentage": 25.0, "quoteVolume": 20_000_000.0},
            "WIDE/USDT": {"last": 2.00, "percentage": 20.0, "quoteVolume": 15_000_000.0},
            "SHALLOW/USDT": {"last": 3.00, "percentage": 18.0, "quoteVolume": 12_000_000.0},
            "NEWCOIN/USDT": {"last": 0.50, "percentage": 35.0, "quoteVolume": 18_000_000.0},
            "QUIET/USDT": {"last": 10.0, "percentage": 2.0, "quoteVolume": 30_000_000.0},
            "ERRORPAIR/USDT": {"last": 5.0, "percentage": 22.0, "quoteVolume": 10_000_000.0},
            "BTCUP/USDT": {"last": 10.0, "percentage": 40.0, "quoteVolume": 50_000_000.0},
            "USDC/USDT": {"last": 1.0, "percentage": 0.1, "quoteVolume": 90_000_000.0},
        }

    @staticmethod
    def _mkt(symbol: str, base: str) -> dict[str, Any]:
        return {
            "symbol": symbol,
            "base": base,
            "quote": "USDT",
            "spot": True,
            "active": True,
            "precision": {"price": 4, "amount": 2},
            "limits": {"amount": {"min": 1.0}, "cost": {"min": 10.0}},
            "info": {"status": "TRADING"},
        }

    def load_markets(self, reload: bool = False) -> dict[str, Any]:
        return self.markets

    def fetch_tickers(self, symbols: list[str] | None = None) -> dict[str, Any]:
        return self.tickers

    def fetch_ohlcv(
        self,
        symbol: str,
        timeframe: str = "15m",
        since: int | None = None,
        limit: int | None = None,
    ) -> list[list[float]]:
        if symbol == "ERRORPAIR/USDT":
            raise RuntimeError("simulated exchange pair outage")

        if timeframe == "1d":
            day_ms = 86_400_000
            count = 3 if symbol == "NEWCOIN/USDT" else 12
            start = ((self.now_ms // day_ms) - count) * day_ms
            return [[float(start + i * day_ms), 1.0, 1.1, 0.9, 1.0, 1000.0] for i in range(count)]

        hour_ms = 3_600_000
        start_h = ((self.now_ms // hour_ms) - 25) * hour_ms
        bars: list[list[float]] = []
        for i in range(25):
            vol = 10_000.0 + (i % 3) * 500.0
            if i == 24 and symbol != "QUIET/USDT":
                vol = 60_000.0
            bars.append([float(start_h + i * hour_ms), 1.4, 1.6, 1.3, 1.5, vol])
        return bars

    def fetch_order_book(self, symbol: str, limit: int = 50) -> dict[str, Any]:
        if symbol == "WIDE/USDT":
            # 1% spread (> 0.15% max_spread_pct)
            return {"bids": [[1.98, 20000.0]], "asks": [[2.00, 20000.0]]}
        if symbol == "SHALLOW/USDT":
            # Tight spread, but only ~600 USDT depth (< 20,000 min_depth_usdt_1pct)
            return {"bids": [[2.999, 100.0]], "asks": [[3.001, 100.0]]}
        return {
            "bids": [[1.4995, 10000.0], [1.490, 5000.0]],
            "asks": [[1.5005, 10000.0], [1.510, 5000.0]],
        }


def test_market_scanner_filters_isolation_snapshots_and_watchlist_transitions(
    tmp_path: Path,
) -> None:
    cfg_path = Path(__file__).resolve().parent.parent / "config.example.yaml"
    config = load_config(cfg_path, env_path=None)

    now_ms = 1_796_550_000_000
    clock = FixedClock(datetime.fromtimestamp(now_ms / 1000.0, tz=UTC))
    fake = _FakeScannerExchange(now_ms)
    client = ExchangeClient("binance", ccxt_exchange=fake, clock=clock)
    db = Database(tmp_path / "bot.db")
    db.init_db()

    scanner = MarketScanner(config, client, db, clock=clock)
    res1 = scanner.scan()

    assert res1.total_spot_pairs == 8
    assert res1.eligible_pairs == 6  # BTCUP and USDC excluded
    assert len(res1.errors) == 1 and res1.errors[0][0] == "ERRORPAIR/USDT"
    assert len(res1.watchlist) == 1
    assert res1.watchlist[0].symbol == "JUP/USDT"
    assert res1.entered == ["JUP/USDT"]
    assert res1.exited == []

    assert res1.rejected["WIDE/USDT"].startswith("wide_spread")
    assert res1.rejected["SHALLOW/USDT"].startswith("shallow_depth")
    assert res1.rejected["NEWCOIN/USDT"].startswith("listing_too_new")
    assert res1.rejected["QUIET/USDT"] == "below_change_and_spike_threshold"

    # All 6 eligible liquid pairs were recorded to snapshots (1 passed, 5 failed)
    collector = SnapshotCollector(db)
    assert res1.snapshots_saved == 6
    assert collector.count_snapshots() == 6

    # Cycle 2: JUP drops out and QUIET spikes into watchlist -> verify enter/exit events
    clock.advance(300.0)
    fake.tickers["JUP/USDT"]["percentage"] = 1.0
    fake.tickers["QUIET/USDT"]["percentage"] = 30.0
    # Make JUP 1h vol flat too
    orig_ohlcv = fake.fetch_ohlcv

    def _cycle2_ohlcv(
        symbol: str, timeframe: str = "15m", since: int | None = None, limit: int | None = None
    ) -> list[list[float]]:
        if symbol == "JUP/USDT" and timeframe == "1h":
            hour_ms = 3_600_000
            start_h = ((now_ms // hour_ms) - 25) * hour_ms
            return [[float(start_h + i * hour_ms), 1.4, 1.5, 1.3, 1.5, 10_000.0] for i in range(25)]
        if symbol == "QUIET/USDT" and timeframe == "1h":
            hour_ms = 3_600_000
            start_h = ((now_ms // hour_ms) - 25) * hour_ms
            bars = [
                [float(start_h + i * hour_ms), 9.9, 10.1, 9.8, 10.0, 10_000.0] for i in range(24)
            ]
            bars.append([float(start_h + 24 * hour_ms), 10.0, 12.0, 9.9, 10.0, 80_000.0])
            return bars
        return orig_ohlcv(symbol, timeframe, since, limit)

    fake.fetch_ohlcv = _cycle2_ohlcv  # type: ignore[method-assign]
    res2 = scanner.scan()

    assert [w.symbol for w in res2.watchlist] == ["QUIET/USDT"]
    assert res2.entered == ["QUIET/USDT"]
    assert res2.exited == ["JUP/USDT"]

    events = scanner.watchlist_manager.get_recent_events(limit=10)
    assert len(events) == 3
    assert (events[2]["symbol"], events[2]["event"]) == ("JUP/USDT", "enter")
    assert {(e["symbol"], e["event"]) for e in events[:2]} == {
        ("QUIET/USDT", "enter"),
        ("JUP/USDT", "exit"),
    }
