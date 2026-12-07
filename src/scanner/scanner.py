"""Spot market scanner: universe filter, liquidity checks, scoring, watchlist, snapshots."""

from __future__ import annotations

import logging
import math
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import pandas as pd

from src.core.clock import Clock, SystemClock
from src.core.config import BotConfig
from src.core.models import MarketInfo, TickerSnapshot
from src.data.cache import OHLCV_COLUMNS
from src.data.snapshot_collector import SnapshotCollector
from src.data.validator import drop_unclosed_candle
from src.exchange.client import ExchangeClient
from src.scanner.filters import (
    compute_anomaly_score,
    compute_listing_age_days,
    compute_orderbook_metrics,
    compute_volume_spike_stats,
    is_excluded_base,
)
from src.scanner.watchlist import WatchlistEntry, WatchlistManager
from src.storage.database import Database

_HALTED_MARKET_STATUSES = frozenset(
    {"halt", "halted", "delisting", "break", "suspended", "inactive"}
)


@dataclass(frozen=True)
class ScanResult:
    """Structured outcome of a single market scan cycle."""

    ts: int
    total_spot_pairs: int
    eligible_pairs: int
    candidates_checked: int
    snapshots_saved: int
    watchlist: list[WatchlistEntry] = field(default_factory=list)
    entered: list[str] = field(default_factory=list)
    exited: list[str] = field(default_factory=list)
    rejected: dict[str, str] = field(default_factory=dict)
    errors: list[tuple[str, str]] = field(default_factory=list)


class MarketScanner:
    """Scans spot markets for volume/price anomalies with liquidity and age safeguards."""

    def __init__(
        self,
        config: BotConfig,
        exchange: ExchangeClient,
        db: Database,
        *,
        clock: Clock | None = None,
        sleep_fn: Callable[[float], None] = time.sleep,
        batch_size: int = 20,
        batch_delay_sec: float = 0.0,
        max_1h_scan_pairs: int = 25,
        logger: logging.Logger | None = None,
    ) -> None:
        self.config = config
        self.exchange = exchange
        self.db = db
        self.clock: Clock = clock if clock is not None else SystemClock()
        self._sleep = sleep_fn
        self.batch_size = max(1, int(batch_size))
        self.batch_delay_sec = max(0.0, float(batch_delay_sec))
        self.max_1h_scan_pairs = max(1, int(max_1h_scan_pairs))
        self._logger = logger or logging.getLogger("trading_bot.scanner")
        self.snapshot_collector = SnapshotCollector(db)
        self.watchlist_manager = WatchlistManager(db, clock=self.clock)
        self._verified_age_cache: dict[str, float] = {}

    @staticmethod
    def _extract_ticker_fields(ticker: dict[str, Any]) -> tuple[float, float, float] | None:
        raw_price = ticker.get("last")
        if raw_price is None:
            raw_price = ticker.get("close")
        raw_qvol = ticker.get("quoteVolume")
        try:
            price = float(raw_price) if raw_price is not None else 0.0
            quote_vol_24h = float(raw_qvol) if raw_qvol is not None else 0.0
        except (TypeError, ValueError):
            return None

        if not (math.isfinite(price) and math.isfinite(quote_vol_24h)) or price <= 0:
            return None

        raw_pct = ticker.get("percentage")
        change_24h: float | None = None
        if raw_pct is not None:
            try:
                pct_val = float(raw_pct)
                if math.isfinite(pct_val):
                    change_24h = pct_val
            except (TypeError, ValueError):
                change_24h = None

        if change_24h is None:
            raw_open = ticker.get("open")
            try:
                open_val = float(raw_open) if raw_open is not None else 0.0
                if math.isfinite(open_val) and open_val > 0:
                    change_24h = ((price - open_val) / open_val) * 100.0
                else:
                    change_24h = 0.0
            except (TypeError, ValueError):
                change_24h = 0.0

        return price, change_24h, quote_vol_24h

    def _get_listing_age_days(self, symbol: str, now_ms: int) -> float:
        min_days = self.config.scanner.min_listing_age_days
        cached = self._verified_age_cache.get(symbol)
        if cached is not None and cached >= min_days:
            return cached
        daily = self.exchange.fetch_ohlcv(symbol, timeframe="1d", limit=min_days + 2)
        age_days = compute_listing_age_days(daily, now_ms)
        if age_days >= min_days:
            self._verified_age_cache[symbol] = age_days
        return age_days

    def _fetch_closed_1h_rows(self, symbol: str, now_ms: int) -> list[list[float | int]]:
        raw = self.exchange.fetch_ohlcv(symbol, timeframe="1h", limit=26)
        if not raw:
            return []
        df = pd.DataFrame(raw, columns=list(OHLCV_COLUMNS))
        closed = drop_unclosed_candle(df, "1h", now_ms)
        return closed.values.tolist()

    def scan(self) -> ScanResult:
        scfg = self.config.scanner
        scan_ts = int(self.clock.now_ts())
        now_ms = self.clock.now_ms()

        spot_markets = self.exchange.get_spot_markets(self.config.quote_asset)
        rejected: dict[str, str] = {}
        eligible: list[MarketInfo] = []

        for mkt in spot_markets:
            if mkt.status in _HALTED_MARKET_STATUSES:
                rejected[mkt.symbol] = f"status:{mkt.status}"
                continue
            excluded, reason = is_excluded_base(
                mkt.base,
                stablecoins=scfg.stablecoins,
                blacklist_patterns=scfg.blacklist_patterns,
                safe_whitelist=scfg.leveraged_safe_whitelist,
            )
            if excluded:
                rejected[mkt.symbol] = reason or "excluded"
                continue
            eligible.append(mkt)

        tickers = self.exchange.fetch_tickers()

        liquid_pairs: list[tuple[str, float, float, float]] = []
        for mkt in eligible:
            ticker = tickers.get(mkt.symbol)
            if not isinstance(ticker, dict):
                rejected[mkt.symbol] = "missing_ticker"
                continue
            parsed = self._extract_ticker_fields(ticker)
            if parsed is None:
                rejected[mkt.symbol] = "invalid_ticker"
                continue
            price, change_24h, quote_vol_24h = parsed
            if quote_vol_24h < scfg.min_quote_volume_24h:
                rejected[mkt.symbol] = "low_quote_volume_24h"
                continue
            liquid_pairs.append((mkt.symbol, price, change_24h, quote_vol_24h))

        if len(liquid_pairs) > self.max_1h_scan_pairs:
            gainers = sorted(
                (p for p in liquid_pairs if p[2] >= scfg.min_change_24h_pct),
                key=lambda p: (-p[2], p[0]),
            )
            others = sorted(
                (p for p in liquid_pairs if p[2] < scfg.min_change_24h_pct),
                key=lambda p: (-p[3], p[0]),
            )
            remaining_slots = max(0, self.max_1h_scan_pairs - len(gainers))
            pairs_to_scan = gainers + others[:remaining_slots]
            for skipped_sym, _px, _chg, _qv in others[remaining_slots:]:
                rejected[skipped_sym] = "below_change_and_spike_threshold"
        else:
            pairs_to_scan = liquid_pairs

        snapshots: list[TickerSnapshot] = []
        passing_entries: list[WatchlistEntry] = []
        errors: list[tuple[str, str]] = []
        candidates_checked = 0

        for idx, (symbol, price, change_24h, quote_vol_24h) in enumerate(pairs_to_scan):
            if idx > 0 and idx % self.batch_size == 0 and self.batch_delay_sec > 0:
                self._sleep(self.batch_delay_sec)

            vol_1h: float | None = None
            spread_pct: float | None = None
            depth_1pct: float | None = None
            passed_filter = False

            try:
                closed_1h = self._fetch_closed_1h_rows(symbol, now_ms)
                vol_1h_val, vol_ratio, vol_zscore = compute_volume_spike_stats(
                    closed_1h, quote_vol_24h
                )
                vol_1h = vol_1h_val

                is_gainer = change_24h >= scfg.min_change_24h_pct
                is_vol_spike = vol_ratio >= scfg.min_vol_spike_x
                if not (is_gainer or is_vol_spike):
                    rejected[symbol] = "below_change_and_spike_threshold"
                else:
                    candidates_checked += 1
                    ob = self.exchange.fetch_order_book(symbol, limit=50)
                    ob_metrics = compute_orderbook_metrics(ob)
                    if ob_metrics is None:
                        rejected[symbol] = "invalid_orderbook"
                    else:
                        spread_pct, depth_1pct, bid_depth, ask_depth = ob_metrics
                        if spread_pct > scfg.max_spread_pct:
                            rejected[symbol] = f"wide_spread:{spread_pct:.4f}%"
                        elif bid_depth <= 0 or ask_depth <= 0:
                            rejected[symbol] = "one_sided_orderbook"
                        elif depth_1pct < scfg.min_depth_usdt_1pct:
                            rejected[symbol] = f"shallow_depth:{depth_1pct:.1f}"
                        else:
                            age_days = self._get_listing_age_days(symbol, now_ms)
                            if age_days < scfg.min_listing_age_days:
                                rejected[symbol] = f"listing_too_new:{age_days:.0f}d"
                            else:
                                score = compute_anomaly_score(
                                    vol_zscore=vol_zscore,
                                    change_24h_pct=change_24h,
                                    vol_ratio=vol_ratio,
                                    min_change_24h_pct=scfg.min_change_24h_pct,
                                    min_vol_spike_x=scfg.min_vol_spike_x,
                                )
                                reason_text = (
                                    f"chg24h={change_24h:+.2f}%, vol1h_ratio={vol_ratio:.2f}x, "
                                    f"z={vol_zscore:.2f}, spread={spread_pct:.3f}%, "
                                    f"depth1%={depth_1pct:.0f}"
                                )
                                self._logger.info(
                                    "Kandidat %s skor=%.4f (%s)", symbol, score, reason_text
                                )
                                passing_entries.append(
                                    WatchlistEntry(
                                        symbol=symbol,
                                        score=score,
                                        price=price,
                                        change_24h_pct=change_24h,
                                        quote_vol_24h=quote_vol_24h,
                                        vol_1h=vol_1h_val,
                                        vol_ratio=vol_ratio,
                                        vol_zscore=vol_zscore,
                                        spread_pct=spread_pct,
                                        depth_1pct_usdt=depth_1pct,
                                        listing_age_days=age_days,
                                        reason=reason_text,
                                    )
                                )
                                passed_filter = True
            except Exception as exc:
                self._logger.warning("Scan pair '%s' gagal (diisolasi): %s", symbol, exc)
                errors.append((symbol, str(exc)))
                rejected[symbol] = f"error:{exc}"

            snapshots.append(
                TickerSnapshot(
                    ts=scan_ts,
                    symbol=symbol,
                    price=price,
                    change_24h=change_24h,
                    vol_24h=quote_vol_24h,
                    vol_1h=vol_1h,
                    spread=spread_pct,
                    depth_1pct=depth_1pct,
                    passed_filter=passed_filter,
                )
            )

        snapshots_saved = self.snapshot_collector.save_snapshots(snapshots)

        ranked = sorted(passing_entries, key=lambda e: (-e.score, e.symbol))
        top_watchlist = ranked[: scfg.watchlist_size]
        transitions = self.watchlist_manager.update(top_watchlist, ts=scan_ts)

        return ScanResult(
            ts=scan_ts,
            total_spot_pairs=len(spot_markets),
            eligible_pairs=len(eligible),
            candidates_checked=candidates_checked,
            snapshots_saved=snapshots_saved,
            watchlist=top_watchlist,
            entered=transitions["entered"],
            exited=transitions["exited"],
            rejected=rejected,
            errors=errors,
        )
