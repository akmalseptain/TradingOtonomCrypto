"""Pure scanner filters, orderbook metrics, volume spike stats, and anomaly scoring."""

from __future__ import annotations

import math
import re
from collections.abc import Iterable, Sequence
from typing import Any

_LEVERAGED_SUFFIX_RE = re.compile(r"^[A-Z0-9]+(?:2L|2S|3L|3S|5L|5S)$")


def is_excluded_base(
    base: str,
    *,
    stablecoins: Iterable[str],
    blacklist_patterns: Iterable[str],
    safe_whitelist: Iterable[str] = (),
) -> tuple[bool, str | None]:
    """Filter out stablecoins and leveraged tokens without false-positives on JUP/SUPER."""
    base_up = base.strip().upper()
    if not base_up:
        return True, "empty_base"

    stable_set = {s.strip().upper() for s in stablecoins if s.strip()}
    if base_up in stable_set:
        return True, "stablecoin"

    safe_set = {s.strip().upper() for s in safe_whitelist if s.strip()}
    if base_up in safe_set:
        return False, None

    if _LEVERAGED_SUFFIX_RE.match(base_up):
        return True, "leveraged_token"

    for pat in blacklist_patterns:
        pat_up = pat.strip().upper()
        if not pat_up:
            continue
        if base_up == pat_up or (len(base_up) > len(pat_up) and base_up.endswith(pat_up)):
            return True, f"blacklist:{pat_up}"

    return False, None


def compute_orderbook_metrics(
    orderbook: dict[str, Any],
) -> tuple[float, float, float, float] | None:
    """Compute (spread_pct, total_depth_1pct, bid_depth_1pct, ask_depth_1pct) in quote currency."""
    bids = orderbook.get("bids") or []
    asks = orderbook.get("asks") or []
    if not bids or not asks:
        return None

    try:
        best_bid = float(bids[0][0])
        best_bid_qty = float(bids[0][1])
        best_ask = float(asks[0][0])
        best_ask_qty = float(asks[0][1])
    except (TypeError, ValueError, IndexError):
        return None

    if (
        not all(math.isfinite(x) for x in (best_bid, best_bid_qty, best_ask, best_ask_qty))
        or best_bid <= 0
        or best_ask < best_bid
        or best_bid_qty <= 0
        or best_ask_qty <= 0
    ):
        return None

    spread_pct = ((best_ask - best_bid) / best_ask) * 100.0
    mid = (best_bid + best_ask) / 2.0
    lower_bound = mid * 0.99
    upper_bound = mid * 1.01

    bid_depth = 0.0
    for level in bids:
        try:
            price = float(level[0])
            qty = float(level[1])
        except (TypeError, ValueError, IndexError):
            continue
        if (
            math.isfinite(price)
            and math.isfinite(qty)
            and price >= lower_bound
            and price > 0
            and qty > 0
        ):
            bid_depth += price * qty

    ask_depth = 0.0
    for level in asks:
        try:
            price = float(level[0])
            qty = float(level[1])
        except (TypeError, ValueError, IndexError):
            continue
        if (
            math.isfinite(price)
            and math.isfinite(qty)
            and price <= upper_bound
            and price > 0
            and qty > 0
        ):
            ask_depth += price * qty

    return spread_pct, bid_depth + ask_depth, bid_depth, ask_depth


def compute_volume_spike_stats(
    closed_1h_ohlcv: Sequence[Sequence[float | int]],
    quote_vol_24h: float,
) -> tuple[float, float, float]:
    """Compute (vol_1h_quote, vol_ratio, vol_zscore) from closed 1h candles using prior baseline."""
    quote_vols: list[float] = []
    for row in closed_1h_ohlcv:
        if len(row) < 6:
            continue
        try:
            close_p = float(row[4])
            base_vol = float(row[5])
        except (TypeError, ValueError):
            continue
        if math.isfinite(close_p) and math.isfinite(base_vol) and close_p > 0 and base_vol >= 0:
            quote_vols.append(close_p * base_vol)

    if not quote_vols:
        return 0.0, 0.0, 0.0

    vol_1h = quote_vols[-1]
    prior = quote_vols[-25:-1]

    if len(prior) >= 4:
        avg_hourly = sum(prior) / len(prior)
    else:
        avg_hourly = quote_vol_24h / 24.0 if quote_vol_24h > 0 else 0.0

    if avg_hourly <= 0 and quote_vol_24h > 0:
        avg_hourly = quote_vol_24h / 24.0

    vol_ratio = (vol_1h / avg_hourly) if avg_hourly > 0 else 0.0

    vol_zscore = 0.0
    if len(prior) >= 5:
        mean_prior = sum(prior) / len(prior)
        variance = sum((v - mean_prior) ** 2 for v in prior) / (len(prior) - 1)
        std_prior = math.sqrt(variance)
        if std_prior > 0:
            vol_zscore = (vol_1h - mean_prior) / std_prior

    return vol_1h, vol_ratio, vol_zscore


def compute_anomaly_score(
    *,
    vol_zscore: float,
    change_24h_pct: float,
    vol_ratio: float,
    min_change_24h_pct: float,
    min_vol_spike_x: float,
) -> float:
    """Compute weighted anomaly score combining z-score, 24h change, and 1h volume ratio."""
    z_component = 0.40 * max(0.0, vol_zscore)
    chg_component = 0.35 * (max(0.0, change_24h_pct) / max(min_change_24h_pct, 1.0))
    ratio_component = 0.25 * (max(0.0, vol_ratio) / max(min_vol_spike_x, 1.0))
    return round(z_component + chg_component + ratio_component, 4)


def compute_listing_age_days(
    daily_ohlcv: Sequence[Sequence[float | int]],
    now_ms: int,
) -> float:
    """Count closed 1d candles strictly completed before now_ms."""
    day_ms = 86_400_000
    closed = [row for row in daily_ohlcv if len(row) >= 1 and int(row[0]) + day_ms <= now_ms]
    return float(len(closed))
