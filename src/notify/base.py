"""Notifier interface, urgency mapping, and signal notification formatting."""

from __future__ import annotations

from abc import ABC, abstractmethod
from datetime import UTC, datetime
from zoneinfo import ZoneInfo

from src.core.models import NotificationType, Signal

_CRITICAL_TYPES = frozenset(
    {
        NotificationType.HALTED,
        NotificationType.EMERGENCY_EXIT,
        NotificationType.ERROR,
        NotificationType.DATA_STALE,
    }
)
_LOW_TYPES = frozenset({NotificationType.WATCHLIST_ADD, NotificationType.INFO})


def urgency_for_event(event_type: NotificationType) -> str:
    if event_type in _CRITICAL_TYPES:
        return "critical"
    if event_type in _LOW_TYPES:
        return "low"
    return "normal"


def format_signal_notification(signal: Signal, tz_name: str) -> tuple[str, str]:
    """Build concise desktop/log notification text for an entry signal."""
    dt_local = datetime.fromtimestamp(signal.ts, tz=UTC).astimezone(ZoneInfo(tz_name))
    time_str = dt_local.strftime("%Y-%m-%d %H:%M %Z")

    reason = signal.reason or {}
    pb = reason.get("pullback_pct")
    vol_ratio = reason.get("vol_dry_ratio")
    dist_trend = reason.get("dist_to_trend_pct")
    scanner_score = reason.get("scanner_score")
    don_hi = reason.get("donchian_high")
    don_exit = reason.get("donchian_exit_len")
    sl_dist = reason.get("sl_dist_pct")
    btc_regime = reason.get("btc_regime")

    parts: list[str] = []
    if pb is not None:
        parts.append(f"pullback {pb:.1f}%")
    if vol_ratio is not None:
        parts.append(f"vol dry {vol_ratio:.2f}x")
    if dist_trend is not None:
        parts.append(f"jarak tren +{dist_trend:.2f}%")
    if don_hi is not None:
        parts.append(f"breakout > {float(don_hi):.6g}")
    if don_exit:
        parts.append(f"exit Donchian{int(don_exit)}")
    if sl_dist is not None:
        parts.append(f"SL {float(sl_dist):.2f}%")
    if btc_regime:
        parts.append(f"BTC {btc_regime}")
    if scanner_score is not None:
        parts.append(f"skor {scanner_score:.2f}")
    reason_summary = ", ".join(parts) if parts else "setup strategi terkonfirmasi"

    strat_label = signal.strategy_id or str(reason.get("strategy") or "three_phase")
    title = f"SINYAL [{strat_label}]: {signal.symbol}"
    body = (
        f"Strategi: {strat_label} | Pair: {signal.symbol} | Waktu: {time_str}\n"
        f"Entry: {signal.entry:.6g} | SL: {signal.stop:.6g} | TP1: {signal.tp1:.6g} "
        f"(Trail {signal.trailing_pct:.1f}%)\n"
        f"R/R: {signal.rr:.2f} | Ukuran saran: {signal.suggested_size:.6g}\n"
        f"Alasan: {reason_summary}"
    )
    return title, body


class Notifier(ABC):
    """Abstract destination for bot alerts."""

    @abstractmethod
    def send(
        self,
        event_type: NotificationType,
        title: str,
        body: str,
        *,
        urgency: str = "normal",
    ) -> bool:
        """Deliver notification; must never crash caller on delivery errors."""
