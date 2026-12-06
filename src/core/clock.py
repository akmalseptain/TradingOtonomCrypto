"""UTC clock abstraction, timezone helpers, sleep/jump detection, and timeframes."""

from __future__ import annotations

import re
import time
from datetime import UTC, datetime
from typing import Protocol
from zoneinfo import ZoneInfo

_TF_PATTERN = re.compile(r"^(\d+)([smhdw])$")
_TF_MULTIPLIERS = {
    "s": 1,
    "m": 60,
    "h": 3600,
    "d": 86_400,
    "w": 604_800,
}


class Clock(Protocol):
    """Time source protocol allowing deterministic clock injection in tests."""

    def now_utc(self) -> datetime: ...

    def now_ts(self) -> float: ...

    def now_ms(self) -> int: ...

    def monotonic(self) -> float: ...

    def now_local(self, tz_name: str) -> datetime: ...

    def trading_day_key(self, tz_name: str, dt_utc: datetime | None = None) -> str: ...


class SystemClock:
    """Production wall-clock and monotonic clock backed by UTC."""

    def now_utc(self) -> datetime:
        return datetime.now(UTC)

    def now_ts(self) -> float:
        return self.now_utc().timestamp()

    def now_ms(self) -> int:
        return int(self.now_ts() * 1000)

    def monotonic(self) -> float:
        return time.monotonic()

    def now_local(self, tz_name: str) -> datetime:
        return self.now_utc().astimezone(ZoneInfo(tz_name))

    def trading_day_key(self, tz_name: str, dt_utc: datetime | None = None) -> str:
        ref = dt_utc if dt_utc is not None else self.now_utc()
        if ref.tzinfo is None:
            ref = ref.replace(tzinfo=UTC)
        return ref.astimezone(ZoneInfo(tz_name)).strftime("%Y-%m-%d")


class FixedClock:
    """Deterministic controllable clock for unit and replay tests."""

    def __init__(self, initial_utc: datetime, initial_monotonic: float = 0.0) -> None:
        if initial_utc.tzinfo is None:
            initial_utc = initial_utc.replace(tzinfo=UTC)
        self._now = initial_utc.astimezone(UTC)
        self._mono = float(initial_monotonic)

    def advance(self, seconds: float, *, mono_seconds: float | None = None) -> None:
        from datetime import timedelta

        self._now = self._now + timedelta(seconds=seconds)
        self._mono += seconds if mono_seconds is None else mono_seconds

    def set_time(self, dt_utc: datetime, mono: float | None = None) -> None:
        if dt_utc.tzinfo is None:
            dt_utc = dt_utc.replace(tzinfo=UTC)
        self._now = dt_utc.astimezone(UTC)
        if mono is not None:
            self._mono = float(mono)

    def now_utc(self) -> datetime:
        return self._now

    def now_ts(self) -> float:
        return self._now.timestamp()

    def now_ms(self) -> int:
        return int(self.now_ts() * 1000)

    def monotonic(self) -> float:
        return self._mono

    def now_local(self, tz_name: str) -> datetime:
        return self._now.astimezone(ZoneInfo(tz_name))

    def trading_day_key(self, tz_name: str, dt_utc: datetime | None = None) -> str:
        ref = dt_utc if dt_utc is not None else self._now
        if ref.tzinfo is None:
            ref = ref.replace(tzinfo=UTC)
        return ref.astimezone(ZoneInfo(tz_name)).strftime("%Y-%m-%d")


def now_utc() -> datetime:
    """Return current timezone-aware UTC datetime."""
    return datetime.now(UTC)


def now_ts() -> float:
    """Return current Unix timestamp in seconds (UTC)."""
    return now_utc().timestamp()


def now_ms() -> int:
    """Return current Unix timestamp in milliseconds (UTC)."""
    return int(now_ts() * 1000)


def now_local(tz_name: str) -> datetime:
    """Convert current UTC time into the configured IANA timezone."""
    return now_utc().astimezone(ZoneInfo(tz_name))


def trading_day_key(tz_name: str, dt_utc: datetime | None = None) -> str:
    """Return YYYY-MM-DD key in the configured timezone for daily loss resets."""
    ref = dt_utc if dt_utc is not None else now_utc()
    if ref.tzinfo is None:
        ref = ref.replace(tzinfo=UTC)
    return ref.astimezone(ZoneInfo(tz_name)).strftime("%Y-%m-%d")


def detect_clock_jump(
    prev_wall: float,
    prev_mono: float,
    curr_wall: float,
    curr_mono: float,
    threshold_sec: float = 5.0,
) -> float | None:
    """Detect laptop sleep/suspend or NTP jump by comparing wall vs monotonic deltas.

    On Linux, CLOCK_MONOTONIC pauses while the laptop sleeps, whereas wall time advances.
    Returns the estimated jump magnitude in seconds if above threshold, else None.
    """
    wall_delta = curr_wall - prev_wall
    mono_delta = curr_mono - prev_mono
    jump = wall_delta - mono_delta
    if abs(jump) >= threshold_sec:
        return jump
    return None


def check_exchange_time_drift(
    exchange_ms: int,
    local_ms: int | None = None,
    warn_threshold_sec: float = 1.0,
) -> tuple[float, bool]:
    """Compare exchange server time against local UTC time.

    Returns (signed_drift_seconds, exceeds_threshold).
    """
    ref_ms = now_ms() if local_ms is None else local_ms
    drift_sec = (exchange_ms - ref_ms) / 1000.0
    return drift_sec, abs(drift_sec) > warn_threshold_sec


def parse_timeframe_seconds(timeframe: str) -> int:
    """Convert timeframe string such as '15m' or '1h' into seconds."""
    match = _TF_PATTERN.match(timeframe.strip())
    if not match:
        raise ValueError(f"Format timeframe tidak valid: '{timeframe}'")
    amount = int(match.group(1))
    unit = match.group(2)
    if amount <= 0:
        raise ValueError(f"Nilai timeframe harus positif: '{timeframe}'")
    return amount * _TF_MULTIPLIERS[unit]
