"""Tests for UTC clock, timezone trading day boundaries, sleep jumps, and drift checks."""

from __future__ import annotations

from datetime import UTC, datetime

import pytest

from src.core.clock import (
    FixedClock,
    check_exchange_time_drift,
    detect_clock_jump,
    parse_timeframe_seconds,
)


def test_fixed_clock_trading_day_boundary() -> None:
    # 2026-12-06 18:30 UTC is already 2026-12-07 01:30 in Asia/Jakarta (UTC+7).
    dt = datetime(2026, 12, 6, 18, 30, tzinfo=UTC)
    clock = FixedClock(dt, initial_monotonic=100.0)

    assert clock.trading_day_key("UTC") == "2026-12-06"
    assert clock.trading_day_key("Asia/Jakarta") == "2026-12-07"

    clock.advance(3600.0)
    assert clock.now_utc() == datetime(2026, 12, 6, 19, 30, tzinfo=UTC)
    assert clock.monotonic() == 3700.0


def test_detect_clock_jump_sleep_and_normal() -> None:
    # Normal step: wall and monotonic advance equally.
    assert detect_clock_jump(1000.0, 50.0, 1060.0, 110.0, threshold_sec=5.0) is None

    # Laptop slept for 1800s: wall jumped +1805s while monotonic only advanced +5s.
    jump = detect_clock_jump(1000.0, 50.0, 2805.0, 55.0, threshold_sec=5.0)
    assert jump == pytest.approx(1800.0)


def test_check_exchange_time_drift() -> None:
    drift, warn = check_exchange_time_drift(1_700_000_000_500, local_ms=1_700_000_000_000)
    assert drift == pytest.approx(0.5)
    assert warn is False

    drift_bad, warn_bad = check_exchange_time_drift(1_700_000_002_500, local_ms=1_700_000_000_000)
    assert drift_bad == pytest.approx(2.5)
    assert warn_bad is True


def test_parse_timeframe_seconds() -> None:
    assert parse_timeframe_seconds("1m") == 60
    assert parse_timeframe_seconds("15m") == 900
    assert parse_timeframe_seconds("1h") == 3600
    assert parse_timeframe_seconds("1d") == 86400

    with pytest.raises(ValueError):
        parse_timeframe_seconds("invalid")
    with pytest.raises(ValueError):
        parse_timeframe_seconds("0m")
