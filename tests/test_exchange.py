"""Offline unit tests for ExchangeClient: connectivity, retry, circuit breaker, precision."""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any

import ccxt
import pytest

from src.core.clock import FixedClock
from src.core.errors import (
    ExchangeCircuitOpenError,
    ExchangeConnectivityError,
    ExchangeError,
    ExchangeRateLimitError,
)
from src.exchange.client import ExchangeClient


class FakeCcxtExchange:
    def __init__(self, *, precision_mode: int = 2) -> None:
        self.precisionMode = precision_mode
        self.has: dict[str, bool] = {
            "fetchTickers": True,
            "fetchOHLCV": True,
            "fetchOrderBook": True,
            "fetchTime": True,
        }
        self.markets: dict[str, dict[str, Any]] = {
            "BTC/USDT": {
                "symbol": "BTC/USDT",
                "base": "BTC",
                "quote": "USDT",
                "spot": True,
                "active": True,
                "precision": {
                    "price": 2 if precision_mode == 2 else 0.01,
                    "amount": 5 if precision_mode == 2 else 1e-5,
                },
                "limits": {"amount": {"min": 0.0001, "max": 1000.0}, "cost": {"min": 10.0}},
                "info": {"status": "TRADING"},
            },
            "ETH/BTC": {
                "symbol": "ETH/BTC",
                "base": "ETH",
                "quote": "BTC",
                "spot": True,
                "active": True,
                "precision": {"price": 5, "amount": 4},
                "limits": {"amount": {"min": 0.001}, "cost": {"min": 0.0001}},
            },
            "OLD/USDT": {
                "symbol": "OLD/USDT",
                "base": "OLD",
                "quote": "USDT",
                "spot": True,
                "active": False,
                "precision": {"price": 4, "amount": 1},
                "limits": {"amount": {"min": 1.0}, "cost": {"min": 5.0}},
            },
        }
        self.load_markets_calls = 0
        self.server_time_ms = 1_796_550_000_000
        self.ohlcv_side_effects: list[Any] = []

    def load_markets(self, reload: bool = False) -> dict[str, dict[str, Any]]:
        self.load_markets_calls += 1
        return self.markets

    def fetch_time(self) -> int:
        return self.server_time_ms

    def fetch_tickers(self, symbols: list[str] | None = None) -> dict[str, Any]:
        return {"BTC/USDT": {"symbol": "BTC/USDT", "last": 90000.0}}

    def fetch_ohlcv(
        self,
        symbol: str,
        timeframe: str = "15m",
        since: int | None = None,
        limit: int | None = None,
    ) -> list[list[float]]:
        if self.ohlcv_side_effects:
            nxt = self.ohlcv_side_effects.pop(0)
            if isinstance(nxt, Exception):
                raise nxt
            return nxt
        return [[1_796_550_000_000, 100.0, 105.0, 99.0, 103.0, 5000.0]]

    def fetch_order_book(self, symbol: str, limit: int = 50) -> dict[str, Any]:
        return {"bids": [[99.9, 10.0]], "asks": [[100.1, 10.0]]}


def test_check_connectivity_and_drift_warning() -> None:
    fake = FakeCcxtExchange()
    clock = FixedClock(datetime.fromtimestamp(1_796_550_000, tz=UTC))
    fake.server_time_ms = 1_796_550_002_500  # +2.5s drift

    client = ExchangeClient("binance", ccxt_exchange=fake, clock=clock)
    info = client.check_connectivity()

    assert info["exchange_id"] == "binance"
    assert info["markets_count"] == 3
    assert info["time_drift_warning"] is True
    assert info["time_drift_sec"] == pytest.approx(2.5)


def test_connectivity_geoblock_gives_clear_suggestion() -> None:
    fake = FakeCcxtExchange()

    def _raise_451(reload: bool = False) -> dict[str, Any]:
        raise ccxt.ExchangeNotAvailable(
            "binance 451 Service unavailable from a restricted location"
        )

    fake.load_markets = _raise_451  # type: ignore[method-assign]
    client = ExchangeClient("binance", ccxt_exchange=fake, max_retries=0)

    with pytest.raises(ExchangeConnectivityError) as exc_info:
        client.check_connectivity()

    msg = str(exc_info.value)
    assert "451" in msg
    assert "Ganti exchange_id" in msg
    assert "okx" in msg


def test_geoblock_451_fast_fails_without_retry() -> None:
    fake = FakeCcxtExchange()
    attempts = 0
    sleeps: list[float] = []

    def _raise_451(reload: bool = False) -> dict[str, Any]:
        nonlocal attempts
        attempts += 1
        raise ccxt.ExchangeNotAvailable(
            "binance 451 Service unavailable from a restricted location"
        )

    fake.load_markets = _raise_451  # type: ignore[method-assign]
    client = ExchangeClient(
        "binance",
        ccxt_exchange=fake,
        max_retries=3,
        sleep_fn=sleeps.append,
    )

    with pytest.raises(ExchangeConnectivityError, match="451"):
        client.check_connectivity()

    assert attempts == 1
    assert sleeps == []


def test_missing_capability_rejected() -> None:
    fake = FakeCcxtExchange()
    fake.has["fetchTickers"] = False
    client = ExchangeClient("customex", ccxt_exchange=fake)

    with pytest.raises(ExchangeConnectivityError, match="fetchTickers"):
        client.check_connectivity()


def test_retry_exponential_backoff_and_fail_fast() -> None:
    fake = FakeCcxtExchange()
    fake.ohlcv_side_effects = [
        ccxt.RateLimitExceeded("429 too many requests"),
        ccxt.NetworkError("temporary drop"),
        [[1_796_550_000_000, 1.0, 2.0, 0.9, 1.5, 100.0]],
    ]
    sleeps: list[float] = []
    client = ExchangeClient(
        "binance",
        ccxt_exchange=fake,
        max_retries=3,
        base_backoff_sec=0.5,
        sleep_fn=sleeps.append,
    )

    candles = client.fetch_ohlcv("BTC/USDT", "15m")
    assert len(candles) == 1
    assert sleeps == [0.5, 1.0]

    # Exhaust retries -> ExchangeRateLimitError
    fake.ohlcv_side_effects = [
        ccxt.RateLimitExceeded("429"),
        ccxt.RateLimitExceeded("429"),
    ]
    client_short = ExchangeClient(
        "binance", ccxt_exchange=fake, max_retries=1, base_backoff_sec=0.1, sleep_fn=lambda _: None
    )
    with pytest.raises(ExchangeRateLimitError):
        client_short.fetch_ohlcv("BTC/USDT", "15m")

    # AuthenticationError fails immediately without retry
    sleeps.clear()
    fake.ohlcv_side_effects = [ccxt.AuthenticationError("invalid key")]
    with pytest.raises(ExchangeError, match="non-retryable"):
        client.fetch_ohlcv("BTC/USDT", "15m")
    assert sleeps == []


def test_circuit_breaker_opens_and_recovers() -> None:
    fake = FakeCcxtExchange()
    clock = FixedClock(datetime(2026, 12, 6, 12, 0, tzinfo=UTC), initial_monotonic=10.0)
    fake.ohlcv_side_effects = [
        ccxt.NetworkError("err1"),
        ccxt.NetworkError("err2"),
        ccxt.NetworkError("err3"),
        [[1_796_550_000_000, 1.0, 2.0, 0.9, 1.5, 100.0]],
    ]
    client = ExchangeClient(
        "binance",
        ccxt_exchange=fake,
        max_retries=0,
        circuit_breaker_threshold=3,
        circuit_breaker_cooldown_sec=60.0,
        clock=clock,
        sleep_fn=lambda _: None,
    )

    for _ in range(3):
        with pytest.raises(ExchangeError):
            client.fetch_ohlcv("BTC/USDT", "15m")

    assert client.circuit_open is True
    with pytest.raises(ExchangeCircuitOpenError):
        client.fetch_ohlcv("BTC/USDT", "15m")

    # Advance past cooldown and verify automatic recovery
    clock.advance(61.0)
    assert client.circuit_open is False
    candles = client.fetch_ohlcv("BTC/USDT", "15m")
    assert len(candles) == 1


def test_markets_cache_ttl_and_spot_filtering() -> None:
    fake = FakeCcxtExchange()
    clock = FixedClock(datetime(2026, 12, 6, 12, 0, tzinfo=UTC), initial_monotonic=0.0)
    client = ExchangeClient("binance", ccxt_exchange=fake, markets_cache_ttl_sec=60.0, clock=clock)

    spot_usdt = client.get_spot_markets("USDT")
    assert [m.symbol for m in spot_usdt] == ["BTC/USDT"]
    assert fake.load_markets_calls == 1

    # Still within TTL -> uses cache
    clock.advance(30.0)
    _ = client.get_market_info("BTC/USDT")
    assert fake.load_markets_calls == 1

    # Expired TTL -> refreshes
    clock.advance(40.0)
    _ = client.get_market_info("BTC/USDT")
    assert fake.load_markets_calls == 2


@pytest.mark.parametrize("precision_mode", [2, 4])
def test_precision_rounding_and_min_notional(precision_mode: int) -> None:
    fake = FakeCcxtExchange(precision_mode=precision_mode)
    client = ExchangeClient("binance", ccxt_exchange=fake)

    assert client.round_price("BTC/USDT", 91234.567) == pytest.approx(91234.57)
    assert client.round_price("BTC/USDT", 91234.567, round_down=True) == pytest.approx(91234.56)
    # Quantity floors cleanly to 5 decimals (step 0.00001)
    assert client.round_amount("BTC/USDT", 0.123459) == pytest.approx(0.12345)
    # Below min_qty (0.0001) returns 0.0
    assert client.round_amount("BTC/USDT", 0.00005) == 0.0

    # min_notional is 10.0 USDT
    assert client.check_min_notional("BTC/USDT", 100.0, 0.09) is False
    assert client.check_min_notional("BTC/USDT", 100.0, 0.10) is True


def test_kucoin_orderbook_limit_clamped() -> None:
    calls: list[tuple[str, int]] = []

    class _OrderBookSpy(FakeCcxtExchange):
        def fetch_order_book(self, symbol: str, limit: int = 50) -> dict[str, Any]:
            calls.append((symbol, limit))
            return {"bids": [], "asks": []}

    kucoin_client = ExchangeClient("kucoin", ccxt_exchange=_OrderBookSpy())
    kucoin_client.fetch_order_book("PEPE/USDT", limit=50)
    kucoin_client.fetch_order_book("PEPE/USDT", limit=20)

    binance_client = ExchangeClient("binance", ccxt_exchange=_OrderBookSpy())
    binance_client.fetch_order_book("PEPE/USDT", limit=50)

    assert calls == [
        ("PEPE/USDT", 100),
        ("PEPE/USDT", 20),
        ("PEPE/USDT", 50),
    ]
