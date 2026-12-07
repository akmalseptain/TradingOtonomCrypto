"""Synchronous ccxt exchange wrapper with retry, circuit breaker, market info, and precision."""

from __future__ import annotations

import logging
import math
import time
from collections.abc import Callable
from decimal import ROUND_DOWN, ROUND_HALF_UP, Decimal
from typing import Any

import ccxt

from src.core.clock import Clock, SystemClock, check_exchange_time_drift
from src.core.errors import (
    ExchangeCircuitOpenError,
    ExchangeConnectivityError,
    ExchangeError,
    ExchangeRateLimitError,
)
from src.core.models import MarketInfo

_DECIMAL_PLACES = int(getattr(ccxt, "DECIMAL_PLACES", 2))
_SIGNIFICANT_DIGITS = int(getattr(ccxt, "SIGNIFICANT_DIGITS", 3))
_TICK_SIZE = int(getattr(ccxt, "TICK_SIZE", 4))

_REQUIRED_PUBLIC_CAPABILITIES = ("fetchTickers", "fetchOHLCV", "fetchOrderBook")
_ALTERNATIVE_EXCHANGES = ("okx", "bybit", "kucoin", "gate", "kraken")


class ExchangeClient:
    """Thread-safe synchronous ccxt client for spot market data and precision helpers."""

    def __init__(
        self,
        exchange_id: str = "binance",
        *,
        credentials: dict[str, str] | None = None,
        use_testnet: bool = False,
        timeout_ms: int = 15_000,
        max_retries: int = 3,
        base_backoff_sec: float = 1.0,
        markets_cache_ttl_sec: float = 3600.0,
        circuit_breaker_threshold: int = 5,
        circuit_breaker_cooldown_sec: float = 60.0,
        clock: Clock | None = None,
        sleep_fn: Callable[[float], None] = time.sleep,
        ccxt_exchange: Any = None,
        logger: logging.Logger | None = None,
    ) -> None:
        self.exchange_id = exchange_id.strip().lower()
        self.use_testnet = use_testnet
        self.max_retries = max_retries
        self.base_backoff_sec = base_backoff_sec
        self.markets_cache_ttl_sec = markets_cache_ttl_sec
        self.circuit_breaker_threshold = circuit_breaker_threshold
        self.circuit_breaker_cooldown_sec = circuit_breaker_cooldown_sec
        self.clock: Clock = clock if clock is not None else SystemClock()
        self._sleep = sleep_fn
        self._logger = logger or logging.getLogger("trading_bot.exchange")

        self._markets_cache: dict[str, dict[str, Any]] = {}
        self._markets_loaded_mono: float | None = None
        self._consecutive_failures = 0
        self._circuit_open_until_mono: float | None = None

        if ccxt_exchange is not None:
            self._exchange = ccxt_exchange
        else:
            self._exchange = self._build_ccxt_exchange(
                exchange_id=self.exchange_id,
                credentials=credentials or {},
                timeout_ms=timeout_ms,
                use_testnet=use_testnet,
            )

    @staticmethod
    def _build_ccxt_exchange(
        *,
        exchange_id: str,
        credentials: dict[str, str],
        timeout_ms: int,
        use_testnet: bool,
    ) -> Any:
        if not hasattr(ccxt, exchange_id):
            raise ExchangeError(f"Exchange '{exchange_id}' tidak didukung oleh ccxt.")
        exchange_cls = getattr(ccxt, exchange_id)
        params: dict[str, Any] = {
            "enableRateLimit": True,
            "timeout": timeout_ms,
            "options": {"defaultType": "spot"},
        }
        if credentials.get("apiKey"):
            params["apiKey"] = credentials["apiKey"]
        if credentials.get("secret"):
            params["secret"] = credentials["secret"]
        if credentials.get("password"):
            params["password"] = credentials["password"]

        instance = exchange_cls(params)
        if use_testnet and hasattr(instance, "set_sandbox_mode"):
            instance.set_sandbox_mode(True)
        return instance

    @property
    def circuit_open(self) -> bool:
        if self._circuit_open_until_mono is None:
            return False
        if self.clock.monotonic() >= self._circuit_open_until_mono:
            self._circuit_open_until_mono = None
            self._consecutive_failures = 0
            return False
        return True

    def _record_success(self) -> None:
        self._consecutive_failures = 0
        self._circuit_open_until_mono = None

    def _record_failure(self) -> None:
        self._consecutive_failures += 1
        if self._consecutive_failures >= self.circuit_breaker_threshold:
            self._circuit_open_until_mono = (
                self.clock.monotonic() + self.circuit_breaker_cooldown_sec
            )
            self._logger.error(
                "Circuit breaker '%s' TERBUKA %.0fs setelah %d error beruntun.",
                self.exchange_id,
                self.circuit_breaker_cooldown_sec,
                self._consecutive_failures,
            )

    def _call_with_retry(
        self, op_name: str, fn: Callable[..., Any], *args: Any, **kwargs: Any
    ) -> Any:
        if self.circuit_open:
            remaining = max(0.0, (self._circuit_open_until_mono or 0.0) - self.clock.monotonic())
            raise ExchangeCircuitOpenError(
                f"Circuit breaker exchange '{self.exchange_id}' aktif (sisa {remaining:.1f}s)."
            )

        last_exc: Exception | None = None
        for attempt in range(self.max_retries + 1):
            try:
                result = fn(*args, **kwargs)
                self._record_success()
                return result
            except (
                ccxt.RateLimitExceeded,
                ccxt.DDoSProtection,
                ccxt.RequestTimeout,
                ccxt.ExchangeNotAvailable,
                ccxt.NetworkError,
                TimeoutError,
                ConnectionError,
            ) as exc:
                msg_lower = str(exc).lower()
                if any(
                    marker in msg_lower for marker in ("451", "restricted location", "eligibility")
                ):
                    raise ExchangeError(
                        f"Akses geo-blocked pada {op_name} ({self.exchange_id}): {exc}"
                    ) from exc

                last_exc = exc
                self._record_failure()
                if attempt < self.max_retries and not self.circuit_open:
                    delay = self.base_backoff_sec * (2**attempt)
                    self._logger.warning(
                        "Retry %s (%d/%d) pada '%s' setelah error: %s (tunggu %.1fs)",
                        op_name,
                        attempt + 1,
                        self.max_retries,
                        self.exchange_id,
                        exc,
                        delay,
                    )
                    self._sleep(delay)
                    continue
                if isinstance(exc, (ccxt.RateLimitExceeded, ccxt.DDoSProtection)):
                    raise ExchangeRateLimitError(
                        f"Rate limit/DDoS protection pada {op_name} ({self.exchange_id}): {exc}"
                    ) from exc
                raise ExchangeError(
                    f"Gagal {op_name} pada {self.exchange_id} "
                    f"setelah {attempt + 1} percobaan: {exc}"
                ) from exc
            except (
                ccxt.AuthenticationError,
                ccxt.BadSymbol,
                ccxt.InvalidOrder,
                ccxt.InsufficientFunds,
                ccxt.ExchangeError,
            ) as exc:
                raise ExchangeError(f"Error non-retryable pada {op_name}: {exc}") from exc

        raise ExchangeError(f"Gagal {op_name} pada {self.exchange_id}: {last_exc}")

    def check_capabilities(self) -> dict[str, bool]:
        has_map = getattr(self._exchange, "has", {}) or {}
        capabilities = {cap: bool(has_map.get(cap)) for cap in _REQUIRED_PUBLIC_CAPABILITIES}
        missing = [cap for cap, supported in capabilities.items() if not supported]
        if missing:
            raise ExchangeConnectivityError(
                self.exchange_id,
                f"Endpoint publik wajib tidak tersedia: {', '.join(missing)}",
                self._build_suggestion(),
            )
        return capabilities

    def _build_suggestion(self) -> str:
        alts = [ex for ex in _ALTERNATIVE_EXCHANGES if ex != self.exchange_id]
        return (
            f"Ganti exchange_id di config.yaml (mis. {', '.join(alts)}) "
            "atau periksa koneksi jaringan/DNS/VPN Anda."
        )

    def _classify_connectivity_error(self, exc: Exception) -> str:
        msg = str(exc).lower()
        if "451" in msg or "restricted location" in msg or "eligibility" in msg:
            return f"Endpoint diblokir secara geografis (HTTP 451): {exc}"
        if "403" in msg or "forbidden" in msg or "cloudflare" in msg:
            return f"Akses ditolak / HTTP 403: {exc}"
        if "timeout" in msg or "timed out" in msg:
            return f"Koneksi timeout: {exc}"
        return str(exc)

    def check_connectivity(self) -> dict[str, Any]:
        """Validate required public capabilities, load spot markets, and check server clock."""
        caps = self.check_capabilities()
        try:
            markets = self.load_markets(force=True)
        except ExchangeCircuitOpenError:
            raise
        except Exception as exc:
            raise ExchangeConnectivityError(
                self.exchange_id,
                self._classify_connectivity_error(exc),
                self._build_suggestion(),
            ) from exc

        drift_sec: float | None = None
        drift_warning = False
        has_map = getattr(self._exchange, "has", {}) or {}
        if has_map.get("fetchTime", hasattr(self._exchange, "fetch_time")):
            try:
                server_ms = self.fetch_time()
                if server_ms is not None:
                    drift_sec, drift_warning = check_exchange_time_drift(
                        server_ms,
                        local_ms=self.clock.now_ms(),
                        warn_threshold_sec=1.0,
                    )
                    if drift_warning:
                        self._logger.warning(
                            "Selisih jam lokal vs '%s' sebesar %.3fs (> 1.0s). Sinkronkan NTP!",
                            self.exchange_id,
                            drift_sec,
                        )
            except Exception as exc:
                self._logger.warning(
                    "Gagal cek waktu server '%s' (non-fatal): %s", self.exchange_id, exc
                )

        return {
            "exchange_id": self.exchange_id,
            "markets_count": len(markets),
            "capabilities": caps,
            "time_drift_sec": drift_sec,
            "time_drift_warning": drift_warning,
        }

    def load_markets(self, *, force: bool = False) -> dict[str, dict[str, Any]]:
        now_mono = self.clock.monotonic()
        if (
            not force
            and self._markets_cache
            and self._markets_loaded_mono is not None
            and (now_mono - self._markets_loaded_mono) < self.markets_cache_ttl_sec
        ):
            return self._markets_cache

        markets = self._call_with_retry("load_markets", self._exchange.load_markets, force)
        if not isinstance(markets, dict):
            raise ExchangeError(f"Respon load_markets dari {self.exchange_id} tidak valid.")
        self._markets_cache = markets
        self._markets_loaded_mono = self.clock.monotonic()
        return self._markets_cache

    def _precision_to_step(self, raw_precision: Any, precision_mode: int) -> float:
        if raw_precision is None:
            return 1e-8
        val = float(raw_precision)
        if val <= 0:
            return 1e-8
        if precision_mode == _TICK_SIZE:
            return val
        if precision_mode == _DECIMAL_PLACES:
            # Handle float tick passed even when precisionMode defaults to DECIMAL_PLACES.
            if isinstance(raw_precision, float) and not raw_precision.is_integer():
                return val
            return float(10 ** (-int(raw_precision)))
        if precision_mode == _SIGNIFICANT_DIGITS:
            return float(10 ** (-int(raw_precision)))
        return val if val < 1 else float(10 ** (-int(val)))

    def _parse_market_info(self, symbol: str, market: dict[str, Any]) -> MarketInfo:
        precision_mode = int(getattr(self._exchange, "precisionMode", _DECIMAL_PLACES))
        precision = market.get("precision") or {}
        limits = market.get("limits") or {}

        tick_size = self._precision_to_step(precision.get("price"), precision_mode)
        step_size = self._precision_to_step(precision.get("amount"), precision_mode)

        amount_limits = limits.get("amount") or {}
        cost_limits = limits.get("cost") or {}

        min_qty = float(amount_limits.get("min") or step_size)
        raw_max_qty = amount_limits.get("max")
        max_qty = float(raw_max_qty) if raw_max_qty is not None else None
        min_notional = float(cost_limits.get("min") or 0.0)

        info_raw = market.get("info") or {}
        raw_status = str(
            info_raw.get("status") or ("trading" if market.get("active", True) else "halt")
        )

        return MarketInfo(
            symbol=symbol,
            base=str(market.get("base") or ""),
            quote=str(market.get("quote") or ""),
            active=bool(market.get("active", True)),
            tick_size=tick_size,
            step_size=step_size,
            min_qty=min_qty,
            max_qty=max_qty,
            min_notional=min_notional,
            price_precision=precision.get("price"),
            amount_precision=precision.get("amount"),
            precision_mode=precision_mode,
            status=raw_status.lower(),
        )

    def get_market_info(self, symbol: str) -> MarketInfo:
        markets = self.load_markets()
        market = markets.get(symbol)
        if market is None:
            raise ExchangeError(f"Symbol '{symbol}' tidak ditemukan di {self.exchange_id}")
        return self._parse_market_info(symbol, market)

    def get_spot_markets(self, quote_asset: str = "USDT") -> list[MarketInfo]:
        markets = self.load_markets()
        target_quote = quote_asset.upper()
        result: list[MarketInfo] = []
        for symbol, raw in markets.items():
            if not isinstance(raw, dict):
                continue
            if not raw.get("spot", True):
                continue
            if not raw.get("active", True):
                continue
            if str(raw.get("quote") or "").upper() != target_quote:
                continue
            result.append(self._parse_market_info(symbol, raw))
        return result

    @staticmethod
    def _quantize_to_step(value: float, step: float, rounding: str) -> float:
        if not math.isfinite(value) or value <= 0 or not math.isfinite(step) or step <= 0:
            return 0.0
        d_val = Decimal(str(value))
        d_step = Decimal(str(step))
        units = (d_val / d_step).to_integral_value(rounding=rounding)
        return float(units * d_step)

    def round_price(self, symbol: str, price: float, *, round_down: bool = False) -> float:
        info = self.get_market_info(symbol)
        mode = ROUND_DOWN if round_down else ROUND_HALF_UP
        return self._quantize_to_step(price, info.tick_size, mode)

    def round_amount(self, symbol: str, amount: float) -> float:
        """Floor order quantity strictly to exchange lot step_size."""
        info = self.get_market_info(symbol)
        rounded = self._quantize_to_step(amount, info.step_size, ROUND_DOWN)
        if rounded < info.min_qty:
            return 0.0
        if info.max_qty is not None and rounded > info.max_qty:
            return self._quantize_to_step(info.max_qty, info.step_size, ROUND_DOWN)
        return rounded

    def check_min_notional(self, symbol: str, price: float, qty: float) -> bool:
        if price <= 0 or qty <= 0:
            return False
        info = self.get_market_info(symbol)
        if qty < info.min_qty:
            return False
        return (price * qty) >= info.min_notional

    def fetch_tickers(self, symbols: list[str] | None = None) -> dict[str, dict[str, Any]]:
        return self._call_with_retry("fetch_tickers", self._exchange.fetch_tickers, symbols)

    def fetch_ticker(self, symbol: str) -> dict[str, Any]:
        if hasattr(self._exchange, "fetch_ticker"):
            return self._call_with_retry(
                f"fetch_ticker({symbol})", self._exchange.fetch_ticker, symbol
            )
        tickers = self.fetch_tickers([symbol])
        return tickers.get(symbol) or {}

    def fetch_ohlcv(
        self,
        symbol: str,
        timeframe: str = "15m",
        since: int | None = None,
        limit: int | None = None,
    ) -> list[list[float | int]]:
        return self._call_with_retry(
            f"fetch_ohlcv({symbol},{timeframe})",
            self._exchange.fetch_ohlcv,
            symbol,
            timeframe,
            since,
            limit,
        )

    def _effective_orderbook_limit(self, limit: int) -> int:
        if self.exchange_id == "kucoin":
            return 20 if limit <= 20 else 100
        return limit

    def fetch_order_book(self, symbol: str, limit: int = 50) -> dict[str, Any]:
        eff_limit = self._effective_orderbook_limit(limit)
        return self._call_with_retry(
            f"fetch_order_book({symbol})",
            self._exchange.fetch_order_book,
            symbol,
            eff_limit,
        )

    def fetch_time(self) -> int | None:
        if not hasattr(self._exchange, "fetch_time"):
            return None
        ts = self._call_with_retry("fetch_time", self._exchange.fetch_time)
        return int(ts) if ts is not None else None

    def has_credentials(self) -> bool:
        api_key = str(getattr(self._exchange, "apiKey", "") or "").strip()
        secret = str(getattr(self._exchange, "secret", "") or "").strip()
        return bool(api_key and secret)

    def fetch_balance(self) -> dict[str, Any]:
        return self._call_with_retry("fetch_balance", self._exchange.fetch_balance)

    def fetch_open_orders(self, symbol: str | None = None) -> list[dict[str, Any]]:
        if symbol is None:
            res = self._call_with_retry("fetch_open_orders", self._exchange.fetch_open_orders)
        else:
            res = self._call_with_retry(
                f"fetch_open_orders({symbol})", self._exchange.fetch_open_orders, symbol
            )
        return list(res or [])

    def fetch_order(self, order_id: str, symbol: str) -> dict[str, Any]:
        return self._call_with_retry(
            f"fetch_order({order_id},{symbol})",
            self._exchange.fetch_order,
            order_id,
            symbol,
        )

    def cancel_order(self, order_id: str, symbol: str) -> dict[str, Any]:
        return self._call_with_retry(
            f"cancel_order({order_id},{symbol})",
            self._exchange.cancel_order,
            order_id,
            symbol,
        )

    def _create_order_single_shot(
        self,
        op_name: str,
        symbol: str,
        order_type: str,
        side: str,
        amount: float,
        price: float | None,
        params: dict[str, Any],
    ) -> dict[str, Any]:
        """Execute exchange order placement once without blind retry on uncertain timeouts."""
        if self.circuit_open:
            remaining = max(0.0, (self._circuit_open_until_mono or 0.0) - self.clock.monotonic())
            raise ExchangeCircuitOpenError(
                f"Circuit breaker exchange '{self.exchange_id}' aktif (sisa {remaining:.1f}s)."
            )
        try:
            res = self._exchange.create_order(symbol, order_type, side, amount, price, params)
            self._record_success()
            return dict(res or {})
        except (ccxt.RateLimitExceeded, ccxt.DDoSProtection) as exc:
            self._record_failure()
            raise ExchangeRateLimitError(
                f"Rate limit saat {op_name} pada {self.exchange_id}: {exc}"
            ) from exc
        except (
            ccxt.RequestTimeout,
            ccxt.ExchangeNotAvailable,
            ccxt.NetworkError,
            TimeoutError,
            ConnectionError,
        ) as exc:
            self._record_failure()
            raise ExchangeError(
                f"Network error saat {op_name} pada {self.exchange_id} (tidak di-retry): {exc}"
            ) from exc
        except Exception as exc:
            raise ExchangeError(f"Order gagal pada {op_name}: {exc}") from exc

    def create_limit_buy_order(
        self,
        symbol: str,
        amount: float,
        price: float,
        *,
        client_order_id: str,
    ) -> dict[str, Any]:
        qty = self.round_amount(symbol, amount)
        px = self.round_price(symbol, price)
        if qty <= 0 or px <= 0 or not self.check_min_notional(symbol, px, qty):
            raise ExchangeError(
                f"Limit buy {symbol} tidak memenuhi step/tick/min_notional (qty={qty}, px={px})."
            )
        return self._create_order_single_shot(
            f"limit_buy({symbol})",
            symbol,
            "limit",
            "buy",
            qty,
            px,
            {"clientOrderId": client_order_id},
        )

    def create_limit_sell_order(
        self,
        symbol: str,
        amount: float,
        price: float,
        *,
        client_order_id: str,
    ) -> dict[str, Any]:
        qty = self.round_amount(symbol, amount)
        px = self.round_price(symbol, price, round_down=True) or self.round_price(symbol, price)
        if qty <= 0 or px <= 0 or not self.check_min_notional(symbol, px, qty):
            raise ExchangeError(
                f"Limit sell {symbol} tidak memenuhi step/tick/min_notional (qty={qty}, px={px})."
            )
        return self._create_order_single_shot(
            f"limit_sell({symbol})",
            symbol,
            "limit",
            "sell",
            qty,
            px,
            {"clientOrderId": client_order_id},
        )

    def create_market_sell_order(
        self,
        symbol: str,
        amount: float,
        *,
        client_order_id: str,
    ) -> dict[str, Any]:
        qty = self.round_amount(symbol, amount)
        if qty <= 0:
            raise ExchangeError(f"Market sell {symbol} memiliki qty <= 0 setelah rounding.")
        return self._create_order_single_shot(
            f"market_sell({symbol})",
            symbol,
            "market",
            "sell",
            qty,
            None,
            {"clientOrderId": client_order_id},
        )

    def create_stop_loss_order(
        self,
        symbol: str,
        amount: float,
        stop_price: float,
        *,
        limit_price: float | None = None,
        client_order_id: str,
    ) -> dict[str, Any]:
        qty = self.round_amount(symbol, amount)
        stop_px = self.round_price(symbol, stop_price, round_down=True)
        if qty <= 0 or stop_px <= 0:
            raise ExchangeError(
                f"Stop loss {symbol} invalid setelah rounding (qty={qty}, stop={stop_px})."
            )
        lim_px: float | None = None
        order_type = "stop_loss"
        if limit_price is not None:
            lim_px = self.round_price(symbol, limit_price, round_down=True)
            order_type = "stop_loss_limit"
        params: dict[str, Any] = {
            "stopPrice": stop_px,
            "triggerPrice": stop_px,
            "clientOrderId": client_order_id,
        }
        return self._create_order_single_shot(
            f"stop_loss({symbol})",
            symbol,
            order_type,
            "sell",
            qty,
            lim_px,
            params,
        )
