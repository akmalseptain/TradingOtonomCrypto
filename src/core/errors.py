"""Custom exception hierarchy for explicit, non-silent failure handling."""


class BotError(Exception):
    """Base error for all bot subsystems."""


class ConfigError(BotError):
    """Raised when configuration loading or validation fails."""


class StorageError(BotError):
    """Raised on SQLite schema, migration, or persistence errors."""


class ExchangeError(BotError):
    """Base error for exchange communication and market metadata issues."""


class ExchangeConnectivityError(ExchangeError):
    """Raised when public exchange endpoints are unreachable or geo-blocked."""

    def __init__(self, exchange_id: str, reason: str, suggestion: str) -> None:
        self.exchange_id = exchange_id
        self.reason = reason
        self.suggestion = suggestion
        super().__init__(
            f"Koneksi ke exchange '{exchange_id}' gagal: {reason}. Saran: {suggestion}"
        )


class ExchangeRateLimitError(ExchangeError):
    """Raised when exchange rate limit or DDoS protection persists past retries."""


class ExchangeCircuitOpenError(ExchangeError):
    """Raised while the exchange circuit breaker is open after consecutive errors."""


class ExchangeTimeDriftError(ExchangeError):
    """Raised or recorded when local clock diverges significantly from exchange time."""


class LiveSafetyError(BotError):
    """Raised when any mandatory safeguard for live trading mode is unmet."""


class RiskViolationError(BotError):
    """Raised when an operation violates mandatory risk controls."""


class ProcessLockError(BotError):
    """Raised when another bot instance already holds the process lock."""
