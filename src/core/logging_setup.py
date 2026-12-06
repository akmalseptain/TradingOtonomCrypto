"""Rotating UTC logging setup with automatic secret redaction."""

from __future__ import annotations

import logging
import os
import re
from datetime import UTC, datetime
from logging.handlers import RotatingFileHandler
from pathlib import Path

_SENSITIVE_ENV_VARS = (
    "EXCHANGE_API_KEY",
    "EXCHANGE_API_SECRET",
    "EXCHANGE_API_PASSWORD",
    "TESTNET_API_KEY",
    "TESTNET_API_SECRET",
    "TESTNET_API_PASSWORD",
    "TELEGRAM_BOT_TOKEN",
)

_SECRET_PATTERNS = (
    re.compile(r"(?i)(api[_-]?key|apikey|secret|password|token)\s*[:=]\s*['\"]?([^\s,'\";}]+)"),
    re.compile(r"(?i)(Bearer)\s+([A-Za-z0-9._\-]+)"),
)


class _UtcIsoFormatter(logging.Formatter):
    """Formats log timestamps strictly in ISO-8601 UTC."""

    def formatTime(self, record: logging.LogRecord, datefmt: str | None = None) -> str:
        dt = datetime.fromtimestamp(record.created, tz=UTC)
        if datefmt:
            return dt.strftime(datefmt)
        return dt.strftime("%Y-%m-%dT%H:%M:%SZ")


class SecretRedactingFilter(logging.Filter):
    """Scrubs known secret env var values and key/token patterns from log records."""

    def __init__(self, extra_secrets: tuple[str, ...] = ()) -> None:
        super().__init__()
        self._extra_secrets = tuple(s for s in extra_secrets if s)

    def _redact_text(self, text: str) -> str:
        result = text
        for env_key in _SENSITIVE_ENV_VARS:
            secret_val = os.environ.get(env_key, "").strip()
            if len(secret_val) >= 4:
                result = result.replace(secret_val, "***REDACTED***")
        for secret_val in self._extra_secrets:
            if len(secret_val) >= 4:
                result = result.replace(secret_val, "***REDACTED***")
        for pattern in _SECRET_PATTERNS:
            result = pattern.sub(r"\1=***REDACTED***", result)
        return result

    def filter(self, record: logging.LogRecord) -> bool:
        rendered = record.getMessage()
        redacted = self._redact_text(rendered)
        if redacted != rendered:
            record.msg = redacted
            record.args = ()
        if record.exc_text:
            record.exc_text = self._redact_text(record.exc_text)
        return True


def setup_logging(
    logs_dir: str | Path = "logs",
    level: str = "INFO",
    max_bytes: int = 5_242_880,
    backup_count: int = 5,
    log_filename: str = "bot.log",
    logger_name: str = "trading_bot",
    extra_secrets: tuple[str, ...] = (),
) -> logging.Logger:
    """Configure rotating file + console logger with UTC timestamps and secret redaction."""
    log_dir_path = Path(logs_dir)
    log_dir_path.mkdir(parents=True, exist_ok=True)
    log_file = log_dir_path / log_filename

    logger = logging.getLogger(logger_name)
    numeric_level = getattr(logging, level.upper(), logging.INFO)
    logger.setLevel(numeric_level)
    logger.propagate = False

    # Close existing handlers before reconfiguring so repeated CLI calls do not duplicate lines.
    for handler in list(logger.handlers):
        handler.close()
        logger.removeHandler(handler)

    formatter = _UtcIsoFormatter("%(asctime)s | %(levelname)s | %(name)s | %(message)s")
    redactor = SecretRedactingFilter(extra_secrets=extra_secrets)

    file_handler = RotatingFileHandler(
        log_file,
        maxBytes=max_bytes,
        backupCount=backup_count,
        encoding="utf-8",
    )
    file_handler.setLevel(numeric_level)
    file_handler.setFormatter(formatter)
    file_handler.addFilter(redactor)

    stream_handler = logging.StreamHandler()
    stream_handler.setLevel(numeric_level)
    stream_handler.setFormatter(formatter)
    stream_handler.addFilter(redactor)

    logger.addHandler(file_handler)
    logger.addHandler(stream_handler)
    return logger
