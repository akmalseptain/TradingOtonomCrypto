"""Abstract broker contract and deterministic idempotent clientOrderId helpers."""

from __future__ import annotations

import re
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any

from src.core.models import OrderRecord, Position, TradeRecord

_NON_ALNUM = re.compile(r"[^A-Za-z0-9]+")


def make_client_order_id(
    prefix: str,
    symbol: str,
    action: str,
    unique_token: str | int,
) -> str:
    """Build exchange-safe deterministic clientOrderId (<= 32 chars, alphanumeric/underscore)."""
    clean_prefix = _NON_ALNUM.sub("", prefix)[:4] or "bot"
    clean_sym = _NON_ALNUM.sub("", symbol.upper())[:8] or "PAIR"
    clean_act = _NON_ALNUM.sub("", action.lower())[:5] or "ord"
    clean_tok = _NON_ALNUM.sub("", str(unique_token))
    raw = f"{clean_prefix}_{clean_sym}_{clean_act}_{clean_tok}"
    return raw[:32]


@dataclass(frozen=True)
class ExitFillResult:
    """Result of a partial or full position exit operation."""

    order: OrderRecord
    trade: TradeRecord | None
    filled_qty: float
    fill_price: float
    fee: float
    proceeds: float
    pnl_net: float


@dataclass(frozen=True)
class ReconciliationReport:
    """Result of reconciling local SQLite state with wallet/exchange state."""

    ok: bool
    mismatches: list[str] = field(default_factory=list)
    details: dict[str, Any] = field(default_factory=dict)


class Broker(ABC):
    """Unified execution interface shared across PaperBroker and LiveBroker."""

    @property
    @abstractmethod
    def mode_name(self) -> str: ...

    @property
    @abstractmethod
    def is_live(self) -> bool: ...

    @abstractmethod
    def get_equity(self, mark_prices: dict[str, float] | None = None) -> float: ...

    @abstractmethod
    def get_free_cash(self) -> float: ...

    @abstractmethod
    def open_long(
        self,
        symbol: str,
        signal_id: int | None,
        qty: float,
        limit_price: float,
        stop_price: float,
        tp1_price: float,
        *,
        ts: int | None = None,
        idempotency_token: str | int | None = None,
    ) -> Position: ...

    @abstractmethod
    def close_partial(
        self,
        position: Position,
        qty: float,
        limit_price: float,
        reason: str,
        new_stop: float,
        *,
        ts: int | None = None,
        step_tag: str = "tp1",
    ) -> ExitFillResult: ...

    @abstractmethod
    def close_full(
        self,
        position: Position,
        ref_price: float,
        reason: str,
        *,
        ts: int | None = None,
    ) -> ExitFillResult: ...

    @abstractmethod
    def update_stop_loss(
        self,
        position: Position,
        new_stop: float,
        *,
        ts: int | None = None,
    ) -> Position: ...

    @abstractmethod
    def reconcile_on_startup(self) -> ReconciliationReport: ...
