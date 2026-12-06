"""Offline mocked-exchange fault and lifecycle tests for LiveBroker."""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import ccxt
import pytest
import yaml

from src.core.clock import FixedClock
from src.core.config import load_config
from src.core.errors import LiveSafetyError, RiskViolationError
from src.core.models import Mode, NotificationType, PositionStatus
from src.data.cache import OHLCVCache
from src.exchange.client import ExchangeClient
from src.execution.live_broker import LiveBroker
from src.execution.runner import TradingBotRunner
from src.notify.service import NotificationService
from src.storage.database import Database
from tests.test_paper import _FakePaperExchange
from tests.test_strategy import _build_valid_3phase_dfs


def _make_live_config(tmp_path: Path, **overrides):
    src = Path(__file__).resolve().parent.parent / "config.example.yaml"
    data = yaml.safe_load(src.read_text(encoding="utf-8"))
    data["mode"] = "live"
    data["live_enabled"] = True
    data["risk"]["order_timeout_sec"] = 3
    data["live"]["max_total_capital_usdt"] = 100.0
    data["live"]["max_capital_per_trade_usdt"] = 50.0
    data.update(overrides)
    data["paths"] = {
        "db_path": str(tmp_path / "data" / "bot.db"),
        "data_dir": str(tmp_path / "data" / "ohlcv"),
        "logs_dir": str(tmp_path / "logs"),
        "reports_dir": str(tmp_path / "reports"),
        "lock_file": str(tmp_path / "data" / "bot.lock"),
        "stop_file": str(tmp_path / "STOP"),
    }
    cfg_path = tmp_path / "config.yaml"
    cfg_path.write_text(yaml.safe_dump(data), encoding="utf-8")
    return load_config(cfg_path, env_path=None)


class _MockLiveExchange(_FakePaperExchange):
    def __init__(self, now_ms: int, df_15m, df_1h, *, with_creds: bool = True) -> None:
        super().__init__(now_ms, df_15m, df_1h)
        self.has.update(
            {
                "fetchBalance": True,
                "fetchOpenOrders": True,
                "fetchOrder": True,
                "cancelOrder": True,
                "createOrder": True,
            }
        )
        self.markets["JUP/USDT"]["limits"]["amount"]["min"] = 0.01
        self.markets["JUP/USDT"]["precision"]["amount"] = 3
        self.apiKey = "live_test_key" if with_creds else ""
        self.secret = "live_test_secret" if with_creds else ""
        self.usdt_free = 1000.0
        self.base_balances: dict[str, float] = {}
        self.orders_by_id: dict[str, dict[str, Any]] = {}
        self.order_seq = 0
        self.buy_fill_mode = "full"  # full | partial | none
        self.sl_should_fail = False
        self.buy_calls = 0

    def fetch_balance(self) -> dict[str, Any]:
        free_map: dict[str, float] = {"USDT": self.usdt_free}
        total_map: dict[str, float] = {"USDT": self.usdt_free}
        for asset, qty in self.base_balances.items():
            free_map[asset] = qty
            total_map[asset] = qty
        return {"free": free_map, "total": total_map}

    def fetch_open_orders(self, symbol: str | None = None) -> list[dict[str, Any]]:
        out = []
        for o in self.orders_by_id.values():
            if o.get("status") == "open" and (symbol is None or o.get("symbol") == symbol):
                out.append(dict(o))
        return out

    def fetch_order(self, order_id: str, symbol: str) -> dict[str, Any]:
        return dict(self.orders_by_id[order_id])

    def cancel_order(self, order_id: str, symbol: str) -> dict[str, Any]:
        ord_obj = self.orders_by_id[order_id]
        if ord_obj["status"] == "open":
            ord_obj["status"] = "canceled"
        return dict(ord_obj)

    def create_order(
        self,
        symbol: str,
        order_type: str,
        side: str,
        amount: float,
        price: float | None = None,
        params: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        params = dict(params or {})
        base = symbol.split("/")[0]
        if order_type in {"stop_loss", "stop_loss_limit"} and self.sl_should_fail:
            raise ccxt.InvalidOrder("Exchange rejected SL placement")

        self.order_seq += 1
        oid = f"ex_{self.order_seq}"

        if side == "buy":
            self.buy_calls += 1
            px = float(price or self.tickers[symbol]["last"])
            if self.buy_fill_mode == "full":
                filled = float(amount)
                status = "closed"
                self.usdt_free -= filled * px
                self.base_balances[base] = self.base_balances.get(base, 0.0) + filled
            elif self.buy_fill_mode == "partial":
                filled = round(float(amount) * 0.5, 4)
                status = "open"
                self.usdt_free -= filled * px
                self.base_balances[base] = self.base_balances.get(base, 0.0) + filled
            else:
                filled = 0.0
                status = "open"
            rec = {
                "id": oid,
                "clientOrderId": params.get("clientOrderId"),
                "symbol": symbol,
                "type": order_type,
                "side": side,
                "amount": float(amount),
                "filled": filled,
                "price": px,
                "average": px if filled > 0 else None,
                "status": status,
                "fee": {"cost": filled * px * 0.001, "currency": "USDT"},
            }
            self.orders_by_id[oid] = rec
            return dict(rec)

        if order_type in {"stop_loss", "stop_loss_limit"}:
            rec = {
                "id": oid,
                "clientOrderId": params.get("clientOrderId"),
                "symbol": symbol,
                "type": order_type,
                "side": "sell",
                "amount": float(amount),
                "filled": 0.0,
                "price": float(price or params.get("stopPrice") or 0.0),
                "status": "open",
                "params": params,
            }
            self.orders_by_id[oid] = rec
            return dict(rec)

        # Limit or market sell immediately fills against mock spot balance
        px = float(price or self.tickers[symbol]["last"])
        filled = min(float(amount), self.base_balances.get(base, float(amount)))
        self.base_balances[base] = max(0.0, self.base_balances.get(base, 0.0) - filled)
        self.usdt_free += filled * px
        rec = {
            "id": oid,
            "clientOrderId": params.get("clientOrderId"),
            "symbol": symbol,
            "type": order_type,
            "side": "sell",
            "amount": float(amount),
            "filled": filled,
            "price": px,
            "average": px,
            "status": "closed",
            "fee": {"cost": filled * px * 0.001, "currency": "USDT"},
        }
        self.orders_by_id[oid] = rec
        return dict(rec)


def test_live_full_lifecycle_idempotency_and_exchange_sl_sync(tmp_path: Path) -> None:
    cfg = _make_live_config(tmp_path)
    db = Database(cfg.paths.db_path)
    db.init_db()
    cache = OHLCVCache(cfg.paths.data_dir)
    df_15m, df_1h = _build_valid_3phase_dfs()
    last_close_ms = int(df_15m["timestamp"].iloc[-1]) + 900_000
    clock = FixedClock(datetime.fromtimestamp(last_close_ms / 1000.0, tz=UTC))

    fake = _MockLiveExchange(last_close_ms, df_15m, df_1h)
    fake.tickers["JUP/USDT"]["last"] = 109.2
    fake.tickers["JUP/USDT"]["ask"] = 109.2
    client = ExchangeClient("binance", ccxt_exchange=fake, clock=clock)
    notifier = NotificationService(db, cfg, notifiers=[], clock=clock)
    broker = LiveBroker(cfg, client, db, clock=clock, notifier=notifier, sleep_fn=lambda _s: None)

    # Normal open_long places limit buy + exchange stop loss immediately
    pos = broker.open_long("JUP/USDT", None, 0.4, 109.2, 107.5, 113.5, idempotency_token="tok1")
    assert pos.status == PositionStatus.OPEN
    sl_id = pos.trailing_state.get("sl_order_id")
    assert sl_id is not None and fake.orders_by_id[sl_id]["status"] == "open"

    # Duplicate client_order_id does not send a second buy order
    pos_dup = broker.open_long("JUP/USDT", None, 0.4, 109.2, 107.5, 113.5, idempotency_token="tok1")
    assert pos_dup.id == pos.id
    assert fake.buy_calls == 1

    # Partial TP1 cancels old SL, fills partial limit sell, places BE SL
    res_tp1 = broker.close_partial(pos, 0.2, 113.6, "tp1_full", 109.6)
    assert fake.orders_by_id[sl_id]["status"] == "canceled"
    assert res_tp1.filled_qty == pytest.approx(0.2)
    be_sl_id = pos.trailing_state.get("sl_order_id")
    assert be_sl_id is not None and be_sl_id != sl_id
    assert pos.status == PositionStatus.PARTIAL_TP1

    # Startup reconciliation succeeds while exchange balance & BE SL match
    runner = TradingBotRunner(
        cfg, client, db, cache, broker, mode=Mode.LIVE, notifier=notifier, clock=clock
    )
    assert broker.reconcile_on_startup().ok is True

    # Simulate exchange SL order filling externally -> sync records trade cleanly
    fake.orders_by_id[be_sl_id]["status"] = "closed"
    fake.orders_by_id[be_sl_id]["filled"] = pos.qty
    fake.orders_by_id[be_sl_id]["average"] = pos.stop
    fake.orders_by_id[be_sl_id]["fee"] = {"cost": pos.qty * pos.stop * 0.001, "currency": "USDT"}
    summary = runner.position_manager.update_open_positions()
    assert summary.closed_positions == 1
    assert len(broker.exec_repo.list_trades()) == 1


def test_live_fault_paths_sl_failure_timeout_partial_and_caps(tmp_path: Path) -> None:
    cfg = _make_live_config(tmp_path)
    db = Database(cfg.paths.db_path)
    db.init_db()
    df_15m, df_1h = _build_valid_3phase_dfs()
    last_close_ms = int(df_15m["timestamp"].iloc[-1]) + 900_000
    clock = FixedClock(datetime.fromtimestamp(last_close_ms / 1000.0, tz=UTC))

    # 1. Missing credentials refused
    no_creds = _MockLiveExchange(last_close_ms, df_15m, df_1h, with_creds=False)
    no_cred_broker = LiveBroker(
        cfg,
        ExchangeClient("binance", ccxt_exchange=no_creds, clock=clock),
        db,
        clock=clock,
        sleep_fn=lambda _s: None,
    )
    with pytest.raises(LiveSafetyError):
        no_cred_broker.open_long("JUP/USDT", None, 0.4, 100.0, 97.0, 104.0, idempotency_token="nc")

    fake = _MockLiveExchange(last_close_ms, df_15m, df_1h, with_creds=True)
    fake.tickers["JUP/USDT"]["last"] = 100.0
    fake.tickers["JUP/USDT"]["ask"] = 100.0
    client = ExchangeClient("binance", ccxt_exchange=fake, clock=clock)
    notifier = NotificationService(db, cfg, notifiers=[], clock=clock)
    broker = LiveBroker(cfg, client, db, clock=clock, notifier=notifier, sleep_fn=lambda _s: None)

    # 2. Live per-trade capital hard cap (max_capital_per_trade_usdt = 50.0)
    with pytest.raises(RiskViolationError, match="batas per trade"):
        broker.open_long("JUP/USDT", None, 0.8, 100.0, 97.0, 104.0, idempotency_token="cap")

    # 3. Slippage guard rejects before ordering
    fake.tickers["JUP/USDT"]["ask"] = 102.0
    with pytest.raises(RiskViolationError, match="Slippage live"):
        broker.open_long("JUP/USDT", None, 0.4, 100.0, 97.0, 104.0, idempotency_token="slip")
    assert fake.buy_calls == 0

    # 4. Timeout with 0 fill -> canceled cleanly
    fake.tickers["JUP/USDT"]["ask"] = 100.0
    fake.buy_fill_mode = "none"
    with pytest.raises(RiskViolationError, match="timeout"):
        broker.open_long("JUP/USDT", None, 0.4, 100.0, 97.0, 104.0, idempotency_token="tmo0")
    assert len(broker.exec_repo.get_open_positions(mode="live")) == 0

    # 5. Timeout with partial fill -> cancels remainder & places SL for exact filled qty (0.2)
    fake.buy_fill_mode = "partial"
    pos_part = broker.open_long("JUP/USDT", None, 0.4, 100.0, 97.0, 104.0, idempotency_token="part")
    assert pos_part.qty == pytest.approx(0.2)
    sl_id = pos_part.trailing_state["sl_order_id"]
    assert fake.orders_by_id[sl_id]["amount"] == pytest.approx(0.2)

    # 6. Exchange SL failure after entry fill -> emergency market sell + HALTED + LiveSafetyError
    fake.buy_fill_mode = "full"
    fake.sl_should_fail = True
    with pytest.raises(LiveSafetyError, match="HALTED"):
        broker.open_long("JUP/USDT", None, 0.2, 100.0, 97.0, 104.0, idempotency_token="slfail")
    assert broker.base_repo.get_state("status") == "HALTED"
    assert any(n["type"] == NotificationType.HALTED.value for n in notifier.list_notifications())
    assert fake.base_balances["JUP"] == pytest.approx(0.2)  # emergency sell closed only failed lot


def test_live_startup_reconciliation_mismatch_halts_bot(tmp_path: Path) -> None:
    cfg = _make_live_config(tmp_path)
    db = Database(cfg.paths.db_path)
    db.init_db()
    cache = OHLCVCache(cfg.paths.data_dir)
    df_15m, df_1h = _build_valid_3phase_dfs()
    last_close_ms = int(df_15m["timestamp"].iloc[-1]) + 900_000
    clock = FixedClock(datetime.fromtimestamp(last_close_ms / 1000.0, tz=UTC))

    fake = _MockLiveExchange(last_close_ms, df_15m, df_1h)
    fake.tickers["JUP/USDT"]["last"] = 100.0
    fake.tickers["JUP/USDT"]["ask"] = 100.0
    client = ExchangeClient("binance", ccxt_exchange=fake, clock=clock)
    notifier = NotificationService(db, cfg, notifiers=[], clock=clock)
    broker = LiveBroker(cfg, client, db, clock=clock, notifier=notifier, sleep_fn=lambda _s: None)
    runner = TradingBotRunner(
        cfg, client, db, cache, broker, mode=Mode.LIVE, notifier=notifier, clock=clock
    )

    pos = broker.open_long("JUP/USDT", None, 0.4, 100.0, 97.0, 104.0, idempotency_token="rec")
    sl_id = pos.trailing_state["sl_order_id"]

    # Simulate missing SL open order on exchange (e.g. manually canceled externally)
    fake.cancel_order(sl_id, "JUP/USDT")
    report = runner.startup_check()
    assert report.ok is False
    assert runner.base_repo.get_state("status") == "HALTED"
    assert any(n["type"] == NotificationType.HALTED.value for n in notifier.list_notifications())
