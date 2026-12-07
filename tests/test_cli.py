"""Offline CLI entrypoint tests for main.py."""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path

import pandas as pd
import pytest
import yaml

from main import main
from src.core.clock import FixedClock
from src.core.config import BotConfig
from src.data.cache import OHLCV_COLUMNS, OHLCVCache
from src.exchange.client import ExchangeClient
from src.storage.database import Database
from src.storage.repository import BaseRepository
from tests.test_exchange import FakeCcxtExchange
from tests.test_scanner import _FakeScannerExchange


def _write_test_config(tmp_path: Path, *, live_enabled: bool = False) -> Path:
    src = Path(__file__).resolve().parent.parent / "config.example.yaml"
    data = yaml.safe_load(src.read_text(encoding="utf-8"))
    data["live_enabled"] = live_enabled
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
    return cfg_path


def test_cli_help_exits_zero() -> None:
    with pytest.raises(SystemExit) as exc:
        main(["--help"])
    assert exc.value.code == 0


def test_cli_healthcheck_success_and_failure(tmp_path: Path) -> None:
    cfg_path = _write_test_config(tmp_path)

    def ok_factory(cfg: BotConfig) -> ExchangeClient:
        return ExchangeClient(cfg.exchange_id, ccxt_exchange=FakeCcxtExchange())

    rc = main(["--config", str(cfg_path), "healthcheck"], exchange_factory=ok_factory)
    assert rc == 0

    def bad_factory(cfg: BotConfig) -> ExchangeClient:
        fake = FakeCcxtExchange()
        fake.has["fetchTickers"] = False
        return ExchangeClient(cfg.exchange_id, ccxt_exchange=fake)

    rc_bad = main(["--config", str(cfg_path), "healthcheck"], exchange_factory=bad_factory)
    assert rc_bad == 1

    repo = BaseRepository(Database(tmp_path / "data" / "bot.db"))
    errors = repo.list_errors()
    assert len(errors) == 1
    assert errors[0]["module"] == "exchange.healthcheck"


def test_cli_stop_and_resume(tmp_path: Path) -> None:
    cfg_path = _write_test_config(tmp_path)
    stop_file = tmp_path / "STOP"

    assert main(["--config", str(cfg_path), "stop"]) == 0
    assert stop_file.is_file()

    repo = BaseRepository(Database(tmp_path / "data" / "bot.db"))
    assert repo.get_state("status") == "STOPPED"
    cmds = repo.fetch_pending_commands()
    assert cmds[0]["command"] == "STOP"

    assert main(["--config", str(cfg_path), "resume"]) == 0
    assert not stop_file.exists()
    assert repo.get_state("status") == "RUNNING"


def test_cli_live_safeguards_enforced(tmp_path: Path) -> None:
    cfg_disabled = _write_test_config(tmp_path, live_enabled=False)
    assert main(["--config", str(cfg_disabled), "live", "--i-understand-the-risk"]) == 1

    cfg_enabled = _write_test_config(tmp_path, live_enabled=True)
    # Missing CLI flag
    assert main(["--config", str(cfg_enabled), "live"]) == 1
    # Wrong typed confirmation
    assert (
        main(
            ["--config", str(cfg_enabled), "live", "--i-understand-the-risk"],
            input_fn=lambda _: "NO",
        )
        == 1
    )
    # All safeguards satisfied but missing credentials -> rejected (exit 1)
    assert (
        main(
            ["--config", str(cfg_enabled), "live", "--i-understand-the-risk", "--once"],
            input_fn=lambda _: "LIVE",
        )
        == 1
    )

    # All safeguards + mocked authenticated exchange + --once -> executes cleanly (exit 0)
    from tests.test_live import _MockLiveExchange
    from tests.test_strategy import _build_valid_3phase_dfs

    df_15m, df_1h = _build_valid_3phase_dfs()
    last_close_ms = int(df_15m["timestamp"].iloc[-1]) + 900_000
    clock = FixedClock(datetime.fromtimestamp(last_close_ms / 1000.0, tz=UTC))

    def live_factory(cfg: BotConfig) -> ExchangeClient:
        fake = _MockLiveExchange(last_close_ms, df_15m, df_1h, with_creds=True)
        fake.tickers["JUP/USDT"]["last"] = 109.2
        fake.tickers["JUP/USDT"]["ask"] = 109.2
        return ExchangeClient(cfg.exchange_id, ccxt_exchange=fake, clock=clock)

    assert (
        main(
            ["--config", str(cfg_enabled), "live", "--i-understand-the-risk", "--once"],
            exchange_factory=live_factory,
            clock=clock,
            input_fn=lambda _: "LIVE",
        )
        == 0
    )


def test_cli_scan_data_download_and_check(tmp_path: Path) -> None:
    cfg_path = _write_test_config(tmp_path)
    step = 900_000
    start_ms = 1_796_400_000_000
    now_ms = start_ms + 5 * step + 60_000
    clock = FixedClock(datetime.fromtimestamp(now_ms / 1000.0, tz=UTC))

    # Build continuous closed bars so data check passes cleanly
    bars_15m = [[float(start_ms + i * step), 100.0, 102.0, 99.0, 101.0, 1000.0] for i in range(5)]

    class _CliFakeExchange(_FakeScannerExchange):
        def fetch_ohlcv(
            self,
            symbol: str,
            timeframe: str = "15m",
            since: int | None = None,
            limit: int | None = None,
        ) -> list[list[float]]:
            if symbol == "BTC/USDT" and timeframe == "15m":
                return [b for b in bars_15m if since is None or int(b[0]) >= since]
            return super().fetch_ohlcv(symbol, timeframe=timeframe, since=since, limit=limit)

    def factory(cfg: BotConfig) -> ExchangeClient:
        fake = _CliFakeExchange(now_ms)
        fake.markets["BTC/USDT"] = fake._mkt("BTC/USDT", "BTC")
        return ExchangeClient(cfg.exchange_id, ccxt_exchange=fake, clock=clock)

    assert main(["--config", str(cfg_path), "scan"], exchange_factory=factory, clock=clock) == 0

    rc_dl = main(
        [
            "--config",
            str(cfg_path),
            "data",
            "download",
            "--days",
            "1",
            "--pairs",
            "BTC/USDT",
            "--timeframes",
            "15m",
        ],
        exchange_factory=factory,
        clock=clock,
    )
    assert rc_dl == 0
    assert main(["--config", str(cfg_path), "data", "check"]) == 0

    # Inject a gap into cached data and verify data check reports failure (exit 1)
    cache = OHLCVCache(tmp_path / "data" / "ohlcv")
    gapped_df = pd.DataFrame([bars_15m[0], bars_15m[3]], columns=list(OHLCV_COLUMNS))
    cache.save("binance", "BTC/USDT", "15m", gapped_df, fmt="parquet")
    assert main(["--config", str(cfg_path), "data", "check"]) == 1


def test_cli_signal_once_and_report(tmp_path: Path) -> None:
    cfg_path = _write_test_config(tmp_path)
    from tests.test_strategy import _build_valid_3phase_dfs

    df_15m, df_1h = _build_valid_3phase_dfs()
    last_close_ms = int(df_15m["timestamp"].iloc[-1]) + 900_000
    clock = FixedClock(datetime.fromtimestamp(last_close_ms / 1000.0, tz=UTC))

    class _CliSignalFake(_FakeScannerExchange):
        def fetch_ohlcv(
            self,
            symbol: str,
            timeframe: str = "15m",
            since: int | None = None,
            limit: int | None = None,
        ) -> list[list[float]]:
            if symbol == "JUP/USDT" and timeframe == "15m":
                return df_15m.values.tolist()
            if symbol == "JUP/USDT" and timeframe == "1h":
                return df_1h.values.tolist()
            return super().fetch_ohlcv(symbol, timeframe=timeframe, since=since, limit=limit)

    def factory(cfg: BotConfig) -> ExchangeClient:
        fake = _CliSignalFake(last_close_ms)
        fake.tickers["JUP/USDT"]["last"] = 109.2
        return ExchangeClient(cfg.exchange_id, ccxt_exchange=fake, clock=clock)

    assert (
        main(
            ["--config", str(cfg_path), "signal", "--once"],
            exchange_factory=factory,
            clock=clock,
        )
        == 0
    )

    report_out = tmp_path / "reports" / "custom_report.md"
    assert (
        main(
            ["--config", str(cfg_path), "report", "--output", str(report_out)],
            clock=clock,
        )
        == 0
    )
    assert report_out.is_file()
    assert "Laporan Performa Sinyal" in report_out.read_text(encoding="utf-8")


def test_cli_backtest_from_cached_parquet(tmp_path: Path) -> None:
    cfg_path = _write_test_config(tmp_path)
    from tests.test_strategy import _build_valid_3phase_dfs

    df_15m, df_1h = _build_valid_3phase_dfs()
    last_ts = int(df_15m["timestamp"].iloc[-1])
    ext = pd.DataFrame(
        [
            [float(last_ts + 900_000), 109.2, 116.0, 109.0, 115.0, 2000.0],
            [float(last_ts + 1_800_000), 115.0, 115.5, 112.0, 112.5, 1500.0],
        ],
        columns=list(OHLCV_COLUMNS),
    )
    full_15m = pd.concat([df_15m, ext], ignore_index=True)

    cache = OHLCVCache(tmp_path / "data" / "ohlcv")
    cache.save("binance", "SOL/USDT", "15m", full_15m)
    cache.save("binance", "SOL/USDT", "1h", df_1h)

    rc = main(
        [
            "--config",
            str(cfg_path),
            "backtest",
            "--mode",
            "pairs",
            "--pairs",
            "SOL/USDT",
            "--walk-forward",
            "--sensitivity",
        ]
    )
    assert rc == 0
    assert (tmp_path / "reports" / "backtest_pairs_report.md").is_file()
    assert (tmp_path / "reports" / "backtest_pairs_trades.csv").is_file()


def test_cli_paper_once_and_future_stage_notice(tmp_path: Path) -> None:
    cfg_path = _write_test_config(tmp_path)
    from tests.test_strategy import _build_valid_3phase_dfs

    df_15m, df_1h = _build_valid_3phase_dfs()
    last_close_ms = int(df_15m["timestamp"].iloc[-1]) + 900_000
    clock = FixedClock(datetime.fromtimestamp(last_close_ms / 1000.0, tz=UTC))

    class _CliPaperFake(_FakeScannerExchange):
        def fetch_ohlcv(
            self,
            symbol: str,
            timeframe: str = "15m",
            since: int | None = None,
            limit: int | None = None,
        ) -> list[list[float]]:
            if symbol == "JUP/USDT" and timeframe == "15m":
                return df_15m.values.tolist()
            if symbol == "JUP/USDT" and timeframe == "1h":
                return df_1h.values.tolist()
            return super().fetch_ohlcv(symbol, timeframe=timeframe, since=since, limit=limit)

    def factory(cfg: BotConfig) -> ExchangeClient:
        fake = _CliPaperFake(last_close_ms)
        fake.tickers["JUP/USDT"]["last"] = 109.2
        fake.tickers["JUP/USDT"]["ask"] = 109.2
        return ExchangeClient(cfg.exchange_id, ccxt_exchange=fake, clock=clock)

    assert (
        main(
            ["--config", str(cfg_path), "paper", "--once"],
            exchange_factory=factory,
            clock=clock,
        )
        == 0
    )
    assert (
        main(
            ["--config", str(cfg_path), "semi", "--once"],
            exchange_factory=factory,
            clock=clock,
        )
        == 0
    )

    # semi with execution_target=live must still reject when live_enabled is false
    data = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    data["execution_target"] = "live"
    cfg_live_semi = tmp_path / "config_live_semi.yaml"
    cfg_live_semi.write_text(yaml.safe_dump(data), encoding="utf-8")
    assert main(["--config", str(cfg_live_semi), "semi", "--once"]) == 1


def test_public_exchange_fallback_non_live_and_blocked_in_live(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import logging
    from dataclasses import replace

    import main as main_mod
    from src.core.config import load_config
    from src.core.errors import ExchangeConnectivityError
    from src.core.models import ExecutionTarget, Mode

    cfg = load_config(_write_test_config(tmp_path), env_path=None)
    logger = logging.getLogger("test_fallback")

    class _FailEx:
        has = {"fetchTickers": True, "fetchOHLCV": True, "fetchOrderBook": True}

        def load_markets(self, reload: bool = False):
            raise RuntimeError("ISP block")

    def fake_build(exchange_id: str, **_kw):
        if exchange_id == "gate":
            return FakeCcxtExchange()
        return _FailEx()

    monkeypatch.setattr(ExchangeClient, "_build_ccxt_exchange", staticmethod(fake_build))

    eff_cfg, client, info = main_mod._connect_exchange_with_public_fallback(
        replace(cfg, exchange_id="okx", mode=Mode.SIGNAL),
        logger,
        None,
        fallback_candidates=("gate", "kucoin"),
    )
    assert eff_cfg.exchange_id == "gate"
    assert client.exchange_id == "gate"
    assert info["exchange_id"] == "gate"

    with pytest.raises(ExchangeConnectivityError):
        main_mod._connect_exchange_with_public_fallback(
            replace(cfg, exchange_id="okx", mode=Mode.LIVE),
            logger,
            None,
            fallback_candidates=("gate",),
        )
    with pytest.raises(ExchangeConnectivityError):
        main_mod._connect_exchange_with_public_fallback(
            replace(cfg, exchange_id="okx", execution_target=ExecutionTarget.LIVE),
            logger,
            None,
            fallback_candidates=("gate",),
        )


def test_public_fallback_prioritizes_kucoin_over_gate(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import logging
    from dataclasses import replace
    from typing import Any

    import ccxt
    import yaml

    import main as main_mod
    from src.core.config import load_config
    from src.core.models import Mode

    repo_root = Path(__file__).resolve().parent.parent
    raw = yaml.safe_load((repo_root / "config.portfolio.example.yaml").read_text(encoding="utf-8"))
    raw["paths"] = {
        "db_path": str(tmp_path / "data" / "bot.db"),
        "data_dir": str(tmp_path / "data" / "ohlcv"),
        "logs_dir": str(tmp_path / "logs"),
        "reports_dir": str(tmp_path / "reports"),
        "lock_file": str(tmp_path / "data" / "bot.lock"),
        "stop_file": str(tmp_path / "STOP"),
    }
    cfg_path = tmp_path / "cfg.yaml"
    cfg_path.write_text(yaml.safe_dump(raw), encoding="utf-8")
    cfg = load_config(cfg_path, env_path=None)
    logger = logging.getLogger("test_cli_fallback_order")

    class _FailEx:
        def load_markets(self, reload: bool = False) -> dict[str, Any]:
            raise ccxt.NetworkError("okx timeout")

    seen_testnet: list[bool] = []

    def fake_build(
        exchange_id: str,
        *,
        credentials: Any = None,
        use_testnet: bool = False,
        timeout_ms: int = 15_000,
    ) -> Any:
        seen_testnet.append(use_testnet)
        if exchange_id in {"kucoin", "gate"}:
            return FakeCcxtExchange()
        return _FailEx()

    monkeypatch.setattr(ExchangeClient, "_build_ccxt_exchange", staticmethod(fake_build))

    assert cfg.live.use_testnet is True
    eff_cfg, client, info = main_mod._connect_exchange_with_public_fallback(
        replace(cfg, exchange_id="okx", mode=Mode.SIGNAL),
        logger,
        None,
    )
    assert main_mod._PUBLIC_FALLBACK_EXCHANGES[0] == "kucoin"
    assert eff_cfg.exchange_id == "kucoin"
    assert client.exchange_id == "kucoin"
    assert info["exchange_id"] == "kucoin"
    assert seen_testnet and all(t is False for t in seen_testnet)
