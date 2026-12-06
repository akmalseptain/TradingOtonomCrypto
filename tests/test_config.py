"""Tests for YAML config loader, strict validation, credentials, and live safeguards."""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from src.core.config import check_live_safeguards, load_config, load_exchange_credentials
from src.core.errors import ConfigError, LiveSafetyError
from src.core.models import ExecutionTarget, Mode, TrendFilter


def _copy_example_yaml(tmp_path: Path) -> Path:
    src = Path(__file__).resolve().parent.parent / "config.example.yaml"
    dst = tmp_path / "config.yaml"
    dst.write_text(src.read_text(encoding="utf-8"), encoding="utf-8")
    return dst


def test_load_example_config_valid(tmp_path: Path) -> None:
    cfg_path = _copy_example_yaml(tmp_path)
    cfg = load_config(cfg_path, env_path=None)

    assert cfg.mode is Mode.SIGNAL
    assert cfg.execution_target is ExecutionTarget.PAPER
    assert cfg.live_enabled is False
    assert cfg.exchange_id == "binance"
    assert cfg.quote_asset == "USDT"
    assert cfg.timezone == "Asia/Jakarta"
    assert cfg.starting_equity == 1000.0
    assert cfg.strategy.trend_filter is TrendFilter.EMA21
    assert "JUP" in cfg.scanner.leveraged_safe_whitelist


def test_load_config_missing_file_raises(tmp_path: Path) -> None:
    with pytest.raises(ConfigError, match="tidak ditemukan"):
        load_config(tmp_path / "missing.yaml", env_path=None)


def test_reject_unknown_and_missing_keys(tmp_path: Path) -> None:
    cfg_path = _copy_example_yaml(tmp_path)
    data = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    data["unexpected_key"] = 123
    cfg_path.write_text(yaml.safe_dump(data), encoding="utf-8")

    with pytest.raises(ConfigError, match="Key tidak dikenal"):
        load_config(cfg_path, env_path=None)

    data.pop("unexpected_key")
    data["scanner"].pop("interval_min")
    cfg_path.write_text(yaml.safe_dump(data), encoding="utf-8")

    with pytest.raises(ConfigError, match="Key wajib hilang"):
        load_config(cfg_path, env_path=None)


def test_invalid_timezone_and_timeframes(tmp_path: Path) -> None:
    cfg_path = _copy_example_yaml(tmp_path)
    data = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    data["timezone"] = "Mars/Olympus"
    cfg_path.write_text(yaml.safe_dump(data), encoding="utf-8")

    with pytest.raises(ConfigError, match="Timezone IANA tidak valid"):
        load_config(cfg_path, env_path=None)

    data["timezone"] = "Asia/Jakarta"
    data["strategy"]["tf_signal"] = "1h"
    data["strategy"]["tf_confirm"] = "15m"
    cfg_path.write_text(yaml.safe_dump(data), encoding="utf-8")

    with pytest.raises(ConfigError, match="lebih kecil dari tf_confirm"):
        load_config(cfg_path, env_path=None)


def test_invalid_pullback_range_and_bool_as_int(tmp_path: Path) -> None:
    cfg_path = _copy_example_yaml(tmp_path)
    data = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    data["strategy"]["pullback_min"] = 0.60
    data["strategy"]["pullback_max"] = 0.50
    cfg_path.write_text(yaml.safe_dump(data), encoding="utf-8")

    with pytest.raises(ConfigError, match="pullback_min"):
        load_config(cfg_path, env_path=None)

    data["strategy"]["pullback_min"] = 0.20
    data["risk"]["max_positions"] = True
    cfg_path.write_text(yaml.safe_dump(data), encoding="utf-8")

    with pytest.raises(ConfigError, match="harus berupa integer"):
        load_config(cfg_path, env_path=None)


def test_risk_controls_cannot_be_disabled_and_dashboard_local_only(tmp_path: Path) -> None:
    cfg_path = _copy_example_yaml(tmp_path)
    data = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    data["risk"]["risk_per_trade_pct"] = 0
    cfg_path.write_text(yaml.safe_dump(data), encoding="utf-8")

    with pytest.raises(ConfigError, match="risk.risk_per_trade_pct"):
        load_config(cfg_path, env_path=None)

    data["risk"]["risk_per_trade_pct"] = 0.5
    data["dashboard"]["host"] = "0.0.0.0"
    cfg_path.write_text(yaml.safe_dump(data), encoding="utf-8")

    with pytest.raises(ConfigError, match="127.0.0.1"):
        load_config(cfg_path, env_path=None)


def test_live_capital_cap_consistency(tmp_path: Path) -> None:
    cfg_path = _copy_example_yaml(tmp_path)
    data = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    data["live"]["max_total_capital_usdt"] = 50.0
    data["live"]["max_capital_per_trade_usdt"] = 75.0
    cfg_path.write_text(yaml.safe_dump(data), encoding="utf-8")

    with pytest.raises(ConfigError, match="max_capital_per_trade_usdt"):
        load_config(cfg_path, env_path=None)


def test_live_safeguards_enforcement(tmp_path: Path) -> None:
    cfg_path = _copy_example_yaml(tmp_path)
    cfg_disabled = load_config(cfg_path, env_path=None)

    with pytest.raises(LiveSafetyError, match="live_enabled"):
        check_live_safeguards(cfg_disabled, cli_ack_risk=True, confirmation_text="LIVE")

    data = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    data["live_enabled"] = True
    cfg_path.write_text(yaml.safe_dump(data), encoding="utf-8")
    cfg_enabled = load_config(cfg_path, env_path=None)

    with pytest.raises(LiveSafetyError, match="--i-understand-the-risk"):
        check_live_safeguards(cfg_enabled, cli_ack_risk=False, confirmation_text="LIVE")

    with pytest.raises(LiveSafetyError, match="LIVE"):
        check_live_safeguards(cfg_enabled, cli_ack_risk=True, confirmation_text="live")

    check_live_safeguards(cfg_enabled, cli_ack_risk=True, confirmation_text="LIVE")


def test_load_exchange_credentials_from_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("EXCHANGE_API_KEY", "prod_key_123")
    monkeypatch.setenv("EXCHANGE_API_SECRET", "prod_sec_456")
    monkeypatch.setenv("TESTNET_API_KEY", "test_key_789")
    monkeypatch.setenv("TESTNET_API_SECRET", "test_sec_000")

    prod_creds = load_exchange_credentials(use_testnet=False)
    assert prod_creds == {"apiKey": "prod_key_123", "secret": "prod_sec_456"}

    test_creds = load_exchange_credentials(use_testnet=True)
    assert test_creds == {"apiKey": "test_key_789", "secret": "test_sec_000"}
