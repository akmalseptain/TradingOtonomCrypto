"""Configuration loader, strict validator, environment credentials, and live safeguards."""

from __future__ import annotations

import hashlib
import json
import os
import re
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

import yaml
from dotenv import load_dotenv

from src.core.clock import parse_timeframe_seconds
from src.core.errors import ConfigError, LiveSafetyError
from src.core.models import ExecutionTarget, Mode, TrendFilter

_ALLOWED_LOCAL_HOSTS = frozenset({"127.0.0.1", "localhost"})
_ALLOWED_LOG_LEVELS = frozenset({"DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"})
_ALLOWED_LLM_ROLES = frozenset({"advisor", "strategy"})
_ALLOWED_LLM_PROVIDERS = frozenset({"openai_compatible", "anthropic", "gemini", "local"})
_ALLOWED_UNIVERSE_TYPES = frozenset({"scanner_watchlist", "fixed", "hybrid"})
_STRATEGY_ID_RE = re.compile(r"^[a-z0-9][a-z0-9_-]{0,63}$")


@dataclass(frozen=True)
class SlotScannerFilter:
    min_quote_volume_24h: float | None = None
    min_change_24h_pct: float | None = None
    min_vol_spike_x: float | None = None
    max_spread_pct: float | None = None
    min_depth_usdt_1pct: float | None = None


@dataclass(frozen=True)
class ScannerConfig:
    interval_min: int
    min_change_24h_pct: float
    min_vol_spike_x: float
    min_quote_volume_24h: float
    max_spread_pct: float
    min_depth_usdt_1pct: float
    min_listing_age_days: int
    watchlist_size: int
    blacklist_patterns: tuple[str, ...]
    stablecoins: tuple[str, ...]
    leveraged_safe_whitelist: tuple[str, ...]


_ALLOWED_STRATEGY_NAMES = frozenset({"three_phase", "trend_breakout", "intraday_momentum"})


@dataclass(frozen=True)
class StrategyConfig:
    tf_signal: str
    tf_confirm: str
    pump_vol_x: float
    dry_candles: int
    dry_ratio_max: float
    pullback_min: float
    pullback_max: float
    trend_filter: TrendFilter
    max_24h_gain_pct: float
    cooldown_after_sl_hours: float
    name: str = "three_phase"
    entry_len: int = 30
    atr_sl_mult: float = 2.5
    sl_min_pct: float = 0.0
    regime_symbol: str = ""
    regime_tf: str = "1d"
    regime_slope_bars: int = 0
    rs_lookback_bars: int = 0


@dataclass(frozen=True)
class ExitConfig:
    sl_max_pct: float
    tp1_pct: float
    tp1_fraction: float
    trailing_pct: float
    time_stop_hours: float
    time_stop_min_gain_pct: float
    emergency_vol_x: float
    donchian_exit_len: int = 0


@dataclass(frozen=True)
class RiskConfig:
    risk_per_trade_pct: float
    max_positions: int
    max_exposure_per_coin_pct: float
    daily_loss_limit_pct: float
    max_consecutive_sl: int
    max_drawdown_pct: float
    max_slippage_pct: float
    order_timeout_sec: int


@dataclass(frozen=True)
class CostsConfig:
    fee_pct: float
    slippage_pct: float


@dataclass(frozen=True)
class LiveConfig:
    max_total_capital_usdt: float
    max_capital_per_trade_usdt: float
    use_testnet: bool


@dataclass(frozen=True)
class NotifyConfig:
    desktop: bool
    sound: bool
    telegram_enabled: bool


@dataclass(frozen=True)
class DashboardConfig:
    host: str
    port: int


@dataclass(frozen=True)
class LoggingConfig:
    level: str
    max_bytes: int
    backup_count: int


@dataclass(frozen=True)
class PathsConfig:
    db_path: str
    data_dir: str
    logs_dir: str
    reports_dir: str
    lock_file: str
    stop_file: str


@dataclass(frozen=True)
class LLMProviderConfig:
    provider: str
    base_url: str = ""
    model: str = ""
    api_key_env: str = "LLM_API_KEY"
    price_per_1m_input: float = 0.0
    price_per_1m_output: float = 0.0


@dataclass(frozen=True)
class LLMConfig:
    enabled: bool = False
    role: str = "advisor"
    provider: str = "openai_compatible"
    base_url: str = ""
    model: str = ""
    api_key_env: str = "LLM_API_KEY"
    timeout_sec: float = 10.0
    max_retries: int = 2
    temperature: float = 0.1
    max_calls_per_hour: int = 60
    daily_budget_usd: float = 1.0
    price_per_1m_input: float = 0.0
    price_per_1m_output: float = 0.0
    fallback_providers: tuple[LLMProviderConfig, ...] = ()


@dataclass(frozen=True)
class PortfolioStrategyConfig:
    """Frozen specification for one strategy slot in multi-strategy forward portfolio."""

    strategy_id: str
    enabled: bool
    universe_type: str
    fixed_symbols: tuple[str, ...]
    strategy: StrategyConfig
    exit: ExitConfig
    risk: RiskConfig
    frozen_config_hash: str
    scanner_filter: SlotScannerFilter | None = None


def compute_frozen_config_hash(
    *,
    strategy_id: str,
    universe_type: str,
    fixed_symbols: tuple[str, ...],
    strategy: StrategyConfig,
    exit_cfg: ExitConfig,
    risk: RiskConfig,
) -> str:
    """Compute a deterministic 16-hex SHA-256 hash of a strategy's frozen parameter bundle."""
    strat_dict = asdict(strategy)
    tf_val = strat_dict.get("trend_filter")
    if isinstance(tf_val, TrendFilter):
        strat_dict["trend_filter"] = tf_val.value
    payload = {
        "strategy_id": strategy_id,
        "universe_type": universe_type,
        "fixed_symbols": sorted(fixed_symbols),
        "strategy": strat_dict,
        "exit": asdict(exit_cfg),
        "risk": asdict(risk),
    }
    encoded = json.dumps(payload, sort_keys=True, ensure_ascii=True, separators=(",", ":")).encode(
        "utf-8"
    )
    return hashlib.sha256(encoded).hexdigest()[:16]


@dataclass(frozen=True)
class BotConfig:
    mode: Mode
    execution_target: ExecutionTarget
    live_enabled: bool
    exchange_id: str
    quote_asset: str
    timezone: str
    starting_equity: float
    scanner: ScannerConfig
    strategy: StrategyConfig
    exit: ExitConfig
    risk: RiskConfig
    costs: CostsConfig
    live: LiveConfig
    notify: NotifyConfig
    dashboard: DashboardConfig
    logging: LoggingConfig
    paths: PathsConfig
    llm: LLMConfig = field(default_factory=LLMConfig)
    portfolio: tuple[PortfolioStrategyConfig, ...] = ()


def bot_config_for_portfolio_slot(base: BotConfig, slot: PortfolioStrategyConfig) -> BotConfig:
    """Return a derived BotConfig scoped to one portfolio strategy slot."""
    return replace(base, strategy=slot.strategy, exit=slot.exit, risk=slot.risk)


def _reject_unknown_keys(
    section_name: str,
    data: dict[str, Any],
    expected_keys: set[str],
    *,
    optional_keys: set[str] | None = None,
) -> None:
    allowed = expected_keys | (optional_keys or set())
    unknown = set(data.keys()) - allowed
    if unknown:
        keys_str = ", ".join(sorted(unknown))
        raise ConfigError(f"Key tidak dikenal di '{section_name}': {keys_str}")
    missing = expected_keys - set(data.keys())
    if missing:
        keys_str = ", ".join(sorted(missing))
        raise ConfigError(f"Key wajib hilang di '{section_name}': {keys_str}")


def _require_mapping(parent: dict[str, Any], key: str) -> dict[str, Any]:
    val = parent.get(key)
    if not isinstance(val, dict):
        raise ConfigError(f"Bagian '{key}' harus berupa mapping/object YAML")
    return val


def _as_bool(value: Any, field_name: str) -> bool:
    if not isinstance(value, bool):
        raise ConfigError(f"Field '{field_name}' harus bernilai boolean (true/false)")
    return value


def _as_int(
    value: Any,
    field_name: str,
    *,
    min_val: int | None = None,
    max_val: int | None = None,
) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ConfigError(f"Field '{field_name}' harus berupa integer")
    if min_val is not None and value < min_val:
        raise ConfigError(f"Field '{field_name}' minimal {min_val}, dapat {value}")
    if max_val is not None and value > max_val:
        raise ConfigError(f"Field '{field_name}' maksimal {max_val}, dapat {value}")
    return value


def _as_float(
    value: Any,
    field_name: str,
    *,
    gt: float | None = None,
    ge: float | None = None,
    le: float | None = None,
) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ConfigError(f"Field '{field_name}' harus berupa angka")
    num = float(value)
    if gt is not None and not (num > gt):
        raise ConfigError(f"Field '{field_name}' harus > {gt}, dapat {num}")
    if ge is not None and not (num >= ge):
        raise ConfigError(f"Field '{field_name}' harus >= {ge}, dapat {num}")
    if le is not None and not (num <= le):
        raise ConfigError(f"Field '{field_name}' harus <= {le}, dapat {num}")
    return num


def _as_non_empty_str(value: Any, field_name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ConfigError(f"Field '{field_name}' harus berupa string non-kosong")
    return value.strip()


def _as_str_tuple(value: Any, field_name: str) -> tuple[str, ...]:
    if not isinstance(value, list) or not all(
        isinstance(item, str) and item.strip() for item in value
    ):
        raise ConfigError(f"Field '{field_name}' harus berupa list string non-kosong")
    return tuple(item.strip().upper() for item in value)


def load_config(
    path: str | Path = "config.yaml",
    env_path: str | Path | None = ".env",
) -> BotConfig:
    """Load and validate configuration from YAML file and optional .env file."""
    if env_path is not None:
        env_file = Path(env_path)
        if env_file.is_file():
            load_dotenv(dotenv_path=env_file, override=False)

    cfg_path = Path(path)
    if not cfg_path.is_file():
        raise ConfigError(f"File konfigurasi tidak ditemukan: {cfg_path}")

    try:
        raw = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    except yaml.YAMLError as exc:
        raise ConfigError(f"Gagal parse YAML di {cfg_path}: {exc}") from exc

    if not isinstance(raw, dict):
        raise ConfigError(f"Isi {cfg_path} harus berupa mapping YAML di level atas")

    required_top_keys = {
        "mode",
        "execution_target",
        "live_enabled",
        "exchange_id",
        "quote_asset",
        "timezone",
        "starting_equity",
        "scanner",
        "strategy",
        "exit",
        "risk",
        "costs",
        "live",
        "notify",
        "dashboard",
        "logging",
        "paths",
    }
    optional_top_keys = {"llm", "portfolio"}
    unknown = set(raw.keys()) - (required_top_keys | optional_top_keys)
    if unknown:
        keys_str = ", ".join(sorted(unknown))
        raise ConfigError(f"Key tidak dikenal di 'root': {keys_str}")
    missing = required_top_keys - set(raw.keys())
    if missing:
        keys_str = ", ".join(sorted(missing))
        raise ConfigError(f"Key wajib hilang di 'root': {keys_str}")

    try:
        mode = Mode(_as_non_empty_str(raw["mode"], "mode").lower())
    except ValueError as exc:
        raise ConfigError(
            f"Field 'mode' tidak valid: {raw['mode']}. Pilih signal|paper|semi|live"
        ) from exc

    try:
        execution_target = ExecutionTarget(
            _as_non_empty_str(raw["execution_target"], "execution_target").lower()
        )
    except ValueError as exc:
        raise ConfigError(
            f"Field 'execution_target' tidak valid: {raw['execution_target']}. Pilih paper|live"
        ) from exc

    live_enabled = _as_bool(raw["live_enabled"], "live_enabled")
    exchange_id = _as_non_empty_str(raw["exchange_id"], "exchange_id").lower()
    quote_asset = _as_non_empty_str(raw["quote_asset"], "quote_asset").upper()
    timezone_str = _as_non_empty_str(raw["timezone"], "timezone")
    try:
        ZoneInfo(timezone_str)
    except ZoneInfoNotFoundError as exc:
        raise ConfigError(f"Timezone IANA tidak valid: '{timezone_str}'") from exc

    starting_equity = _as_float(raw["starting_equity"], "starting_equity", gt=0.0)

    scanner_raw = _require_mapping(raw, "scanner")
    _reject_unknown_keys(
        "scanner",
        scanner_raw,
        {
            "interval_min",
            "min_change_24h_pct",
            "min_vol_spike_x",
            "min_quote_volume_24h",
            "max_spread_pct",
            "min_depth_usdt_1pct",
            "min_listing_age_days",
            "watchlist_size",
            "blacklist_patterns",
            "stablecoins",
            "leveraged_safe_whitelist",
        },
    )
    scanner_cfg = ScannerConfig(
        interval_min=_as_int(scanner_raw["interval_min"], "scanner.interval_min", min_val=1),
        min_change_24h_pct=_as_float(
            scanner_raw["min_change_24h_pct"], "scanner.min_change_24h_pct", ge=0.0
        ),
        min_vol_spike_x=_as_float(
            scanner_raw["min_vol_spike_x"], "scanner.min_vol_spike_x", gt=0.0
        ),
        min_quote_volume_24h=_as_float(
            scanner_raw["min_quote_volume_24h"], "scanner.min_quote_volume_24h", gt=0.0
        ),
        max_spread_pct=_as_float(
            scanner_raw["max_spread_pct"], "scanner.max_spread_pct", gt=0.0, le=10.0
        ),
        min_depth_usdt_1pct=_as_float(
            scanner_raw["min_depth_usdt_1pct"], "scanner.min_depth_usdt_1pct", ge=0.0
        ),
        min_listing_age_days=_as_int(
            scanner_raw["min_listing_age_days"], "scanner.min_listing_age_days", min_val=0
        ),
        watchlist_size=_as_int(
            scanner_raw["watchlist_size"], "scanner.watchlist_size", min_val=1, max_val=100
        ),
        blacklist_patterns=_as_str_tuple(
            scanner_raw["blacklist_patterns"], "scanner.blacklist_patterns"
        ),
        stablecoins=_as_str_tuple(scanner_raw["stablecoins"], "scanner.stablecoins"),
        leveraged_safe_whitelist=_as_str_tuple(
            scanner_raw["leveraged_safe_whitelist"], "scanner.leveraged_safe_whitelist"
        ),
    )

    strategy_raw = _require_mapping(raw, "strategy")
    strategy_cfg = _parse_strategy_config(
        strategy_raw, scanner_cfg, section_name="strategy", check_scanner_gain=True
    )

    exit_raw = _require_mapping(raw, "exit")
    exit_cfg = _parse_exit_config(exit_raw, sl_min_pct=strategy_cfg.sl_min_pct, section_name="exit")

    # Risk limits must stay strictly positive so risk controls cannot be disabled via config.
    risk_raw = _require_mapping(raw, "risk")
    risk_cfg = _parse_risk_config(risk_raw, section_name="risk")

    costs_raw = _require_mapping(raw, "costs")
    _reject_unknown_keys("costs", costs_raw, {"fee_pct", "slippage_pct"})
    costs_cfg = CostsConfig(
        fee_pct=_as_float(costs_raw["fee_pct"], "costs.fee_pct", ge=0.0, le=5.0),
        slippage_pct=_as_float(costs_raw["slippage_pct"], "costs.slippage_pct", ge=0.0, le=5.0),
    )

    live_raw = _require_mapping(raw, "live")
    _reject_unknown_keys(
        "live",
        live_raw,
        {"max_total_capital_usdt", "max_capital_per_trade_usdt", "use_testnet"},
    )
    max_total_cap = _as_float(
        live_raw["max_total_capital_usdt"], "live.max_total_capital_usdt", gt=0.0
    )
    max_trade_cap = _as_float(
        live_raw["max_capital_per_trade_usdt"], "live.max_capital_per_trade_usdt", gt=0.0
    )
    if max_trade_cap > max_total_cap:
        raise ConfigError(
            "live.max_capital_per_trade_usdt tidak boleh melebihi live.max_total_capital_usdt"
        )
    live_cfg = LiveConfig(
        max_total_capital_usdt=max_total_cap,
        max_capital_per_trade_usdt=max_trade_cap,
        use_testnet=_as_bool(live_raw["use_testnet"], "live.use_testnet"),
    )

    notify_raw = _require_mapping(raw, "notify")
    _reject_unknown_keys("notify", notify_raw, {"desktop", "sound", "telegram_enabled"})
    notify_cfg = NotifyConfig(
        desktop=_as_bool(notify_raw["desktop"], "notify.desktop"),
        sound=_as_bool(notify_raw["sound"], "notify.sound"),
        telegram_enabled=_as_bool(notify_raw["telegram_enabled"], "notify.telegram_enabled"),
    )

    dashboard_raw = _require_mapping(raw, "dashboard")
    _reject_unknown_keys("dashboard", dashboard_raw, {"host", "port"})
    dash_host = _as_non_empty_str(dashboard_raw["host"], "dashboard.host")
    if not dash_host or dash_host not in _ALLOWED_LOCAL_HOSTS:
        raise ConfigError(
            f"dashboard.host harus 127.0.0.1 atau localhost (keamanan lokal), dapat '{dash_host}'"
        )
    dashboard_cfg = DashboardConfig(
        host=dash_host,
        port=_as_int(dashboard_raw["port"], "dashboard.port", min_val=1024, max_val=65535),
    )

    logging_raw = _require_mapping(raw, "logging")
    _reject_unknown_keys("logging", logging_raw, {"level", "max_bytes", "backup_count"})
    log_level = _as_non_empty_str(logging_raw["level"], "logging.level").upper()
    if log_level not in _ALLOWED_LOG_LEVELS:
        raise ConfigError(f"logging.level tidak valid: {log_level}")
    logging_cfg = LoggingConfig(
        level=log_level,
        max_bytes=_as_int(logging_raw["max_bytes"], "logging.max_bytes", min_val=1024),
        backup_count=_as_int(logging_raw["backup_count"], "logging.backup_count", min_val=1),
    )

    paths_raw = _require_mapping(raw, "paths")
    _reject_unknown_keys(
        "paths",
        paths_raw,
        {"db_path", "data_dir", "logs_dir", "reports_dir", "lock_file", "stop_file"},
    )
    paths_cfg = PathsConfig(
        db_path=_as_non_empty_str(paths_raw["db_path"], "paths.db_path"),
        data_dir=_as_non_empty_str(paths_raw["data_dir"], "paths.data_dir"),
        logs_dir=_as_non_empty_str(paths_raw["logs_dir"], "paths.logs_dir"),
        reports_dir=_as_non_empty_str(paths_raw["reports_dir"], "paths.reports_dir"),
        lock_file=_as_non_empty_str(paths_raw["lock_file"], "paths.lock_file"),
        stop_file=_as_non_empty_str(paths_raw["stop_file"], "paths.stop_file"),
    )

    llm_cfg = _parse_llm_config(raw.get("llm"))
    portfolio_cfg = _parse_portfolio_config(raw.get("portfolio"), scanner_cfg, risk_cfg)

    return BotConfig(
        mode=mode,
        execution_target=execution_target,
        live_enabled=live_enabled,
        exchange_id=exchange_id,
        quote_asset=quote_asset,
        timezone=timezone_str,
        starting_equity=starting_equity,
        scanner=scanner_cfg,
        strategy=strategy_cfg,
        exit=exit_cfg,
        risk=risk_cfg,
        costs=costs_cfg,
        live=live_cfg,
        notify=notify_cfg,
        dashboard=dashboard_cfg,
        logging=logging_cfg,
        paths=paths_cfg,
        llm=llm_cfg,
        portfolio=portfolio_cfg,
    )


def _parse_strategy_config(
    strategy_raw: dict[str, Any],
    scanner_cfg: ScannerConfig,
    *,
    section_name: str = "strategy",
    check_scanner_gain: bool = True,
) -> StrategyConfig:
    _reject_unknown_keys(
        section_name,
        strategy_raw,
        {
            "tf_signal",
            "tf_confirm",
            "pump_vol_x",
            "dry_candles",
            "dry_ratio_max",
            "pullback_min",
            "pullback_max",
            "trend_filter",
            "max_24h_gain_pct",
            "cooldown_after_sl_hours",
        },
        optional_keys={
            "name",
            "entry_len",
            "atr_sl_mult",
            "sl_min_pct",
            "regime_symbol",
            "regime_tf",
            "regime_slope_bars",
            "rs_lookback_bars",
        },
    )
    strat_name = _as_non_empty_str(
        strategy_raw.get("name", "three_phase"), f"{section_name}.name"
    ).lower()
    if strat_name not in _ALLOWED_STRATEGY_NAMES:
        raise ConfigError(
            f"{section_name}.name tidak valid: {strat_name}. "
            f"Pilih: {sorted(_ALLOWED_STRATEGY_NAMES)}"
        )

    tf_signal = _as_non_empty_str(strategy_raw["tf_signal"], f"{section_name}.tf_signal")
    tf_confirm = _as_non_empty_str(strategy_raw["tf_confirm"], f"{section_name}.tf_confirm")
    try:
        sig_sec = parse_timeframe_seconds(tf_signal)
        conf_sec = parse_timeframe_seconds(tf_confirm)
    except ValueError as exc:
        raise ConfigError(str(exc)) from exc
    if sig_sec >= conf_sec:
        raise ConfigError(
            f"{section_name}.tf_signal ({tf_signal}) harus lebih kecil "
            f"dari tf_confirm ({tf_confirm})"
        )

    raw_regime_sym = strategy_raw.get("regime_symbol", "")
    if raw_regime_sym is None:
        raw_regime_sym = ""
    if not isinstance(raw_regime_sym, str):
        raise ConfigError(f"Field '{section_name}.regime_symbol' harus berupa string (atau kosong)")
    regime_symbol = raw_regime_sym.strip().upper()

    regime_tf = _as_non_empty_str(strategy_raw.get("regime_tf", "1d"), f"{section_name}.regime_tf")
    try:
        parse_timeframe_seconds(regime_tf)
    except ValueError as exc:
        raise ConfigError(f"{section_name}.regime_tf tidak valid: {exc}") from exc

    regime_slope_bars = _as_int(
        strategy_raw.get("regime_slope_bars", 0), f"{section_name}.regime_slope_bars", min_val=0
    )
    rs_lookback_bars = _as_int(
        strategy_raw.get("rs_lookback_bars", 0), f"{section_name}.rs_lookback_bars", min_val=0
    )
    if (regime_slope_bars > 0 or rs_lookback_bars > 0) and not regime_symbol:
        raise ConfigError(
            f"{section_name}.regime_symbol wajib diisi jika "
            "regime_slope_bars > 0 atau rs_lookback_bars > 0"
        )
    if rs_lookback_bars > 0 and tf_confirm != regime_tf:
        raise ConfigError(
            f"{section_name}.tf_confirm ({tf_confirm}) harus sama dengan "
            f"{section_name}.regime_tf ({regime_tf}) saat rs_lookback_bars > 0 "
            "agar perbandingan RS sebanding"
        )

    pullback_min = _as_float(
        strategy_raw["pullback_min"], f"{section_name}.pullback_min", gt=0.0, le=0.95
    )
    pullback_max = _as_float(
        strategy_raw["pullback_max"], f"{section_name}.pullback_max", gt=0.0, le=0.99
    )
    if pullback_min >= pullback_max:
        raise ConfigError(f"{section_name}.pullback_min harus < {section_name}.pullback_max")

    try:
        trend_filter = TrendFilter(
            _as_non_empty_str(strategy_raw["trend_filter"], f"{section_name}.trend_filter").lower()
        )
    except ValueError as exc:
        raise ConfigError(
            f"{section_name}.trend_filter tidak valid: {strategy_raw['trend_filter']}. "
            "Pilih ema21|vwap"
        ) from exc

    max_24h_gain_pct = _as_float(
        strategy_raw["max_24h_gain_pct"], f"{section_name}.max_24h_gain_pct", gt=0.0
    )
    if check_scanner_gain and max_24h_gain_pct < scanner_cfg.min_change_24h_pct:
        raise ConfigError(
            f"{section_name}.max_24h_gain_pct tidak boleh lebih kecil "
            "dari scanner.min_change_24h_pct"
        )

    sl_min_pct = _as_float(
        strategy_raw.get("sl_min_pct", 0.0), f"{section_name}.sl_min_pct", ge=0.0
    )
    return StrategyConfig(
        tf_signal=tf_signal,
        tf_confirm=tf_confirm,
        pump_vol_x=_as_float(strategy_raw["pump_vol_x"], f"{section_name}.pump_vol_x", gt=1.0),
        dry_candles=_as_int(strategy_raw["dry_candles"], f"{section_name}.dry_candles", min_val=1),
        dry_ratio_max=_as_float(
            strategy_raw["dry_ratio_max"], f"{section_name}.dry_ratio_max", gt=0.0, le=1.0
        ),
        pullback_min=pullback_min,
        pullback_max=pullback_max,
        trend_filter=trend_filter,
        max_24h_gain_pct=max_24h_gain_pct,
        cooldown_after_sl_hours=_as_float(
            strategy_raw["cooldown_after_sl_hours"],
            f"{section_name}.cooldown_after_sl_hours",
            ge=0.0,
        ),
        name=strat_name,
        entry_len=_as_int(
            strategy_raw.get("entry_len", 30), f"{section_name}.entry_len", min_val=5
        ),
        atr_sl_mult=_as_float(
            strategy_raw.get("atr_sl_mult", 2.5), f"{section_name}.atr_sl_mult", gt=0.0, le=20.0
        ),
        sl_min_pct=sl_min_pct,
        regime_symbol=regime_symbol,
        regime_tf=regime_tf,
        regime_slope_bars=regime_slope_bars,
        rs_lookback_bars=rs_lookback_bars,
    )


def _parse_exit_config(
    exit_raw: dict[str, Any],
    *,
    sl_min_pct: float,
    section_name: str = "exit",
) -> ExitConfig:
    _reject_unknown_keys(
        section_name,
        exit_raw,
        {
            "sl_max_pct",
            "tp1_pct",
            "tp1_fraction",
            "trailing_pct",
            "time_stop_hours",
            "time_stop_min_gain_pct",
            "emergency_vol_x",
        },
        optional_keys={"donchian_exit_len"},
    )
    sl_max_pct = _as_float(exit_raw["sl_max_pct"], f"{section_name}.sl_max_pct", gt=0.0, le=50.0)
    if sl_min_pct >= sl_max_pct:
        raise ConfigError(
            f"sl_min_pct ({sl_min_pct}) harus lebih kecil dari "
            f"{section_name}.sl_max_pct ({sl_max_pct})"
        )
    donchian_exit_len = _as_int(
        exit_raw.get("donchian_exit_len", 0), f"{section_name}.donchian_exit_len", min_val=0
    )
    if donchian_exit_len == 1:
        raise ConfigError(f"{section_name}.donchian_exit_len harus 0 (nonaktif) atau >= 2")

    return ExitConfig(
        sl_max_pct=sl_max_pct,
        tp1_pct=_as_float(exit_raw["tp1_pct"], f"{section_name}.tp1_pct", gt=0.0),
        tp1_fraction=_as_float(
            exit_raw["tp1_fraction"], f"{section_name}.tp1_fraction", gt=0.0, le=1.0
        ),
        trailing_pct=_as_float(
            exit_raw["trailing_pct"], f"{section_name}.trailing_pct", gt=0.0, le=50.0
        ),
        time_stop_hours=_as_float(
            exit_raw["time_stop_hours"], f"{section_name}.time_stop_hours", gt=0.0
        ),
        time_stop_min_gain_pct=_as_float(
            exit_raw["time_stop_min_gain_pct"], f"{section_name}.time_stop_min_gain_pct", ge=0.0
        ),
        emergency_vol_x=_as_float(
            exit_raw["emergency_vol_x"], f"{section_name}.emergency_vol_x", gt=1.0
        ),
        donchian_exit_len=donchian_exit_len,
    )


def _parse_risk_config(risk_raw: dict[str, Any], *, section_name: str = "risk") -> RiskConfig:
    _reject_unknown_keys(
        section_name,
        risk_raw,
        {
            "risk_per_trade_pct",
            "max_positions",
            "max_exposure_per_coin_pct",
            "daily_loss_limit_pct",
            "max_consecutive_sl",
            "max_drawdown_pct",
            "max_slippage_pct",
            "order_timeout_sec",
        },
    )
    return RiskConfig(
        risk_per_trade_pct=_as_float(
            risk_raw["risk_per_trade_pct"], f"{section_name}.risk_per_trade_pct", gt=0.0, le=20.0
        ),
        max_positions=_as_int(
            risk_raw["max_positions"], f"{section_name}.max_positions", min_val=1
        ),
        max_exposure_per_coin_pct=_as_float(
            risk_raw["max_exposure_per_coin_pct"],
            f"{section_name}.max_exposure_per_coin_pct",
            gt=0.0,
            le=100.0,
        ),
        daily_loss_limit_pct=_as_float(
            risk_raw["daily_loss_limit_pct"],
            f"{section_name}.daily_loss_limit_pct",
            gt=0.0,
            le=100.0,
        ),
        max_consecutive_sl=_as_int(
            risk_raw["max_consecutive_sl"], f"{section_name}.max_consecutive_sl", min_val=1
        ),
        max_drawdown_pct=_as_float(
            risk_raw["max_drawdown_pct"], f"{section_name}.max_drawdown_pct", gt=0.0, le=100.0
        ),
        max_slippage_pct=_as_float(
            risk_raw["max_slippage_pct"], f"{section_name}.max_slippage_pct", gt=0.0, le=20.0
        ),
        order_timeout_sec=_as_int(
            risk_raw["order_timeout_sec"], f"{section_name}.order_timeout_sec", min_val=1
        ),
    )


def _parse_slot_scanner_filter(
    raw: Any,
    section_name: str,
) -> SlotScannerFilter | None:
    if raw is None:
        return None
    if not isinstance(raw, dict):
        raise ConfigError(f"{section_name}.scanner_filter harus berupa mapping/object YAML")
    allowed_keys = {
        "min_quote_volume_24h",
        "min_change_24h_pct",
        "min_vol_spike_x",
        "max_spread_pct",
        "min_depth_usdt_1pct",
    }
    unknown = set(raw.keys()) - allowed_keys
    if unknown:
        raise ConfigError(
            f"Key tidak dikenal di '{section_name}.scanner_filter': {', '.join(sorted(unknown))}"
        )

    return SlotScannerFilter(
        min_quote_volume_24h=(
            _as_float(
                raw["min_quote_volume_24h"],
                f"{section_name}.scanner_filter.min_quote_volume_24h",
                gt=0.0,
            )
            if raw.get("min_quote_volume_24h") is not None
            else None
        ),
        min_change_24h_pct=(
            _as_float(
                raw["min_change_24h_pct"],
                f"{section_name}.scanner_filter.min_change_24h_pct",
                gt=0.0,
            )
            if raw.get("min_change_24h_pct") is not None
            else None
        ),
        min_vol_spike_x=(
            _as_float(
                raw["min_vol_spike_x"], f"{section_name}.scanner_filter.min_vol_spike_x", gt=1.0
            )
            if raw.get("min_vol_spike_x") is not None
            else None
        ),
        max_spread_pct=(
            _as_float(
                raw["max_spread_pct"], f"{section_name}.scanner_filter.max_spread_pct", gt=0.0
            )
            if raw.get("max_spread_pct") is not None
            else None
        ),
        min_depth_usdt_1pct=(
            _as_float(
                raw["min_depth_usdt_1pct"],
                f"{section_name}.scanner_filter.min_depth_usdt_1pct",
                gt=0.0,
            )
            if raw.get("min_depth_usdt_1pct") is not None
            else None
        ),
    )


def _parse_portfolio_config(
    portfolio_raw: Any,
    scanner_cfg: ScannerConfig,
    default_risk: RiskConfig,
) -> tuple[PortfolioStrategyConfig, ...]:
    if portfolio_raw is None:
        return ()
    if not isinstance(portfolio_raw, list):
        raise ConfigError("Bagian 'portfolio' harus berupa list strategi YAML")
    if len(portfolio_raw) == 0:
        return ()

    seen_ids: set[str] = set()
    slots: list[PortfolioStrategyConfig] = []
    for idx, entry in enumerate(portfolio_raw):
        sec = f"portfolio[{idx}]"
        if not isinstance(entry, dict):
            raise ConfigError(f"{sec} harus berupa mapping/object YAML")
        _reject_unknown_keys(
            sec,
            entry,
            {"strategy_id", "universe_type", "strategy", "exit"},
            optional_keys={"enabled", "fixed_symbols", "risk", "scanner_filter"},
        )
        strategy_id = _as_non_empty_str(entry["strategy_id"], f"{sec}.strategy_id").lower()
        if not _STRATEGY_ID_RE.match(strategy_id):
            raise ConfigError(
                f"{sec}.strategy_id tidak valid: '{strategy_id}'. "
                "Gunakan huruf kecil, angka, '_' atau '-' (maks 64 karakter)."
            )
        if strategy_id in seen_ids:
            raise ConfigError(f"Duplikat portfolio strategy_id: '{strategy_id}'")
        seen_ids.add(strategy_id)

        enabled = _as_bool(entry.get("enabled", True), f"{sec}.enabled")
        universe_type = _as_non_empty_str(entry["universe_type"], f"{sec}.universe_type").lower()
        if universe_type not in _ALLOWED_UNIVERSE_TYPES:
            raise ConfigError(
                f"{sec}.universe_type tidak valid: '{universe_type}'. "
                f"Pilih: {sorted(_ALLOWED_UNIVERSE_TYPES)}"
            )

        raw_fixed = entry.get("fixed_symbols", [])
        if raw_fixed is None:
            raw_fixed = []
        fixed_symbols = _as_str_tuple(raw_fixed, f"{sec}.fixed_symbols")
        if universe_type in {"fixed", "hybrid"}:
            if len(fixed_symbols) == 0:
                raise ConfigError(
                    f"{sec}.fixed_symbols wajib diisi minimal 1 pair "
                    f"jika universe_type='{universe_type}'"
                )
            for sym in fixed_symbols:
                if "/" not in sym:
                    raise ConfigError(
                        f"{sec}.fixed_symbols berisi simbol tidak valid: '{sym}' "
                        "(gunakan format BASE/QUOTE)"
                    )

        strat_map = _require_mapping(entry, "strategy")
        sub_strategy = _parse_strategy_config(
            strat_map,
            scanner_cfg,
            section_name=f"{sec}.strategy",
            check_scanner_gain=(universe_type in {"scanner_watchlist", "hybrid"}),
        )
        exit_map = _require_mapping(entry, "exit")
        sub_exit = _parse_exit_config(
            exit_map, sl_min_pct=sub_strategy.sl_min_pct, section_name=f"{sec}.exit"
        )
        if "risk" in entry and entry["risk"] is not None:
            risk_map = _require_mapping(entry, "risk")
            sub_risk = _parse_risk_config(risk_map, section_name=f"{sec}.risk")
        else:
            sub_risk = default_risk
        scanner_filter = _parse_slot_scanner_filter(entry.get("scanner_filter"), sec)

        frozen_hash = compute_frozen_config_hash(
            strategy_id=strategy_id,
            universe_type=universe_type,
            fixed_symbols=fixed_symbols,
            strategy=sub_strategy,
            exit_cfg=sub_exit,
            risk=sub_risk,
        )
        slots.append(
            PortfolioStrategyConfig(
                strategy_id=strategy_id,
                enabled=enabled,
                universe_type=universe_type,
                fixed_symbols=fixed_symbols,
                strategy=sub_strategy,
                exit=sub_exit,
                risk=sub_risk,
                frozen_config_hash=frozen_hash,
                scanner_filter=scanner_filter,
            )
        )
    return tuple(slots)


def _as_str_allow_empty(value: Any, field_name: str) -> str:
    if value is None:
        return ""
    if not isinstance(value, str):
        raise ConfigError(f"Field '{field_name}' harus berupa string")
    return value.strip()


def _parse_llm_config(llm_raw: Any) -> LLMConfig:
    if llm_raw is None:
        return LLMConfig()
    if not isinstance(llm_raw, dict):
        raise ConfigError("Bagian 'llm' harus berupa mapping/object YAML")

    allowed_llm_keys = {
        "enabled",
        "role",
        "provider",
        "base_url",
        "model",
        "api_key_env",
        "timeout_sec",
        "max_retries",
        "temperature",
        "max_calls_per_hour",
        "daily_budget_usd",
        "price_per_1m_input",
        "price_per_1m_output",
        "fallback_providers",
    }
    unknown = set(llm_raw.keys()) - allowed_llm_keys
    if unknown:
        raise ConfigError(f"Key tidak dikenal di 'llm': {', '.join(sorted(unknown))}")

    enabled = _as_bool(llm_raw.get("enabled", False), "llm.enabled")
    role = _as_non_empty_str(llm_raw.get("role", "advisor"), "llm.role").lower()
    if role not in _ALLOWED_LLM_ROLES:
        raise ConfigError(f"llm.role tidak valid: {role}. Pilih advisor|strategy")

    provider = _as_non_empty_str(
        llm_raw.get("provider", "openai_compatible"), "llm.provider"
    ).lower()
    if provider not in _ALLOWED_LLM_PROVIDERS:
        raise ConfigError(
            f"llm.provider tidak valid: {provider}. Pilih openai_compatible|anthropic|gemini|local"
        )

    base_url = _as_str_allow_empty(llm_raw.get("base_url", ""), "llm.base_url")
    model = _as_str_allow_empty(llm_raw.get("model", ""), "llm.model")
    api_key_env = _as_str_allow_empty(llm_raw.get("api_key_env", "LLM_API_KEY"), "llm.api_key_env")
    timeout_sec = _as_float(llm_raw.get("timeout_sec", 10.0), "llm.timeout_sec", gt=0.0)
    max_retries = _as_int(llm_raw.get("max_retries", 2), "llm.max_retries", min_val=0)
    temperature = _as_float(llm_raw.get("temperature", 0.1), "llm.temperature", ge=0.0, le=2.0)
    max_calls_per_hour = _as_int(
        llm_raw.get("max_calls_per_hour", 60), "llm.max_calls_per_hour", min_val=1
    )
    daily_budget_usd = _as_float(
        llm_raw.get("daily_budget_usd", 1.0), "llm.daily_budget_usd", ge=0.0
    )
    price_in = _as_float(llm_raw.get("price_per_1m_input", 0.0), "llm.price_per_1m_input", ge=0.0)
    price_out = _as_float(
        llm_raw.get("price_per_1m_output", 0.0), "llm.price_per_1m_output", ge=0.0
    )

    fb_raw = llm_raw.get("fallback_providers", [])
    if not isinstance(fb_raw, list):
        raise ConfigError("Field 'llm.fallback_providers' harus berupa list")
    fb_keys = {
        "provider",
        "base_url",
        "model",
        "api_key_env",
        "price_per_1m_input",
        "price_per_1m_output",
    }
    fallbacks: list[LLMProviderConfig] = []
    for idx, entry in enumerate(fb_raw):
        if not isinstance(entry, dict):
            raise ConfigError(f"llm.fallback_providers[{idx}] harus berupa mapping")
        unk_fb = set(entry.keys()) - fb_keys
        if unk_fb:
            raise ConfigError(
                f"Key tidak dikenal di 'llm.fallback_providers[{idx}]': {', '.join(sorted(unk_fb))}"
            )
        if "provider" not in entry:
            raise ConfigError(f"Key wajib hilang di 'llm.fallback_providers[{idx}]': provider")
        fb_prov = _as_non_empty_str(
            entry["provider"], f"llm.fallback_providers[{idx}].provider"
        ).lower()
        if fb_prov not in _ALLOWED_LLM_PROVIDERS:
            raise ConfigError(f"llm.fallback_providers[{idx}].provider tidak valid: {fb_prov}")
        fallbacks.append(
            LLMProviderConfig(
                provider=fb_prov,
                base_url=_as_str_allow_empty(entry.get("base_url", ""), "fallback.base_url"),
                model=_as_str_allow_empty(entry.get("model", ""), "fallback.model"),
                api_key_env=_as_str_allow_empty(
                    entry.get("api_key_env", "LLM_API_KEY"), "fallback.api_key_env"
                ),
                price_per_1m_input=_as_float(
                    entry.get("price_per_1m_input", 0.0), "fallback.price_per_1m_input", ge=0.0
                ),
                price_per_1m_output=_as_float(
                    entry.get("price_per_1m_output", 0.0), "fallback.price_per_1m_output", ge=0.0
                ),
            )
        )

    return LLMConfig(
        enabled=enabled,
        role=role,
        provider=provider,
        base_url=base_url,
        model=model,
        api_key_env=api_key_env,
        timeout_sec=timeout_sec,
        max_retries=max_retries,
        temperature=temperature,
        max_calls_per_hour=max_calls_per_hour,
        daily_budget_usd=daily_budget_usd,
        price_per_1m_input=price_in,
        price_per_1m_output=price_out,
        fallback_providers=tuple(fallbacks),
    )


def load_exchange_credentials(use_testnet: bool = False) -> dict[str, str]:
    """Read exchange credentials strictly from environment variables (never hardcoded)."""
    if use_testnet:
        api_key = os.environ.get("TESTNET_API_KEY", "").strip()
        secret = os.environ.get("TESTNET_API_SECRET", "").strip()
        password = os.environ.get("TESTNET_API_PASSWORD", "").strip()
    else:
        api_key = os.environ.get("EXCHANGE_API_KEY", "").strip()
        secret = os.environ.get("EXCHANGE_API_SECRET", "").strip()
        password = os.environ.get("EXCHANGE_API_PASSWORD", "").strip()

    creds: dict[str, str] = {}
    if api_key:
        creds["apiKey"] = api_key
    if secret:
        creds["secret"] = secret
    if password:
        creds["password"] = password
    return creds


def check_live_safeguards(
    config: BotConfig,
    cli_ack_risk: bool,
    confirmation_text: str | None,
) -> None:
    """Enforce mandatory multi-factor safeguards before permitting live trading mode."""
    if not config.live_enabled:
        raise LiveSafetyError(
            "Mode live ditolak: config.live_enabled bernilai false. "
            "Set live_enabled: true secara eksplisit jika benar-benar ingin mengaktifkan."
        )
    if not cli_ack_risk:
        raise LiveSafetyError(
            "Mode live ditolak: flag CLI --i-understand-the-risk wajib disertakan."
        )
    if confirmation_text != "LIVE":
        raise LiveSafetyError("Mode live ditolak: konfirmasi ketik persis 'LIVE' tidak terpenuhi.")
