"""Offline tests for v3 Step 2: dual-strategy forward portfolio, config hash, and gap recovery."""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pandas as pd
import pytest
import yaml

from src.core.clock import FixedClock
from src.core.config import load_config
from src.core.errors import ConfigError
from src.core.models import FirstTouch, Mode
from src.data.cache import OHLCV_COLUMNS, OHLCVCache
from src.exchange.client import ExchangeClient
from src.notify.service import NotificationService
from src.storage.database import Database
from src.storage.repository import BaseRepository
from src.tracker.repository import SignalRepository
from src.tracker.signal_runner import SignalModeRunner
from tests.test_trend_breakout import _build_synthetic_trend_dfs

_REPO_ROOT = Path(__file__).resolve().parent.parent


def _load_portfolio_raw() -> dict[str, Any]:
    return yaml.safe_load(
        (_REPO_ROOT / "config.portfolio.example.yaml").read_text(encoding="utf-8")
    )


def _write_cfg(tmp_path: Path, raw: dict[str, Any], name: str = "portfolio.yaml") -> Path:
    raw["paths"] = {
        "db_path": str(tmp_path / "data" / "bot.db"),
        "data_dir": str(tmp_path / "data" / "ohlcv"),
        "logs_dir": str(tmp_path / "logs"),
        "reports_dir": str(tmp_path / "reports"),
        "lock_file": str(tmp_path / "data" / "bot.lock"),
        "stop_file": str(tmp_path / "STOP"),
    }
    p = tmp_path / name
    p.write_text(yaml.safe_dump(raw), encoding="utf-8")
    return p


def _build_valid_3phase_1h_4h(end_close_ms: int) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Build valid 1h/4h 3-phase pullback + bullish BTC 4h aligned to end_close_ms."""
    step_1h = 3_600_000
    step_4h = 4 * step_1h
    last_1h_open = end_close_ms - step_1h
    start_1h = last_1h_open - 78 * step_1h

    rows_1h: list[list[float]] = []
    for i in range(79):
        ts = start_1h + i * step_1h
        if i < 70:
            rows_1h.append([float(ts), 111.8, 112.5, 111.2, 112.0, 200.0])
        elif i < 75:
            rows_1h.append([float(ts), 111.5, 112.2, 110.0, 112.0, 200.0])
        elif i == 75:
            # Peak P: huge volume spike, high=122.0, low_awal=110.0 -> H=12.0
            rows_1h.append([float(ts), 112.0, 122.0, 111.5, 120.0, 10_000.0])
        elif i == 76:
            rows_1h.append([float(ts), 119.5, 120.5, 119.0, 119.8, 4_500.0])
        elif i == 77:
            # Pullback low=117.8 -> retrace 0.35 in [0.20, 0.55]
            rows_1h.append([float(ts), 119.0, 119.6, 117.8, 118.7, 4_200.0])
        else:
            # Bar 78: higher low, vol 4100 <= 0.6*10000 (dry) AND >= 3.0x prior 20-bar avg (~1105)
            rows_1h.append([float(ts), 118.5, 119.5, 118.4, 119.2, 4_100.0])
    df_1h = pd.DataFrame(rows_1h, columns=list(OHLCV_COLUMNS))

    last_4h_open = end_close_ms - step_4h
    start_4h = last_4h_open - 69 * step_4h
    rows_4h_conf: list[list[float]] = []
    rows_4h_btc: list[list[float]] = []
    for j in range(70):
        ts = start_4h + j * step_4h
        c = 98.0 + j * 0.12
        rows_4h_conf.append([float(ts), c - 0.2, c + 0.5, c - 0.5, c, 10_000.0])
        bc = 50_000.0 + j * 120.0
        rows_4h_btc.append([float(ts), bc - 50.0, bc + 150.0, bc - 150.0, bc, 50_000.0])
    df_4h_conf = pd.DataFrame(rows_4h_conf, columns=list(OHLCV_COLUMNS))
    df_4h_btc = pd.DataFrame(rows_4h_btc, columns=list(OHLCV_COLUMNS))
    return df_1h, df_4h_conf, df_4h_btc


def test_portfolio_example_matches_frozen_params_yaml_exactly() -> None:
    cfg = load_config(_REPO_ROOT / "config.portfolio.example.yaml", env_path=None)
    frozen = yaml.safe_load(
        (_REPO_ROOT / "docs" / "frozen_params.yaml").read_text(encoding="utf-8")
    )

    # Safety defaults preserved
    assert cfg.mode == Mode.SIGNAL
    assert cfg.live_enabled is False
    assert cfg.llm.enabled is False
    assert cfg.scanner.interval_min == 5
    assert cfg.costs.fee_pct == pytest.approx(0.1)
    assert cfg.costs.slippage_pct == pytest.approx(0.3)

    assert len(cfg.portfolio) == 2
    by_id = {slot.strategy_id: slot for slot in cfg.portfolio}
    assert set(by_id.keys()) == {"three_phase_v2", "trend_breakout_v1"}

    # Check Strategi A (three_phase_v2) parity with docs/frozen_params.yaml
    fa = frozen["strategies"]["three_phase_v2"]
    sa = by_id["three_phase_v2"]
    assert sa.enabled is True
    assert sa.universe_type == "scanner_watchlist"
    assert sa.strategy.name == fa["params"]["name"]
    assert sa.strategy.tf_signal == fa["params"]["tf_signal"]
    assert sa.strategy.tf_confirm == fa["params"]["tf_confirm"]
    assert sa.strategy.pump_vol_x == pytest.approx(fa["params"]["pump_vol_x"])
    assert sa.strategy.dry_candles == fa["params"]["dry_candles"]
    assert sa.strategy.dry_ratio_max == pytest.approx(fa["params"]["dry_ratio_max"])
    assert sa.strategy.pullback_min == pytest.approx(fa["params"]["pullback_min"])
    assert sa.strategy.pullback_max == pytest.approx(fa["params"]["pullback_max"])
    assert sa.strategy.atr_sl_mult == pytest.approx(fa["params"]["atr_sl_mult"])
    assert sa.strategy.sl_min_pct == pytest.approx(fa["params"]["sl_min_pct"])
    assert sa.strategy.regime_symbol == fa["params"]["regime_symbol"]
    assert sa.strategy.regime_tf == fa["params"]["regime_tf"]
    assert sa.exit.sl_max_pct == pytest.approx(fa["exit"]["sl_max_pct"])
    assert sa.exit.tp1_pct == pytest.approx(fa["exit"]["tp1_pct"])
    assert sa.exit.trailing_pct == pytest.approx(fa["exit"]["trailing_pct"])
    assert sa.exit.donchian_exit_len == fa["exit"]["donchian_exit_len"]
    assert sa.risk.risk_per_trade_pct == pytest.approx(fa["risk"]["risk_per_trade_pct"])
    assert sa.risk.max_positions == fa["risk"]["max_positions"]
    assert sa.risk.max_exposure_per_coin_pct == pytest.approx(
        fa["risk"]["max_exposure_per_coin_pct"]
    )
    assert sa.risk.max_drawdown_pct == pytest.approx(fa["risk"]["max_drawdown_pct"])

    # Check Strategi B (trend_breakout_v1) parity with docs/frozen_params.yaml
    fb = frozen["strategies"]["trend_breakout_v1"]
    sb = by_id["trend_breakout_v1"]
    assert sb.enabled is True
    assert sb.universe_type == "fixed"
    assert list(sb.fixed_symbols) == list(fb["universe_symbols"])
    assert len(sb.fixed_symbols) == 12
    assert sb.strategy.name == fb["params"]["name"]
    assert sb.strategy.tf_signal == fb["params"]["tf_signal"]
    assert sb.strategy.tf_confirm == fb["params"]["tf_confirm"]
    assert sb.strategy.entry_len == fb["params"]["entry_len"]
    assert sb.strategy.atr_sl_mult == pytest.approx(fb["params"]["atr_sl_mult"])
    assert sb.strategy.sl_min_pct == pytest.approx(fb["params"]["sl_min_pct"])
    assert sb.strategy.regime_symbol == fb["params"]["regime_symbol"]
    assert sb.strategy.regime_tf == fb["params"]["regime_tf"]
    assert sb.strategy.regime_slope_bars == fb["params"]["regime_slope_bars"]
    assert sb.strategy.rs_lookback_bars == fb["params"]["rs_lookback_bars"]
    assert sb.exit.sl_max_pct == pytest.approx(fb["exit"]["sl_max_pct"])
    assert sb.exit.donchian_exit_len == fb["exit"]["donchian_exit_len"]
    assert sb.risk.risk_per_trade_pct == pytest.approx(fb["risk"]["risk_per_trade_pct"])
    assert sb.risk.max_positions == fb["risk"]["max_positions"]
    assert sb.risk.max_drawdown_pct == pytest.approx(fb["risk"]["max_drawdown_pct"])

    # Deterministic 16-hex frozen_config_hash
    cfg_reload = load_config(_REPO_ROOT / "config.portfolio.example.yaml", env_path=None)
    assert len(sa.frozen_config_hash) == 16
    assert len(sb.frozen_config_hash) == 16
    assert sa.frozen_config_hash != sb.frozen_config_hash
    assert sa.frozen_config_hash == cfg_reload.portfolio[0].frozen_config_hash
    assert sb.frozen_config_hash == cfg_reload.portfolio[1].frozen_config_hash


def test_portfolio_config_validation_rejects_malformed_slots(tmp_path: Path) -> None:
    # 1. Duplicate strategy_id
    raw1 = _load_portfolio_raw()
    raw1["portfolio"][1]["strategy_id"] = "three_phase_v2"
    with pytest.raises(ConfigError, match="Duplikat"):
        load_config(_write_cfg(tmp_path, raw1, "dup.yaml"), env_path=None)

    # 2. Invalid universe_type
    raw2 = _load_portfolio_raw()
    raw2["portfolio"][0]["universe_type"] = "magic_list"
    with pytest.raises(ConfigError, match="universe_type"):
        load_config(_write_cfg(tmp_path, raw2, "univ.yaml"), env_path=None)

    # 3. Fixed universe with empty fixed_symbols
    raw3 = _load_portfolio_raw()
    raw3["portfolio"][1]["fixed_symbols"] = []
    with pytest.raises(ConfigError, match="fixed_symbols"):
        load_config(_write_cfg(tmp_path, raw3, "empty_fixed.yaml"), env_path=None)

    # 4. Fixed universe with malformed symbol (missing '/')
    raw4 = _load_portfolio_raw()
    raw4["portfolio"][1]["fixed_symbols"] = ["SOLUSDT"]
    with pytest.raises(ConfigError, match="fixed_symbols"):
        load_config(_write_cfg(tmp_path, raw4, "bad_sym.yaml"), env_path=None)


def test_dual_strategy_portfolio_signal_runner_and_gap_recovery(tmp_path: Path) -> None:
    """Verify both strategies run side-by-side without colliding, plus sleep gap detection."""
    raw = _load_portfolio_raw()
    # Narrow trend_breakout_v1 fixed universe to SOL/USDT for crisp offline test
    raw["portfolio"][1]["fixed_symbols"] = ["SOL/USDT"]
    cfg = load_config(_write_cfg(tmp_path, raw), env_path=None)

    # Build aligned datasets ending at bar 80 close of 4h breakout
    df_4h_tb, df_1d_tb, df_btc_1d = _build_synthetic_trend_dfs(bullish_regime=True)
    step_4h = 4 * 3600 * 1000
    bar80_close_ms = int(df_4h_tb["timestamp"].iloc[80]) + step_4h
    df_4h_tb_live = df_4h_tb.iloc[:81].copy()

    # Build 1h/4h 3-phase pullback on SOL/USDT ending at exact same bar80_close_ms
    df_1h_3p, _df_4h_3p_conf, df_btc_4h = _build_valid_3phase_1h_4h(bar80_close_ms)

    # 5m forward outcome candles after bar80_close_ms (price rallies to hit TP1 cleanly)
    bars_5m: list[list[float]] = []
    for k in range(100):
        ts = bar80_close_ms + k * 300_000
        high = 135.0 if k == 4 else 118.0
        bars_5m.append([float(ts), 116.0, high, 115.0, 120.0, 500.0])

    class _DualPortfolioFakeEx:
        precisionMode = 2
        has = {"fetchTickers": True, "fetchOHLCV": True, "fetchOrderBook": True}
        markets: dict[str, Any] = {
            "SOL/USDT": {
                "symbol": "SOL/USDT",
                "base": "SOL",
                "quote": "USDT",
                "spot": True,
                "active": True,
                "precision": {"price": 4, "amount": 2},
                "limits": {"amount": {"min": 0.1}, "cost": {"min": 10.0}},
                "info": {"status": "TRADING"},
            }
        }

        def load_markets(self, reload: bool = False) -> dict[str, Any]:
            return self.markets

        def fetch_tickers(self, symbols: list[str] | None = None) -> dict[str, Any]:
            return {
                "SOL/USDT": {
                    "last": 119.2,
                    "percentage": 22.0,
                    "quoteVolume": 35_000_000.0,
                }
            }

        def fetch_order_book(self, symbol: str, limit: int = 50) -> dict[str, Any]:
            return {
                "bids": [[119.15, 600.0]],
                "asks": [[119.25, 600.0]],
            }

        def fetch_ohlcv(
            self,
            symbol: str,
            timeframe: str = "1h",
            since: int | None = None,
            limit: int | None = None,
        ) -> list[list[float]]:
            now_cap = clock.now_ms()
            if symbol == "BTC/USDT" and timeframe == "4h":
                rows = df_btc_4h.values.tolist()
            elif symbol == "BTC/USDT" and timeframe == "1d":
                rows = [r for r in df_btc_1d.values.tolist() if int(r[0]) <= now_cap]
            elif symbol == "SOL/USDT" and timeframe == "1h":
                rows = df_1h_3p.values.tolist()
            elif symbol == "SOL/USDT" and timeframe == "4h":
                rows = df_4h_tb_live.values.tolist()
            elif symbol == "SOL/USDT" and timeframe == "1d":
                rows = [r for r in df_1d_tb.values.tolist() if int(r[0]) <= now_cap]
            elif symbol == "SOL/USDT" and timeframe == "5m":
                rows = [r for r in bars_5m if int(r[0]) <= now_cap]
            else:
                rows = []
            if since is not None:
                rows = [r for r in rows if int(r[0]) >= since]
            return rows[-limit:] if limit else rows

    db = Database(cfg.paths.db_path)
    db.init_db()
    cache = OHLCVCache(cfg.paths.data_dir)
    clock = FixedClock(datetime.fromtimestamp(bar80_close_ms / 1000.0, tz=UTC))
    client = ExchangeClient("okx", ccxt_exchange=_DualPortfolioFakeEx(), clock=clock)
    notifier = NotificationService(db, cfg, notifiers=[], clock=clock)
    runner = SignalModeRunner(cfg, client, db, cache, notifier=notifier, clock=clock)

    # Cycle 1: BOTH strategies fire on SOL/USDT side-by-side without blocking each other!
    res1 = runner.run_once()
    assert res1.halted is False
    assert res1.gap_detected_sec is None
    assert res1.watchlist_size == 1
    assert res1.exchange_id == cfg.exchange_id
    assert res1.snapshots_saved >= 1
    assert res1.watchlist_symbols == ["SOL/USDT"]
    assert res1.portfolio_evaluated == 2
    assert res1.btc_regime == "bullish"
    assert BaseRepository(db, clock=clock).get_state("active_exchange_id") == cfg.exchange_id
    assert len(res1.signals_generated) == 2

    gen_by_strat = {s.strategy_id: s for s in res1.signals_generated}
    assert set(gen_by_strat.keys()) == {"three_phase_v2", "trend_breakout_v1"}
    assert gen_by_strat["three_phase_v2"].frozen_config_hash == cfg.portfolio[0].frozen_config_hash
    assert (
        gen_by_strat["trend_breakout_v1"].frozen_config_hash == cfg.portfolio[1].frozen_config_hash
    )
    assert gen_by_strat["three_phase_v2"].reason["btc_regime"] == "bullish"
    assert gen_by_strat["trend_breakout_v1"].reason["btc_regime"] == "bullish"

    # Snapshots persisted for Strategy A forward validation
    with db.connection() as conn:
        snap_cnt = int(conn.execute("SELECT COUNT(*) FROM snapshots;").fetchone()[0])
    assert snap_cnt >= 1

    # DB rows carry distinct strategy_id & notifications include [strategy_id]
    sig_repo = SignalRepository(db, clock=clock)
    assert sig_repo.list_strategy_ids() == ["three_phase_v2", "trend_breakout_v1"]
    assert sig_repo.has_active_signal_or_position("SOL/USDT", strategy_id="three_phase_v2") is True
    assert (
        sig_repo.has_active_signal_or_position("SOL/USDT", strategy_id="trend_breakout_v1") is True
    )
    assert sig_repo.has_active_signal_or_position("SOL/USDT", strategy_id="other_strat") is False

    # Verify per-strategy SL cooldown isolation
    tp_sigs = sig_repo.list_signals(strategy_id="three_phase_v2")
    assert len(tp_sigs) == 1
    sig_repo.save_outcome(
        signal_id=int(tp_sigs[0]["id"]),
        horizon="15m",
        price=100.0,
        return_pct=-4.0,
        mfe_pct=0.0,
        mae_pct=-4.0,
        first_touch=FirstTouch.SL,
        resolved_ts=bar80_close_ms // 1000,
    )
    assert sig_repo.is_in_sl_cooldown("SOL/USDT", 6.0, strategy_id="three_phase_v2") is True
    assert sig_repo.is_in_sl_cooldown("SOL/USDT", 6.0, strategy_id="trend_breakout_v1") is False

    notifs = notifier.list_notifications()
    titles = [n["title"] for n in notifs]
    assert any("[three_phase_v2]" in t for t in titles)
    assert any("[trend_breakout_v1]" in t for t in titles)

    # Idempotent immediate re-run generates 0 duplicate signals
    res_dup = runner.run_once()
    assert len(res_dup.signals_generated) == 0

    # Simulate 6-hour laptop sleep -> gap detected, recorded in downtime_gaps, outcomes backfilled!
    clock.advance(6 * 3600)
    res_wake = runner.run_once()
    assert res_wake.gap_detected_sec == 6 * 3600
    assert res_wake.outcomes_resolved >= 3

    base_repo = BaseRepository(db, clock=clock)
    gaps = base_repo.list_downtime_gaps()
    assert len(gaps) == 1
    assert gaps[0]["gap_sec"] == 6 * 3600
    assert gaps[0]["mode"] == "signal"
    assert base_repo.get_state("last_unmonitored_gap") is not None


def test_sqlite_migration_v2_to_v3_preserves_existing_signals(tmp_path: Path) -> None:
    """Upgrading an existing v2 DB must keep historical signals with default strategy_id."""
    from src.storage.schema import MIGRATIONS

    db_path = tmp_path / "legacy_v2.db"
    db = Database(db_path)
    # Apply only migrations 1 & 2 to simulate an existing deployment before Step 2
    with db.transaction() as conn:
        conn.execute(
            """
            CREATE TABLE schema_migrations (
                version INTEGER PRIMARY KEY,
                name TEXT NOT NULL,
                applied_ts INTEGER NOT NULL
            );
            """
        )
        for ver, name, sql in MIGRATIONS[:2]:
            for stmt in [s.strip() for s in sql.split(";") if s.strip()]:
                conn.execute(stmt)
            conn.execute(
                "INSERT INTO schema_migrations (version, name, applied_ts) VALUES (?, ?, 1000);",
                (ver, name),
            )
        conn.execute(
            """
            INSERT INTO signals
                (fingerprint, ts, symbol, entry, stop, tp1, rr, size, reason_json, status, mode)
            VALUES ('legacy-fp-1', 1700000000, 'BTC/USDT', 50000, 48000, 54000, 2.0, 0.01,
                    '{}', 'new', 'signal');
            """
        )

    # Now run standard init_db() -> applies Migration 3 transactionally
    db.init_db()
    repo = SignalRepository(db)
    sigs = repo.list_signals()
    assert len(sigs) == 1
    assert sigs[0]["fingerprint"] == "legacy-fp-1"
    assert sigs[0]["strategy_id"] == "three_phase"
    assert sigs[0]["frozen_config_hash"] == ""
    assert [m[0] for m in BaseRepository(db).get_applied_migrations()] == [1, 2, 3]


def test_strategy_id_resolution_for_trend_breakout_and_llm_signals_directly(tmp_path: Path) -> None:
    """Signals saved/formatted outside SignalModeRunner must infer strategy_id from reason."""
    from src.core.models import Signal
    from src.notify.base import format_signal_notification

    db = Database(tmp_path / "bot.db")
    db.init_db()
    repo = SignalRepository(db)

    sig_tb = Signal(
        fingerprint="fp-direct-tb",
        ts=1_750_000_000,
        symbol="SOL/USDT",
        ref_close=120.0,
        entry=120.0,
        stop=110.0,
        tp1=135.0,
        trailing_pct=5.0,
        rr=1.5,
        suggested_size=0.5,
        reason={"strategy": "trend_breakout", "donchian_high": 118.0},
    )
    sid_tb, inserted = repo.save_signal(sig_tb)
    assert inserted is True
    row_tb = repo.get_signal(sid_tb)
    assert row_tb is not None and row_tb["strategy_id"] == "trend_breakout"
    title_tb, body_tb = format_signal_notification(sig_tb, "Asia/Jakarta")
    assert "[trend_breakout]" in title_tb
    assert "Strategi: trend_breakout" in body_tb

    sig_llm = Signal(
        fingerprint="fp-direct-llm",
        ts=1_750_000_001,
        symbol="ETH/USDT",
        ref_close=3000.0,
        entry=3000.0,
        stop=2900.0,
        tp1=3200.0,
        trailing_pct=3.0,
        rr=2.0,
        suggested_size=0.05,
        reason={"source": "llm_strategy"},
    )
    sid_llm, _ = repo.save_signal(sig_llm)
    row_llm = repo.get_signal(sid_llm)
    assert row_llm is not None and row_llm["strategy_id"] == "llm_strategy"

    sig_legacy = Signal(
        fingerprint="fp-direct-legacy",
        ts=1_750_000_002,
        symbol="BTC/USDT",
        ref_close=60000.0,
        entry=60000.0,
        stop=58000.0,
        tp1=64000.0,
        trailing_pct=3.0,
        rr=2.0,
        suggested_size=0.01,
        reason={},
    )
    sid_leg, _ = repo.save_signal(sig_legacy)
    row_leg = repo.get_signal(sid_leg)
    assert row_leg is not None and row_leg["strategy_id"] == "three_phase"


def test_fetch_closed_df_long_downtime_pagination_okx_and_unclosed_fallbacks(
    tmp_path: Path,
) -> None:
    """Test multi-batch downtime pagination, OKX empty-since fallback, and cache fallback."""
    cfg = load_config(_write_cfg(tmp_path, _load_portfolio_raw()), env_path=None)
    db = Database(cfg.paths.db_path)
    db.init_db()
    cache = OHLCVCache(cfg.paths.data_dir)

    step_1h = 3_600_000
    base_ms = 1_750_000_800_000  # aligned to hour
    # 300 hourly bars (covers a 250h downtime > limit=200)
    all_bars = [
        [float(base_ms + i * step_1h), 100.0, 102.0, 99.0, 101.0, 500.0] for i in range(300)
    ]
    now_ms = int(all_bars[-1][0]) + step_1h
    prev_ts = int(all_bars[30][0]) // 1000  # 270h gap (> 200h limit)

    # Case A: multi-batch pagination (returns 100 bars per since= page)
    class _PaginatedEx:
        def __init__(self) -> None:
            self.calls: list[tuple[int | None, int | None]] = []

        def fetch_ohlcv(self, symbol, timeframe="1h", since=None, limit=None):
            self.calls.append((since, limit))
            if since is None:
                return all_bars[-int(limit or 200) :]
            page = [r for r in all_bars if int(r[0]) >= since]
            return page[:100]

    clock = FixedClock(datetime.fromtimestamp(now_ms / 1000.0, tz=UTC))
    fake_a = _PaginatedEx()
    runner_a = SignalModeRunner(
        cfg,
        ExchangeClient("okx", ccxt_exchange=fake_a, clock=clock),
        db,
        cache,
        notifier=NotificationService(db, cfg, notifiers=[], clock=clock),
        clock=clock,
    )
    df_a = runner_a._fetch_closed_df("SOL/USDT", "1h", 200, now_ms, backfill_from_ts=prev_ts)
    assert len(df_a) == 300
    assert len([c for c in fake_a.calls if c[0] is not None]) >= 3

    # Case B: OKX newly-listed coin returns [] for old since=, must fall back to latest limit bars
    class _NewListingOkxEx:
        def __init__(self) -> None:
            self.calls: list[tuple[int | None, int | None]] = []

        def fetch_ohlcv(self, symbol, timeframe="1h", since=None, limit=None):
            self.calls.append((since, limit))
            if since is not None:
                return []
            return all_bars[-50:]

    fake_b = _NewListingOkxEx()
    runner_b = SignalModeRunner(
        cfg,
        ExchangeClient("okx", ccxt_exchange=fake_b, clock=clock),
        db,
        cache,
        notifier=NotificationService(db, cfg, notifiers=[], clock=clock),
        clock=clock,
    )
    df_b = runner_b._fetch_closed_df("NEW/USDT", "1h", 200, now_ms, backfill_from_ts=prev_ts)
    assert len(df_b) == 50
    assert fake_b.calls[0][0] is not None and fake_b.calls[-1][0] is None

    # Case C: exchange returns ONLY an unclosed candle -> must fall back to cached closed bars
    class _OnlyUnclosedEx:
        def fetch_ohlcv(self, symbol, timeframe="1h", since=None, limit=None):
            # Candle opens at now_ms - 60_000 (closes at now_ms + 3_540_000 > now_ms -> unclosed)
            return [[float(now_ms - 60_000), 101.0, 102.0, 100.0, 101.5, 50.0]]

    runner_c = SignalModeRunner(
        cfg,
        ExchangeClient("okx", ccxt_exchange=_OnlyUnclosedEx(), clock=clock),
        db,
        cache,
        notifier=NotificationService(db, cfg, notifiers=[], clock=clock),
        clock=clock,
    )
    df_c = runner_c._fetch_closed_df("SOL/USDT", "1h", 200, now_ms)
    assert len(df_c) == 300


def test_downtime_gap_ignores_ntp_steps_and_never_duplicates(tmp_path: Path) -> None:
    """Small/negative NTP jumps must not record downtime; sleep + mono jump records once."""
    cfg = load_config(_write_cfg(tmp_path, _load_portfolio_raw()), env_path=None)
    db = Database(cfg.paths.db_path)
    db.init_db()
    cache = OHLCVCache(cfg.paths.data_dir)
    clock = FixedClock(datetime(2026, 12, 6, 12, 0, tzinfo=UTC))
    base_repo = BaseRepository(db, clock=clock)
    t0 = int(clock.now_ts())
    base_repo.set_state("last_signal_cycle_ts", str(t0))

    runner = SignalModeRunner(
        cfg,
        ExchangeClient("okx", ccxt_exchange=type("Empty", (), {"has": {}, "markets": {}})()),
        db,
        cache,
        notifier=NotificationService(db, cfg, notifiers=[], clock=clock),
        clock=clock,
    )

    # Small positive NTP step (6s) & negative backward step (-300s) -> ignored
    gap1, _ = runner._detect_and_record_gap(t0 + 6, monotonic_jump_sec=6.0)
    assert gap1 is None
    gap2, _ = runner._detect_and_record_gap(t0 - 300, monotonic_jump_sec=-300.0)
    assert gap2 is None
    assert base_repo.list_downtime_gaps() == []

    # Real 2h laptop sleep with BOTH wall gap and monotonic jump -> recorded ONCE
    gap3, prev3 = runner._detect_and_record_gap(t0 + 7200, monotonic_jump_sec=7200.0)
    assert gap3 == 7200 and prev3 == t0
    gaps = base_repo.list_downtime_gaps()
    assert len(gaps) == 1
    assert gaps[0]["gap_sec"] == 7200
