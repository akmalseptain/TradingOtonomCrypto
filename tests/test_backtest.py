"""Offline tests for BacktestEngine, exit realism, lookahead guard, and validation."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import pandas as pd

from src.backtest.engine import BacktestEngine
from src.backtest.metrics import compute_backtest_metrics
from src.backtest.models import BacktestTrade
from src.backtest.report import save_backtest_artifacts
from src.backtest.validation import (
    run_is_oos_split,
    run_sensitivity_analysis,
    run_walk_forward,
)
from src.core.models import TickerSnapshot
from src.data.cache import OHLCV_COLUMNS
from src.data.snapshot_collector import SnapshotCollector
from src.storage.database import Database
from src.strategy.base import StrategyContext
from src.strategy.three_phase import ThreePhasePullbackStrategy
from tests.test_notify_and_tracker import _load_cfg
from tests.test_strategy import _build_valid_3phase_dfs


def _extend_df_with_exit_bars(
    base_df: pd.DataFrame,
    extra_rows: list[list[float]],
) -> pd.DataFrame:
    last_ts = int(base_df["timestamp"].iloc[-1])
    rows = []
    for idx, vals in enumerate(extra_rows, start=1):
        ts = float(last_ts + idx * 900_000)
        rows.append([ts, *vals])
    ext = pd.DataFrame(rows, columns=list(OHLCV_COLUMNS))
    return pd.concat([base_df, ext], ignore_index=True)


def test_backtest_partial_tp1_trailing_and_costs(tmp_path: Path) -> None:
    cfg = _load_cfg(tmp_path)
    df_15m, df_1h = _build_valid_3phase_dfs()

    # Bar 79: entry at open=109.2 -> entry_fill = 109.2 * 1.003 = 109.5276
    # tp1 = 109.5276 * 1.04 = 113.9087
    # Bar 80: spikes high=116.0 -> TP1 50%, moves SL to BE, sets trail=113.1
    # Bar 81: drops low=112.5 <= 113.1 -> closes remaining 50% via trailing_stop!
    full_15m = _extend_df_with_exit_bars(
        df_15m,
        [
            [109.2, 110.5, 108.9, 110.2, 2000.0],
            [110.2, 116.0, 110.0, 115.5, 2200.0],
            [115.0, 115.2, 112.5, 112.8, 1800.0],
        ],
    )
    last_1h = int(df_1h["timestamp"].iloc[-1])
    full_1h = pd.concat(
        [
            df_1h,
            pd.DataFrame(
                [[float(last_1h + 3_600_000), 104.5, 116.0, 104.5, 114.0, 10_000.0]],
                columns=list(OHLCV_COLUMNS),
            ),
        ],
        ignore_index=True,
    )

    res = BacktestEngine(cfg).run_pairs({"SOL/USDT": full_15m}, {"SOL/USDT": full_1h})
    assert len(res.trades) == 1
    tr = res.trades[0]
    assert tr.tp1_hit is True
    assert tr.exit_reason == "trailing_stop"
    assert tr.pnl_net > 0
    assert tr.fee_total > 0
    assert tr.slippage_cost > 0
    assert tr.mfe_pct > 5.0
    assert res.final_equity > res.starting_equity


def test_backtest_same_candle_sl_beats_tp1_conservatively(tmp_path: Path) -> None:
    cfg = _load_cfg(tmp_path)
    df_15m, df_1h = _build_valid_3phase_dfs()

    # Entry bar 79 immediately hits BOTH low=105.0 (<= SL ~107.58) AND high=120.0 (>= TP1 ~113.9).
    # Conservative rule must treat SL as triggered first.
    full_15m = _extend_df_with_exit_bars(
        df_15m,
        [
            [109.2, 120.0, 105.0, 115.0, 2000.0],
            [115.0, 116.0, 114.0, 115.5, 1500.0],
        ],
    )
    res = BacktestEngine(cfg).run_pairs({"SOL/USDT": full_15m}, {"SOL/USDT": df_1h})
    assert len(res.trades) == 1
    assert res.trades[0].exit_reason == "stop_loss"
    assert res.trades[0].tp1_hit is False
    assert res.trades[0].pnl_net < 0


def test_backtest_time_stop_and_emergency_exit(tmp_path: Path) -> None:
    cfg = _load_cfg(tmp_path)
    # Short time stop (1.0h = 4 bars) for crisp test
    cfg_ts = replace(cfg, exit=replace(cfg.exit, time_stop_hours=1.0, time_stop_min_gain_pct=2.0))
    df_15m, df_1h = _build_valid_3phase_dfs()

    # Entry bar 79..82 flat around 109.2 -> triggers time_stop after 4 closed bars (1 hour)
    flat_bars = [[109.2, 109.6, 108.8, 109.3, 1200.0] for _ in range(5)]
    full_15m = _extend_df_with_exit_bars(df_15m, flat_bars)
    res_ts = BacktestEngine(cfg_ts).run_pairs({"SOL/USDT": full_15m}, {"SOL/USDT": df_1h})
    assert len(res_ts.trades) == 1
    assert res_ts.trades[0].exit_reason == "time_stop"

    # Emergency exit: red candle with volume >= 3x avg20 before time stop
    emerg_bars = [
        [109.2, 109.6, 108.8, 109.3, 1200.0],
        [109.3, 109.4, 108.2, 108.3, 50_000.0],
    ]
    emerg_15m = _extend_df_with_exit_bars(df_15m, emerg_bars)
    res_em = BacktestEngine(cfg).run_pairs({"SOL/USDT": emerg_15m}, {"SOL/USDT": df_1h})
    assert len(res_em.trades) == 1
    assert res_em.trades[0].exit_reason == "emergency_volume"


def test_backtest_mode2_scanner_replay_and_lookahead_guard(tmp_path: Path) -> None:
    cfg = _load_cfg(tmp_path)
    db = Database(cfg.paths.db_path)
    db.init_db()
    df_15m, df_1h = _build_valid_3phase_dfs()
    sig_close_sec = (int(df_15m["timestamp"].iloc[-1]) + 900_000) // 1000

    full_15m = _extend_df_with_exit_bars(
        df_15m,
        [
            [109.2, 116.0, 109.0, 115.0, 2000.0],
            [115.0, 115.5, 112.0, 112.5, 1500.0],
        ],
    )

    # 1. Empty snapshots table -> 0 trades + clear note
    res_empty = BacktestEngine(cfg).run_scanner_replay(
        db, {"SOL/USDT": full_15m}, {"SOL/USDT": df_1h}
    )
    assert len(res_empty.trades) == 0
    assert any("snapshots" in n.lower() for n in res_empty.notes)

    # 2. Record passed snapshot strictly at sig_close_sec - 60 -> Mode 2 enters trade
    SnapshotCollector(db).save_snapshots(
        [
            TickerSnapshot(
                ts=sig_close_sec - 60,
                symbol="SOL/USDT",
                price=109.2,
                change_24h=20.0,
                vol_24h=20_000_000.0,
                passed_filter=True,
            )
        ]
    )
    res_snap = BacktestEngine(cfg).run_scanner_replay(
        db, {"SOL/USDT": full_15m}, {"SOL/USDT": df_1h}
    )
    assert len(res_snap.trades) == 1

    # 3. Lookahead guard: slice equivalence with strategy.on_candle(df[:t+1])
    # and invariance when mutating future bars beyond bar 78
    strat = ThreePhasePullbackStrategy(cfg)
    sig_direct = strat.on_candle(
        df_15m,
        StrategyContext(symbol="SOL/USDT", timeframe="15m", confirm_df=df_1h, equity=1000.0),
    )
    assert sig_direct is not None
    assert res_snap.trades[0].entry_ts == sig_direct.ts

    # Mutating future bars 79..80 violently after entry shouldn't change bar 78's entry decision
    mutated = _extend_df_with_exit_bars(
        df_15m,
        [
            [109.2, 109.5, 108.9, 109.4, 2000.0],
            [109.4, 500.0, 109.0, 450.0, 999_999.0],
        ],
    )
    res_a = BacktestEngine(cfg).run_pairs(
        {"SOL/USDT": full_15m}, {"SOL/USDT": df_1h}, end_ts=sig_close_sec + 900
    )
    res_b = BacktestEngine(cfg).run_pairs(
        {"SOL/USDT": mutated}, {"SOL/USDT": df_1h}, end_ts=sig_close_sec + 900
    )
    assert res_a.trades[0].entry_ts == res_b.trades[0].entry_ts
    assert res_a.trades[0].entry_price == res_b.trades[0].entry_price


def test_validation_warnings_and_artifact_exports(tmp_path: Path) -> None:
    cfg = _load_cfg(tmp_path)
    df_15m, df_1h = _build_valid_3phase_dfs()
    full_15m = _extend_df_with_exit_bars(
        df_15m,
        [
            [109.2, 116.0, 109.0, 115.0, 2000.0],
            [115.0, 115.5, 112.0, 112.5, 1500.0],
        ],
    )

    ohlcv_15m = {"SOL/USDT": full_15m}
    ohlcv_1h = {"SOL/USDT": df_1h}
    res = BacktestEngine(cfg).run_pairs(ohlcv_15m, ohlcv_1h)
    is_oos = run_is_oos_split(ohlcv_15m, ohlcv_1h, cfg)
    wf = run_walk_forward(ohlcv_15m, ohlcv_1h, cfg, n_folds=2)
    sens = run_sensitivity_analysis(ohlcv_15m, ohlcv_1h, cfg)

    assert len(wf) == 2
    assert len(sens) == 10
    assert any("< 100" in w for w in res.warnings)

    paths = save_backtest_artifacts(
        res,
        tmp_path / "reports",
        is_oos=is_oos,
        walk_forward=wf,
        sensitivity=sens,
    )
    assert paths["report"].is_file()
    assert paths["trades"].is_file()
    assert paths["equity"].is_file()

    def _mk_trade(pnl_net: float, r_mult: float, ts_start: int) -> BacktestTrade:
        return BacktestTrade(
            "A/USDT",
            ts_start,
            ts_start + 1,
            100,
            120,
            1,
            100,
            20,
            pnl_net,
            0.2,
            0.8,
            r_mult,
            1,
            20,
            0,
            "tp",
            True,
            95,
        )

    trades_outlier = [
        _mk_trade(19.0, 4.0, 1),
        _mk_trade(19.0, 4.0, 3),
        _mk_trade(19.0, 4.0, 5),
        _mk_trade(0.5, 0.1, 7),
    ]
    eq_df = pd.DataFrame([{"ts": 1, "equity": 1000.0}, {"ts": 86_401, "equity": 1057.5}])
    _m, outlier_warnings = compute_backtest_metrics(
        trades_outlier, eq_df, starting_equity=1000.0, start_ts=1, end_ts=86_401
    )
    assert any("outlier" in w.lower() for w in outlier_warnings)
