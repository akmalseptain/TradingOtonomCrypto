"""Offline tests for Master Prompt v3 Step 4: ForwardReportGenerator, bootstrap, and CLI."""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import yaml

from main import main
from src.core.clock import FixedClock
from src.core.config import load_config
from src.core.models import FirstTouch, Mode, Signal
from src.dashboard.queries import DashboardDataProvider
from src.data.cache import OHLCVCache
from src.storage.database import Database
from src.tracker.forward_report import (
    ForwardReportGenerator,
    bootstrap_expectancy,
    compute_deflated_sharpe,
    parse_frozen_after_ts,
)
from src.tracker.repository import SignalRepository

_REPO_ROOT = Path(__file__).resolve().parent.parent


def _make_portfolio_cfg(tmp_path: Path, risk_pct: float = 0.35) -> tuple[Any, Path]:
    raw = yaml.safe_load((_REPO_ROOT / "config.portfolio.example.yaml").read_text(encoding="utf-8"))
    raw["risk"]["risk_per_trade_pct"] = risk_pct
    for slot in raw["portfolio"]:
        slot.setdefault("risk", dict(raw["risk"]))
        slot["risk"]["risk_per_trade_pct"] = risk_pct
    raw["paths"] = {
        "db_path": str(tmp_path / "data" / "bot.db"),
        "data_dir": str(tmp_path / "data" / "ohlcv"),
        "logs_dir": str(tmp_path / "logs"),
        "reports_dir": str(tmp_path / "reports"),
        "lock_file": str(tmp_path / "data" / "bot.lock"),
        "stop_file": str(tmp_path / "STOP"),
    }
    tmp_path.mkdir(parents=True, exist_ok=True)
    cfg_file = tmp_path / "portfolio.yaml"
    cfg_file.write_text(yaml.safe_dump(raw), encoding="utf-8")
    return load_config(cfg_file, env_path=None), cfg_file


def _insert_resolved_trade(
    repo: SignalRepository,
    *,
    idx: int,
    ts: int,
    strategy_id: str,
    symbol: str,
    touch: FirstTouch,
    risk_pct: float = 4.0,
    tp_pct: float = 10.0,
    return_pct: float | None = None,
    btc_regime: str = "bullish",
    horizon: str = "48h",
) -> int:
    entry = 100.0
    stop = entry * (1.0 - risk_pct / 100.0)
    tp1 = entry * (1.0 + tp_pct / 100.0)
    rr = tp_pct / risk_pct
    sig = Signal(
        fingerprint=f"{strategy_id}:fp-{idx}",
        ts=ts,
        symbol=symbol,
        ref_close=entry,
        entry=entry,
        stop=stop,
        tp1=tp1,
        trailing_pct=4.5,
        rr=rr,
        suggested_size=1.0,
        reason={"strategy_id": strategy_id, "btc_regime": btc_regime},
        mode=Mode.SIGNAL,
        strategy_id=strategy_id,
        frozen_config_hash="deadbeef12345678",
    )
    sid, _ = repo.save_signal(sig)
    eff_ret = return_pct
    if eff_ret is None:
        if touch is FirstTouch.TP:
            eff_ret = tp_pct
        elif touch is FirstTouch.SL:
            eff_ret = -risk_pct
        else:
            eff_ret = 0.0
    repo.save_outcome(
        signal_id=sid,
        horizon=horizon,
        price=entry * (1.0 + eff_ret / 100.0),
        return_pct=eff_ret,
        mfe_pct=max(0.0, eff_ret),
        mae_pct=min(0.0, eff_ret),
        first_touch=touch,
        resolved_ts=ts + 3600,
    )
    return sid


def test_bootstrap_and_deflated_sharpe_math() -> None:
    assert parse_frozen_after_ts("2026-12-06T19:32:00Z") == int(
        datetime(2026, 12, 6, 19, 32, tzinfo=UTC).timestamp()
    )
    assert parse_frozen_after_ts("0") == 0

    # Enforces >= 10,000 resamples and deterministic ordering
    sample = [1.5, -1.0, 2.0, -1.0, 1.8, -0.8, 2.2, -1.0] * 15  # 120 items, mean > 0
    b1 = bootstrap_expectancy(sample, resamples=500, seed=42)
    b2 = bootstrap_expectancy(sample, resamples=10_000, seed=42)
    assert b1["resamples"] == 10_000.0
    assert b1 == b2
    assert b1["ci95_low"] <= b1["ci80_low"] <= b1["mean"] <= b1["ci80_high"] <= b1["ci95_high"]
    assert b1["mean"] == pytest.approx(float(np.mean(sample)), abs=0.02)
    assert b1["prob_positive"] > 0.99

    # Analytical SE sanity: std(sample) / sqrt(n) * 1.96 ~= half-width of 95% CI
    se = float(np.std(sample, ddof=1)) / np.sqrt(len(sample))
    half_95 = (b1["ci95_high"] - b1["ci95_low"]) / 2.0
    assert half_95 == pytest.approx(1.96 * se, rel=0.12)

    assert bootstrap_expectancy([-1.0, -2.0, -0.5])["prob_positive"] == 0.0
    assert bootstrap_expectancy([1.0, 2.0, 0.5])["prob_positive"] == 1.0

    # Deflated Sharpe behaves monotonically with trial count N
    dsr_1 = compute_deflated_sharpe(sample, num_trials=1)
    dsr_43 = compute_deflated_sharpe(sample, num_trials=43)
    assert dsr_43["variants_tested"] == 43.0
    assert dsr_43["bonferroni_alpha"] == pytest.approx(0.05 / 43.0, abs=1e-6)
    assert dsr_43["null_max_sharpe"] > dsr_1["null_max_sharpe"] == 0.0
    assert 0.0 <= dsr_43["dsr_prob"] <= dsr_1["dsr_prob"] <= 1.0


def test_forward_report_under_100_signals_belum_signifikan_and_pre_freeze_filter(
    tmp_path: Path,
) -> None:
    cfg, _ = _make_portfolio_cfg(tmp_path)
    db = Database(cfg.paths.db_path)
    db.init_db()
    frozen_ts = 1_800_000_000
    clock = FixedClock(datetime.fromtimestamp(frozen_ts + 200 * 86_400, tz=UTC))
    repo = SignalRepository(db, clock=clock)

    # 20 pre-freeze signals (MUST be excluded)
    for i in range(20):
        _insert_resolved_trade(
            repo,
            idx=i,
            ts=frozen_ts - (20 - i) * 3600,
            strategy_id="trend_breakout_v1",
            symbol="SOL/USDT",
            touch=FirstTouch.TP,
        )

    # 99 post-freeze resolved trades (1 short of 100 minimum!)
    for i in range(99):
        _insert_resolved_trade(
            repo,
            idx=100 + i,
            ts=frozen_ts + (i + 1) * 86_400,
            strategy_id="trend_breakout_v1",
            symbol="SOL/USDT",
            touch=FirstTouch.TP if i % 2 == 0 else FirstTouch.SL,
        )

    # 5 post-freeze pending signals (only 15m 'none' outcome -> NOT resolved!)
    for i in range(5):
        _insert_resolved_trade(
            repo,
            idx=300 + i,
            ts=frozen_ts + (120 + i) * 86_400,
            strategy_id="trend_breakout_v1",
            symbol="ETH/USDT",
            touch=FirstTouch.NONE,
            horizon="15m",
        )

    gen = ForwardReportGenerator(cfg, db, clock=clock)
    rep = gen.compute_report(frozen_after_ts=frozen_ts, resamples=10_000)
    tb = rep["strategies"]["trend_breakout_v1"]
    assert tb["pre_freeze_excluded_signals"] == 20
    assert tb["total_forward_signals"] == 104
    assert tb["resolved_trades"] == 99
    assert tb["pending_signals"] == 5
    assert tb["verdict"] == "BELUM SIGNIFIKAN"

    # Strategy with 0 forward signals also reports BELUM SIGNIFIKAN
    tp = rep["strategies"]["three_phase_v2"]
    assert tp["resolved_trades"] == 0
    assert tp["verdict"] == "BELUM SIGNIFIKAN"


def test_forward_report_104_healthy_trades_passes_lolos_ke_paper(tmp_path: Path) -> None:
    cfg, _ = _make_portfolio_cfg(tmp_path, risk_pct=0.35)
    db = Database(cfg.paths.db_path)
    db.init_db()
    frozen_ts = 1_800_000_000
    clock = FixedClock(datetime.fromtimestamp(frozen_ts + 200 * 86_400, tz=UTC))
    repo = SignalRepository(db, clock=clock)

    # 104 trades over 104 days: 46% TP (+10% on 4% SL -> +2.3R net) / 54% SL (-1.2R net)
    # Distributed evenly across 4 windows -> E[R] > 0, PF ~ 1.65, MaxDD < 3%, WR=46%, Sharpe < 3.
    symbols = ["SOL/USDT", "ETH/USDT", "BTC/USDT", "LINK/USDT"]
    win_pattern = [
        True,
        False,
        True,
        False,
        False,
        True,
        False,
        True,
        False,
        False,
        True,
        False,
        False,
    ]
    sig_ids: list[int] = []
    for i in range(104):
        is_win = win_pattern[i % len(win_pattern)]
        sid = _insert_resolved_trade(
            repo,
            idx=i,
            ts=frozen_ts + (i + 1) * 86_400,
            strategy_id="trend_breakout_v1",
            symbol=symbols[i % len(symbols)],
            touch=FirstTouch.TP if is_win else FirstTouch.SL,
            risk_pct=4.0,
            tp_pct=11.0,
            btc_regime="bullish" if i % 4 != 0 else "bearish",
        )
        sig_ids.append(sid)

    # Record actual LLM API cost in llm_decisions linked to 2 signals
    with db.transaction() as conn:
        for sid, cost in ((sig_ids[0], 0.0012), (sig_ids[1], 0.0018)):
            conn.execute(
                """
                INSERT INTO llm_decisions (
                    ts, signal_id, symbol, role, provider, model, prompt_json, cost_usd
                )
                VALUES (?, ?, 'SOL/USDT', 'advisor', 'openai_compatible', 'test-model', '{}', ?);
                """,
                (frozen_ts + 10_000, sid, cost),
            )

    gen = ForwardReportGenerator(cfg, db, clock=clock)
    rep = gen.compute_report(frozen_after_ts=frozen_ts, resamples=10_000)
    tb = rep["strategies"]["trend_breakout_v1"]

    assert tb["resolved_trades"] == 104
    assert tb["verdict"] == "LOLOS KE PAPER", f"Unexpected failed criteria: {tb['failed_criteria']}"
    assert tb["suspicious_flag"] is False
    assert tb["expectancy_r"] > 0.0 and tb["expectancy_pct"] > 0.0
    assert 1.3 <= tb["profit_factor"] <= 3.0
    assert tb["max_drawdown_pct"] <= 10.0
    assert tb["bootstrap_r"]["prob_positive"] >= 0.80
    assert tb["bootstrap_r"]["ci80_low"] >= 0.0
    assert tb["ex_top3"]["profit_ex_top3_usdt"] > 0.0
    assert tb["positive_windows"] == 4
    assert len(tb["per_coin"]) == 4
    assert {r["regime"] for r in tb["per_btc_regime"]} == {"bullish", "bearish"}
    assert tb["costs"]["llm_calls"] == 2
    assert tb["costs"]["llm_api_cost_usd"] == pytest.approx(0.003)
    assert tb["multiple_testing"]["variants_tested"] == 43.0


def test_forward_report_tidak_lolos_for_each_section1_failure_and_suspicious_guard(
    tmp_path: Path,
) -> None:
    frozen_ts = 1_800_000_000
    clock = FixedClock(datetime.fromtimestamp(frozen_ts + 300 * 86_400, tz=UTC))

    # Case 1: Profit factor < 1.3 (and noisy CI) -> TIDAK LOLOS + HENTIKAN recommendation
    cfg1, _ = _make_portfolio_cfg(tmp_path / "c1")
    db1 = Database(cfg1.paths.db_path)
    db1.init_db()
    r1 = SignalRepository(db1, clock=clock)
    for i in range(100):
        # 40% TP (+6.2% net) / 60% SL (-4.8% net) -> negative expectancy & weak PF
        _insert_resolved_trade(
            r1,
            idx=i,
            ts=frozen_ts + (i + 1) * 86_400,
            strategy_id="three_phase_v2",
            symbol="SOL/USDT",
            touch=FirstTouch.TP if i % 5 < 2 else FirstTouch.SL,
            risk_pct=4.0,
            tp_pct=7.0,
        )
    st1 = ForwardReportGenerator(cfg1, db1, clock=clock).compute_report(frozen_after_ts=frozen_ts)[
        "strategies"
    ]["three_phase_v2"]
    assert st1["verdict"] == "TIDAK LOLOS"
    assert "HENTIKAN" in st1["recommendation"]

    # Case 2: Max drawdown > 10% (20 consecutive SL at 1.0% risk -> > 18% DD) -> TIDAK LOLOS
    cfg2, _ = _make_portfolio_cfg(tmp_path / "c2", risk_pct=1.0)
    db2 = Database(cfg2.paths.db_path)
    db2.init_db()
    r2 = SignalRepository(db2, clock=clock)
    for i in range(100):
        is_win = i >= 20 and (i % 2 == 0)
        _insert_resolved_trade(
            r2,
            idx=i,
            ts=frozen_ts + (i + 1) * 86_400,
            strategy_id="trend_breakout_v1",
            symbol="ETH/USDT",
            touch=FirstTouch.TP if is_win else FirstTouch.SL,
            risk_pct=4.0,
            tp_pct=14.0,
        )
    st2 = ForwardReportGenerator(cfg2, db2, clock=clock).compute_report(frozen_after_ts=frozen_ts)[
        "strategies"
    ]["trend_breakout_v1"]
    assert st2["max_drawdown_pct"] > 10.0
    assert st2["verdict"] == "TIDAK LOLOS"
    assert any("max_drawdown" in f for f in st2["failed_criteria"])

    # Case 3: Dependent on top-3 outlier trades -> TIDAK LOLOS
    cfg3, _ = _make_portfolio_cfg(tmp_path / "c3")
    db3 = Database(cfg3.paths.db_path)
    db3.init_db()
    r3 = SignalRepository(db3, clock=clock)
    for i in range(100):
        if i in {10, 40, 75}:
            # 3 giant outliers (+80% each)
            _insert_resolved_trade(
                r3,
                idx=i,
                ts=frozen_ts + (i + 1) * 86_400,
                strategy_id="trend_breakout_v1",
                symbol="SOL/USDT",
                touch=FirstTouch.TP,
                risk_pct=4.0,
                tp_pct=80.0,
            )
        else:
            # Remaining 97 trades net negative (-0.5% net each)
            _insert_resolved_trade(
                r3,
                idx=i,
                ts=frozen_ts + (i + 1) * 86_400,
                strategy_id="trend_breakout_v1",
                symbol="SOL/USDT",
                touch=FirstTouch.NONE,
                risk_pct=4.0,
                tp_pct=10.0,
                return_pct=0.3,  # 0.3% gross - 0.8% cost = -0.5% net
            )
    st3 = ForwardReportGenerator(cfg3, db3, clock=clock).compute_report(frozen_after_ts=frozen_ts)[
        "strategies"
    ]["trend_breakout_v1"]
    assert st3["ex_top3"]["profit_ex_top3_usdt"] < 0.0
    assert st3["verdict"] == "TIDAK LOLOS"
    assert any("tanpa 3 trade terbaik" in f for f in st3["failed_criteria"])

    # Case 4: Fails 4-window consistency (only 2/4 positive windows) -> TIDAK LOLOS
    cfg4, _ = _make_portfolio_cfg(tmp_path / "c4")
    db4 = Database(cfg4.paths.db_path)
    db4.init_db()
    r4 = SignalRepository(db4, clock=clock)
    for i in range(100):
        # First 50 trades (W1 & W2) lose lightly; last 50 trades (W3 & W4) win cleanly
        is_win = i >= 50 and (i % 5 != 0)
        _insert_resolved_trade(
            r4,
            idx=i,
            ts=frozen_ts + (i + 1) * 86_400,
            strategy_id="trend_breakout_v1",
            symbol="SOL/USDT",
            touch=FirstTouch.TP if is_win else FirstTouch.NONE,
            risk_pct=4.0,
            tp_pct=12.0,
            return_pct=0.2 if not is_win else None,
        )
    st4 = ForwardReportGenerator(cfg4, db4, clock=clock).compute_report(frozen_after_ts=frozen_ts)[
        "strategies"
    ]["trend_breakout_v1"]
    assert st4["positive_windows"] == 2
    assert st4["verdict"] == "TIDAK LOLOS"
    assert any("jendela waktu" in f for f in st4["failed_criteria"])

    # Case 5: Suspiciously good (80% hit rate & PF > 3) -> flagged suspicious & blocked!
    cfg5, _ = _make_portfolio_cfg(tmp_path / "c5")
    db5 = Database(cfg5.paths.db_path)
    db5.init_db()
    r5 = SignalRepository(db5, clock=clock)
    for i in range(100):
        _insert_resolved_trade(
            r5,
            idx=i,
            ts=frozen_ts + (i + 1) * 86_400,
            strategy_id="trend_breakout_v1",
            symbol="SOL/USDT",
            touch=FirstTouch.TP if i % 5 != 0 else FirstTouch.SL,
            risk_pct=4.0,
            tp_pct=12.0,
        )
    st5 = ForwardReportGenerator(cfg5, db5, clock=clock).compute_report(frozen_after_ts=frozen_ts)[
        "strategies"
    ]["trend_breakout_v1"]
    assert st5["suspicious_flag"] is True
    assert any("hit_rate" in r for r in st5["suspicious_reasons"])
    assert any("profit_factor" in r for r in st5["suspicious_reasons"])
    assert st5["verdict"] == "TIDAK LOLOS"

    # Case 6: Tiny positive expectancy with high variance -> CI 80% lower < 0 -> TIDAK LOLOS
    cfg6, _ = _make_portfolio_cfg(tmp_path / "c6")
    db6 = Database(cfg6.paths.db_path)
    db6.init_db()
    r6 = SignalRepository(db6, clock=clock)
    for i in range(100):
        # 33% TP (+10.5% gross -> +9.7% net) / 67% SL (-4.0% -> -4.8% net) -> tiny ~+0.0% mean
        _insert_resolved_trade(
            r6,
            idx=i,
            ts=frozen_ts + (i + 1) * 86_400,
            strategy_id="trend_breakout_v1",
            symbol="SOL/USDT",
            touch=FirstTouch.TP if i % 3 == 0 else FirstTouch.SL,
            risk_pct=4.0,
            tp_pct=10.5,
        )
    st6 = ForwardReportGenerator(cfg6, db6, clock=clock).compute_report(frozen_after_ts=frozen_ts)[
        "strategies"
    ]["trend_breakout_v1"]
    assert st6["expectancy_r"] > 0.0
    assert st6["bootstrap_r"]["ci80_low"] < 0.0
    assert st6["verdict"] == "TIDAK LOLOS"
    assert any("CI 80%" in f for f in st6["failed_criteria"])


def test_cli_report_forward_and_dashboard_provider_end_to_end(tmp_path: Path) -> None:
    cfg, cfg_file = _make_portfolio_cfg(tmp_path)
    db = Database(cfg.paths.db_path)
    db.init_db()
    clock = FixedClock(datetime(2026, 12, 10, 12, 0, tzinfo=UTC))
    repo = SignalRepository(db, clock=clock)

    _insert_resolved_trade(
        repo,
        idx=1,
        ts=int(clock.now_ts()) - 86_400,
        strategy_id="three_phase_v2",
        symbol="SOL/USDT",
        touch=FirstTouch.TP,
    )

    # Rejects resamples < 10,000
    rc_bad = main(["--config", str(cfg_file), "report", "--forward", "--resamples", "500"])
    assert rc_bad == 1

    # Generates reports/forward_report.md cleanly
    rc_ok = main(
        [
            "--config",
            str(cfg_file),
            "report",
            "--forward",
            "--frozen-after",
            "0",
            "--resamples",
            "10000",
        ]
    )
    assert rc_ok == 0
    out_md = Path(cfg.paths.reports_dir) / "forward_report.md"
    assert out_md.is_file()
    text = out_md.read_text(encoding="utf-8")
    assert "three_phase_v2" in text
    assert "trend_breakout_v1" in text
    assert "BELUM SIGNIFIKAN" in text
    assert "43 varian" in text
    assert "10,000" in text

    # DashboardDataProvider exposes identical read-only forward report
    provider = DashboardDataProvider(db, OHLCVCache(cfg.paths.data_dir), cfg, clock=clock)
    dash_rep = provider.get_forward_report(frozen_after_ts=0, resamples=10_000)
    assert dash_rep["strategies"]["three_phase_v2"]["resolved_trades"] == 1
    assert dash_rep["strategies"]["three_phase_v2"]["verdict"] == "BELUM SIGNIFIKAN"
    assert dash_rep["strategies"]["trend_breakout_v1"]["resolved_trades"] == 0

    # CLI rejects malformed --frozen-after cleanly with rc == 1
    rc_bad_ts = main(
        ["--config", str(cfg_file), "report", "--forward", "--frozen-after", "not-a-timestamp"]
    )
    assert rc_bad_ts == 1


def test_sparse_7d_cadence_healthy_strategy_not_falsely_flagged_suspicious(tmp_path: Path) -> None:
    """Realistic 1-trade/7d cadence (~52/yr) must forward-fill flat days and pass LOLOS KE PAPER."""
    cfg, _ = _make_portfolio_cfg(tmp_path, risk_pct=0.35)
    db = Database(cfg.paths.db_path)
    db.init_db()
    frozen_ts = 1_800_000_000
    clock = FixedClock(datetime.fromtimestamp(frozen_ts + 800 * 86_400, tz=UTC))
    repo = SignalRepository(db, clock=clock)

    # 104 trades spaced 7 days apart (38.5% TP at +11% / 61.5% SL at -4% -> PF ~1.45, healthy edge)
    pattern = [True, False, False, True, False, False, True, False, True, False, False, True, False]
    for i in range(104):
        is_win = pattern[i % len(pattern)]
        _insert_resolved_trade(
            repo,
            idx=i,
            ts=frozen_ts + (i + 1) * 7 * 86_400,
            strategy_id="trend_breakout_v1",
            symbol="SOL/USDT",
            touch=FirstTouch.TP if is_win else FirstTouch.SL,
            risk_pct=4.0,
            tp_pct=13.0,
        )

    rep = ForwardReportGenerator(cfg, db, clock=clock).compute_report(frozen_after_ts=frozen_ts)
    tb = rep["strategies"]["trend_breakout_v1"]
    assert 0.5 <= tb["sharpe_annualized"] <= 2.5, f"Inflated Sharpe: {tb['sharpe_annualized']}"
    assert tb["suspicious_flag"] is False
    assert tb["verdict"] == "LOLOS KE PAPER", f"Unexpected failures: {tb['failed_criteria']}"


def test_causal_out_of_order_resolution_zero_lookahead_and_true_drawdown(tmp_path: Path) -> None:
    """Overlapping trades resolving out of entry order must keep monotonic curve and true DD."""
    # Part A: Two losing overlapping trades must NEVER fabricate a positive daily gain or Sharpe
    cfg_a, _ = _make_portfolio_cfg(tmp_path / "ov_a", risk_pct=5.0)
    db_a = Database(cfg_a.paths.db_path)
    db_a.init_db()
    t0 = 1_800_000_000
    clock = FixedClock(datetime.fromtimestamp(t0 + 10 * 86_400, tz=UTC))
    repo_a = SignalRepository(db_a, clock=clock)

    # Signal A enters Day 1 (t0+86400), resolves Day 3 (+48h) as SL
    sig_a = Signal(
        fingerprint="tb:a",
        ts=t0 + 86_400,
        symbol="SOL/USDT",
        ref_close=100.0,
        entry=100.0,
        stop=96.0,
        tp1=112.0,
        trailing_pct=5.0,
        rr=3.0,
        suggested_size=1.0,
        reason={"btc_regime": "bullish"},
        strategy_id="trend_breakout_v1",
    )
    id_a, _ = repo_a.save_signal(sig_a)
    repo_a.save_outcome(
        signal_id=id_a,
        horizon="48h",
        price=96.0,
        return_pct=-4.0,
        mfe_pct=0.0,
        mae_pct=-4.0,
        first_touch=FirstTouch.SL,
        resolved_ts=t0 + 3 * 86_400,
    )

    # Signal B enters Day 1 (+1h), resolves Day 1 (+2h) as SL (BEFORE Signal A resolves!)
    sig_b = Signal(
        fingerprint="tb:b",
        ts=t0 + 86_400 + 3600,
        symbol="ETH/USDT",
        ref_close=100.0,
        entry=100.0,
        stop=96.0,
        tp1=112.0,
        trailing_pct=5.0,
        rr=3.0,
        suggested_size=1.0,
        reason={"btc_regime": "bullish"},
        strategy_id="trend_breakout_v1",
    )
    id_b, _ = repo_a.save_signal(sig_b)
    repo_a.save_outcome(
        signal_id=id_b,
        horizon="48h",
        price=96.0,
        return_pct=-4.0,
        mfe_pct=0.0,
        mae_pct=-4.0,
        first_touch=FirstTouch.SL,
        resolved_ts=t0 + 86_400 + 7200,
    )

    st_a = ForwardReportGenerator(cfg_a, db_a, clock=clock).compute_report(frozen_after_ts=t0)[
        "strategies"
    ]["trend_breakout_v1"]
    eq_ts = [pt["ts"] for pt in st_a["equity_curve"]]
    assert eq_ts == sorted(eq_ts), f"Non-monotonic equity_curve timestamps: {eq_ts}"
    assert st_a["sharpe_annualized"] <= 0.0
    # Both signals entered at equity=1000 before either resolved -> identical sizing, no look-ahead
    # Each has notional=200 (20% exposure cap on 1000) * (-4.8%) = -9.60 -> final = 980.80
    assert st_a["final_equity_usdt"] == pytest.approx(980.80, abs=0.05)

    # Part B: 5 early SL hits resolving BEFORE 5 delayed TP hits must capture true drawdown!
    cfg_b, _ = _make_portfolio_cfg(tmp_path / "ov_b", risk_pct=1.0)
    db_b = Database(cfg_b.paths.db_path)
    db_b.init_db()
    repo_b = SignalRepository(db_b, clock=clock)
    for k in range(5):
        # Delayed TP: enters at t0 + 86400 + k*60, resolves +48h later
        sa_id, _ = repo_b.save_signal(
            Signal(
                fingerprint=f"tb:tp-{k}",
                ts=t0 + 86_400 + k * 60,
                symbol=f"C{k}/USDT",
                ref_close=100.0,
                entry=100.0,
                stop=96.0,
                tp1=112.0,
                trailing_pct=5.0,
                rr=3.0,
                suggested_size=1.0,
                strategy_id="trend_breakout_v1",
            )
        )
        repo_b.save_outcome(
            signal_id=sa_id,
            horizon="48h",
            price=112.0,
            return_pct=12.0,
            mfe_pct=12.0,
            mae_pct=0.0,
            first_touch=FirstTouch.TP,
            resolved_ts=t0 + 86_400 + k * 60 + 48 * 3600,
        )
        # Fast SL: enters 10m later, resolves 1h later (well before delayed TPs)
        sb_id, _ = repo_b.save_signal(
            Signal(
                fingerprint=f"tb:sl-{k}",
                ts=t0 + 86_400 + k * 60 + 600,
                symbol=f"S{k}/USDT",
                ref_close=100.0,
                entry=100.0,
                stop=96.0,
                tp1=112.0,
                trailing_pct=5.0,
                rr=3.0,
                suggested_size=1.0,
                strategy_id="trend_breakout_v1",
            )
        )
        repo_b.save_outcome(
            signal_id=sb_id,
            horizon="48h",
            price=96.0,
            return_pct=-4.0,
            mfe_pct=0.0,
            mae_pct=-4.0,
            first_touch=FirstTouch.SL,
            resolved_ts=t0 + 86_400 + k * 60 + 3600,
        )

    st_b = ForwardReportGenerator(cfg_b, db_b, clock=clock).compute_report(frozen_after_ts=t0)[
        "strategies"
    ]["trend_breakout_v1"]
    # All 5 SLs realize before the 5 TPs: each SL loses ~0.96% (20% cap * 4.8%) -> ~4.8% real DD!
    assert st_b["max_drawdown_pct"] >= 4.5


def test_constant_return_sharpe_stability_and_day1_preservation(tmp_path: Path) -> None:
    """Constant-return streaks must not explode Sharpe; Day 1 trade return must not be erased."""
    t0 = 1_800_000_000
    clock = FixedClock(datetime.fromtimestamp(t0 + 200 * 86_400, tz=UTC))

    # Case 1: 30 consecutive identical wins -> zero variance -> finite Sharpe (not +6.7M!)
    cfg1, _ = _make_portfolio_cfg(tmp_path / "all_wins")
    db1 = Database(cfg1.paths.db_path)
    db1.init_db()
    r1 = SignalRepository(db1, clock=clock)
    for i in range(30):
        _insert_resolved_trade(
            r1,
            idx=i,
            ts=t0 + (i + 1) * 86_400,
            strategy_id="trend_breakout_v1",
            symbol="SOL/USDT",
            touch=FirstTouch.TP,
            risk_pct=4.0,
            tp_pct=10.0,
        )
    st1 = ForwardReportGenerator(cfg1, db1, clock=clock).compute_report(frozen_after_ts=t0)[
        "strategies"
    ]["trend_breakout_v1"]
    assert abs(st1["sharpe_annualized"]) < 100.0
    assert st1["suspicious_flag"] is True  # Caught by hit_rate > 70% & PF = inf

    # Case 2: 3 trades (1 win Day 1, 2 losses Days 2-3) -> Day 1 win preserved, finite Sharpe
    cfg2, _ = _make_portfolio_cfg(tmp_path / "three_tr")
    db2 = Database(cfg2.paths.db_path)
    db2.init_db()
    r2 = SignalRepository(db2, clock=clock)
    for i, touch in enumerate((FirstTouch.TP, FirstTouch.SL, FirstTouch.SL)):
        _insert_resolved_trade(
            r2,
            idx=i,
            ts=t0 + (i + 1) * 86_400,
            strategy_id="trend_breakout_v1",
            symbol="SOL/USDT",
            touch=touch,
            risk_pct=4.0,
            tp_pct=10.0,
        )
    st2 = ForwardReportGenerator(cfg2, db2, clock=clock).compute_report(frozen_after_ts=t0)[
        "strategies"
    ]["trend_breakout_v1"]
    assert abs(st2["sharpe_annualized"]) < 100.0


def test_defensive_edge_cases_malformed_json_nonfinite_boundary_and_missing_yaml(
    tmp_path: Path,
) -> None:
    """Malformed/non-dict reason_json, Inf rows, exact boundary, empty DB, and small-n DSR."""
    with pytest.raises(ValueError, match="finite"):
        parse_frozen_after_ts(float("inf"))
    with pytest.raises(ValueError, match="finite"):
        parse_frozen_after_ts(float("nan"))

    # Small-n DSR satisfies Pearson inequality cleanly (no negative variance crash)
    dsr_small = compute_deflated_sharpe([1.0, 1.0, -1.0, -1.0], num_trials=43)
    assert 0.0 <= dsr_small["dsr_prob"] <= 1.0

    cfg, _ = _make_portfolio_cfg(tmp_path)
    db = Database(cfg.paths.db_path)
    db.init_db()
    t0 = 1_800_000_000
    clock = FixedClock(datetime.fromtimestamp(t0 + 5 * 86_400, tz=UTC))

    # Empty DB + missing frozen_params.yaml path succeeds cleanly
    gen = ForwardReportGenerator(
        cfg, db, clock=clock, frozen_params_path=tmp_path / "nonexistent.yaml"
    )
    empty_rep = gen.compute_report(frozen_after_ts=t0)
    assert empty_rep["strategies"]["trend_breakout_v1"]["resolved_trades"] == 0
    assert empty_rep["strategies"]["trend_breakout_v1"]["verdict"] == "BELUM SIGNIFIKAN"

    # Insert corrupted reason_json ('{bad', '[]', 'null'), Inf entry, and exact boundary ts == t0
    with db.transaction() as conn:
        bad_rows = [
            ("fp-bad-1", t0 + 100, "SOL/USDT", 100.0, 96.0, 108.0, 2.0, "{bad json"),
            ("fp-bad-2", t0 + 200, "ETH/USDT", 100.0, 96.0, 108.0, 2.0, "[]"),
            ("fp-bad-3", t0 + 300, "BTC/USDT", 100.0, 96.0, 108.0, 2.0, "null"),
            ("fp-inf", t0 + 400, "ADA/USDT", 9e999, 96.0, 108.0, 2.0, "{}"),
            ("fp-boundary", t0, "XRP/USDT", 100.0, 96.0, 108.0, 2.0, "{}"),
        ]
        for fp, ts, sym, entry, stop, tp1, rr, rjson in bad_rows:
            cur = conn.execute(
                """
                INSERT INTO signals (
                    fingerprint, ts, symbol, ref_close, entry, stop, tp1,
                    trailing_pct, rr, size, reason_json, status, mode, strategy_id
                )
                VALUES (
                    ?, ?, ?, 100.0, ?, ?, ?, 4.0, ?, 1.0, ?, 'new', 'signal', 'trend_breakout_v1'
                );
                """,
                (fp, ts, sym, entry, stop, tp1, rr, rjson),
            )
            sid = int(cur.lastrowid or 0)
            conn.execute(
                """
                INSERT INTO signal_outcomes (
                    signal_id, horizon, price, return_pct, mfe_pct, mae_pct,
                    first_touch, resolved_ts
                )
                VALUES (?, '48h', 108.0, 8.0, 8.0, 0.0, 'tp', ?);
                """,
                (sid, ts + 3600),
            )

    rep = gen.compute_report(frozen_after_ts=t0)
    tb = rep["strategies"]["trend_breakout_v1"]
    # Boundary ts == t0 excluded; Inf entry skipped; 3 bad-JSON rows parsed cleanly as 'unknown'
    assert tb["pre_freeze_excluded_signals"] == 1
    assert tb["resolved_trades"] == 3
    assert tb["per_btc_regime"] == [
        {
            "regime": "unknown",
            "count": 3,
            "hit_rate_pct": 100.0,
            "expectancy_r": pytest.approx(1.8),
            "expectancy_pct": pytest.approx(7.2),
            "total_pnl_usdt": pytest.approx(tb["final_equity_usdt"] - 1000.0, abs=0.02),
        }
    ]
