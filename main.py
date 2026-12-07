"""CLI entrypoint for the autonomous crypto swing/intraday bot."""

from __future__ import annotations

import argparse
import os
import signal as os_signal
import subprocess
import sys
from collections.abc import Callable, Sequence
from dataclasses import replace
from datetime import UTC
from pathlib import Path
from typing import Any

from apscheduler.schedulers.blocking import BlockingScheduler

from src.backtest.engine import BacktestEngine
from src.backtest.report import save_backtest_artifacts
from src.backtest.validation import run_is_oos_split, run_sensitivity_analysis, run_walk_forward
from src.core.clock import Clock, detect_clock_jump, now_utc
from src.core.config import BotConfig, check_live_safeguards, load_config, load_exchange_credentials
from src.core.errors import BotError, ExchangeConnectivityError, LiveSafetyError
from src.core.lock import ProcessLock
from src.core.logging_setup import setup_logging
from src.core.models import ExecutionTarget, Mode
from src.data.cache import OHLCVCache
from src.data.downloader import DEFAULT_TIMEFRAMES, OHLCVDownloader
from src.exchange.client import ExchangeClient
from src.execution.live_broker import LiveBroker
from src.execution.paper_broker import PaperBroker
from src.execution.runner import TradingBotRunner
from src.notify.service import NotificationService
from src.scanner.scanner import MarketScanner
from src.scanner.watchlist import WatchlistManager
from src.storage.database import Database
from src.storage.repository import BaseRepository
from src.tracker.forward_report import ForwardReportGenerator, parse_frozen_after_ts
from src.tracker.report import SignalReportGenerator
from src.tracker.signal_runner import SignalModeRunner


def build_parser() -> argparse.ArgumentParser:
    shared = argparse.ArgumentParser(add_help=False)
    shared.add_argument(
        "--config",
        default=argparse.SUPPRESS,
        help="Path ke file konfigurasi YAML (default: config.yaml)",
    )
    shared.add_argument(
        "--env",
        default=argparse.SUPPRESS,
        help="Path ke file .env opsional (default: .env)",
    )

    parser = argparse.ArgumentParser(
        prog="main.py",
        description="Bot Swing/Intraday Top Gainers Crypto (Spot, Fedora Local)",
    )
    parser.add_argument(
        "--config",
        default="config.yaml",
        help="Path ke file konfigurasi YAML (default: config.yaml)",
    )
    parser.add_argument(
        "--env",
        default=".env",
        help="Path ke file .env opsional (default: .env)",
    )

    subparsers = parser.add_subparsers(dest="command", required=True)

    subparsers.add_parser(
        "healthcheck",
        parents=[shared],
        help="Validasi config, inisialisasi DB WAL, dan tes konektivitas publik exchange",
    )
    subparsers.add_parser("scan", parents=[shared], help="Jalankan satu siklus scanner")

    sig_parser = subparsers.add_parser(
        "signal", parents=[shared], help="Jalankan bot dalam mode sinyal saja"
    )
    sig_parser.add_argument(
        "--once",
        action="store_true",
        help="Jalankan satu siklus saja lalu keluar (tanpa scheduler loop)",
    )

    paper_parser = subparsers.add_parser(
        "paper", parents=[shared], help="Jalankan bot dalam mode paper trading"
    )
    paper_parser.add_argument(
        "--once",
        action="store_true",
        help="Jalankan satu siklus saja lalu keluar (tanpa scheduler loop)",
    )

    semi_parser = subparsers.add_parser(
        "semi", parents=[shared], help="Jalankan bot dalam mode semi-otomatis"
    )
    semi_parser.add_argument(
        "--once",
        action="store_true",
        help="Jalankan satu siklus saja lalu keluar (tanpa scheduler loop)",
    )
    semi_parser.add_argument(
        "--i-understand-the-risk",
        action="store_true",
        help="Wajib jika execution_target adalah live",
    )

    live_parser = subparsers.add_parser(
        "live",
        parents=[shared],
        help="Jalankan bot dalam mode live (nonaktif default, butuh syarat ketat)",
    )
    live_parser.add_argument(
        "--i-understand-the-risk",
        action="store_true",
        help="Pernyataan eksplisit memahami risiko modal pada mode live",
    )
    live_parser.add_argument(
        "--once",
        action="store_true",
        help="Jalankan satu siklus saja lalu keluar (tanpa scheduler loop)",
    )

    bt_parser = subparsers.add_parser("backtest", parents=[shared], help="Jalankan engine backtest")
    bt_parser.add_argument("--mode", choices=["pairs", "scanner"], default="pairs")
    bt_parser.add_argument(
        "--strategy",
        choices=["three_phase", "trend_breakout", "intraday_momentum"],
        default=None,
        help="Override nama strategi (default mengikuti config.yaml)",
    )
    bt_parser.add_argument("--pairs", nargs="*", default=None)
    bt_parser.add_argument("--exchange", default=None, help="Nama exchange sumber cache OHLCV")
    bt_parser.add_argument("--walk-forward", action="store_true", help="Jalankan walk-forward")
    bt_parser.add_argument("--sensitivity", action="store_true", help="Jalankan uji sensitivitas")
    bt_parser.add_argument("--output-dir", default=None, help="Direktori output laporan")

    rep_parser = subparsers.add_parser(
        "report", parents=[shared], help="Buat laporan performa sinyal atau forward test v3"
    )
    rep_parser.add_argument(
        "--forward",
        action="store_true",
        help=(
            "Hasilkan laporan forward test v3 (bootstrap >= 10.000, CI 80/95%%, verdict 3 tingkat)"
        ),
    )
    rep_parser.add_argument(
        "--frozen-after",
        default=None,
        help="Override batas mulai forward (ISO-8601 UTC atau epoch detik; 0 = semua sinyal)",
    )
    rep_parser.add_argument(
        "--resamples",
        type=int,
        default=10_000,
        help="Jumlah resampel bootstrap untuk --forward (minimal 10000)",
    )
    rep_parser.add_argument("--output", default=None, help="Path file markdown output opsional")

    subparsers.add_parser(
        "stop",
        parents=[shared],
        help="Aktifkan kill switch (tulis file STOP dan hentikan bot)",
    )
    subparsers.add_parser(
        "resume",
        parents=[shared],
        help="Reset status HALTED/STOPPED setelah pemeriksaan manual",
    )
    subparsers.add_parser(
        "dashboard",
        parents=[shared],
        help="Jalankan dashboard Streamlit lokal (127.0.0.1)",
    )

    data_parser = subparsers.add_parser("data", parents=[shared], help="Kelola data OHLCV historis")
    data_sub = data_parser.add_subparsers(dest="data_command", required=True)
    dl_parser = data_sub.add_parser("download", parents=[shared], help="Unduh data OHLCV historis")
    dl_parser.add_argument("--days", type=int, default=365, help="Jumlah hari historis")
    dl_parser.add_argument("--pairs", nargs="*", default=None, help="Daftar pair opsional")
    dl_parser.add_argument(
        "--timeframes",
        nargs="*",
        default=list(DEFAULT_TIMEFRAMES),
        help="Daftar timeframe OHLCV (default: 1m 5m 15m 1h)",
    )
    dl_parser.add_argument(
        "--format",
        choices=["parquet", "csv"],
        default="parquet",
        help="Format cache lokal (default: parquet)",
    )

    chk_parser = data_sub.add_parser("check", parents=[shared], help="Cek integritas cache OHLCV")
    chk_parser.add_argument(
        "--exchange",
        default=None,
        help="Filter nama exchange (default: cek semua file di cache)",
    )

    llm_parser = subparsers.add_parser(
        "llm", parents=[shared], help="Uji koneksi & laporan A/B modul LLM opsional"
    )
    llm_sub = llm_parser.add_subparsers(dest="llm_command", required=True)
    llm_sub.add_parser(
        "test", parents=[shared], help="Tes koneksi, validasi JSON, latensi, & biaya provider LLM"
    )
    llm_rep_parser = llm_sub.add_parser(
        "report", parents=[shared], help="Buat laporan evaluasi A/B LLM per provider/model"
    )
    llm_rep_parser.add_argument("--output", default=None, help="Path file markdown output opsional")

    return parser


def _init_runtime(
    config_path: str, env_path: str
) -> tuple[BotConfig, Database, BaseRepository, Any]:
    config = load_config(path=config_path, env_path=env_path)
    logger = setup_logging(
        logs_dir=config.paths.logs_dir,
        level=config.logging.level,
        max_bytes=config.logging.max_bytes,
        backup_count=config.logging.backup_count,
    )
    db = Database(config.paths.db_path)
    db.init_db()
    repo = BaseRepository(db)
    return config, db, repo, logger


def _effective_use_testnet(config: BotConfig) -> bool:
    is_live_target = config.mode == Mode.LIVE or config.execution_target == ExecutionTarget.LIVE
    return bool(config.live.use_testnet and is_live_target)


def _build_exchange(
    config: BotConfig,
    logger: Any,
    exchange_factory: Callable[[BotConfig], ExchangeClient] | None,
) -> ExchangeClient:
    if exchange_factory is not None:
        return exchange_factory(config)
    use_testnet = _effective_use_testnet(config)
    creds = load_exchange_credentials(use_testnet=use_testnet)
    return ExchangeClient(
        config.exchange_id,
        credentials=creds,
        use_testnet=use_testnet,
        logger=logger,
    )


_PUBLIC_FALLBACK_EXCHANGES = ("kucoin", "bybit", "binance", "gate", "okx", "kraken")


def _connect_exchange_with_public_fallback(
    config: BotConfig,
    logger: Any,
    exchange_factory: Callable[[BotConfig], ExchangeClient] | None,
    *,
    allow_fallback: bool = True,
    fallback_candidates: Sequence[str] = _PUBLIC_FALLBACK_EXCHANGES,
) -> tuple[BotConfig, ExchangeClient, dict[str, Any]]:
    can_fallback = (
        allow_fallback
        and exchange_factory is None
        and config.mode != Mode.LIVE
        and config.execution_target != ExecutionTarget.LIVE
    )
    if can_fallback:
        probe_client = ExchangeClient(
            config.exchange_id,
            use_testnet=False,
            timeout_ms=8_000,
            max_retries=1,
            base_backoff_sec=0.5,
            logger=logger,
        )
        try:
            info = probe_client.check_connectivity()
            return config, _build_exchange(config, logger, exchange_factory), info
        except ExchangeConnectivityError as primary_exc:
            logger.warning(
                "Exchange '%s' tidak terjangkau (%s); mencoba fallback publik otomatis...",
                config.exchange_id,
                primary_exc,
            )
            for cand in fallback_candidates:
                cand_id = cand.strip().lower()
                if not cand_id or cand_id == config.exchange_id:
                    continue
                try:
                    fb_probe = ExchangeClient(
                        cand_id,
                        use_testnet=False,
                        timeout_ms=8_000,
                        max_retries=1,
                        base_backoff_sec=0.5,
                        logger=logger,
                    )
                    info = fb_probe.check_connectivity()
                    std_client = ExchangeClient(
                        cand_id,
                        use_testnet=False,
                        logger=logger,
                    )
                    logger.warning(
                        "Fallback publik berhasil: '%s' tidak terjangkau, memakai '%s'.",
                        config.exchange_id,
                        cand_id,
                    )
                    print(
                        f"[INFO] Exchange '{config.exchange_id}' tidak terjangkau; "
                        f"otomatis memakai '{cand_id}'."
                    )
                    return replace(config, exchange_id=cand_id), std_client, info
                except Exception:
                    continue
            raise primary_exc

    client = _build_exchange(config, logger, exchange_factory)
    info = client.check_connectivity()
    return config, client, info


def _handle_healthcheck(
    config: BotConfig,
    repo: BaseRepository,
    logger: Any,
    exchange_factory: Callable[[BotConfig], ExchangeClient] | None = None,
) -> int:
    try:
        _eff_cfg, _client, info = _connect_exchange_with_public_fallback(
            config, logger, exchange_factory
        )
    except ExchangeConnectivityError as exc:
        repo.record_error("exchange.healthcheck", str(exc))
        logger.error("%s", exc)
        print(f"[GAGAL] {exc}", file=sys.stderr)
        return 1

    migrations = repo.get_applied_migrations()
    drift = info["time_drift_sec"]
    drift_str = f"{drift:+.3f}s" if drift is not None else "tidak tersedia"
    print(
        f"[OK] Config valid | DB WAL siap (migrasi: {len(migrations)}) | "
        f"Exchange '{info['exchange_id']}' terhubung ({info['markets_count']} market) | "
        f"Selisih jam: {drift_str}"
    )
    if info["time_drift_warning"]:
        print(
            "[PERINGATAN] Selisih jam lokal vs server exchange > 1 detik. Sinkronkan NTP.",
            file=sys.stderr,
        )
    return 0


def _handle_scan(
    config: BotConfig,
    db: Database,
    repo: BaseRepository,
    logger: Any,
    *,
    clock: Clock | None = None,
    exchange_factory: Callable[[BotConfig], ExchangeClient] | None = None,
) -> int:
    try:
        eff_cfg, client, _info = _connect_exchange_with_public_fallback(
            config, logger, exchange_factory
        )
    except ExchangeConnectivityError as exc:
        repo.record_error("scanner", str(exc))
        logger.error("%s", exc)
        print(f"[GAGAL] {exc}", file=sys.stderr)
        return 1

    scanner = MarketScanner(eff_cfg, client, db, clock=clock, logger=logger)
    result = scanner.scan()
    print(
        f"[OK] Scan selesai | Spot: {result.total_spot_pairs} | "
        f"Lolos awal: {result.eligible_pairs} | Kandidat dicek: {result.candidates_checked} | "
        f"Watchlist: {len(result.watchlist)} | Snapshot disimpan: {result.snapshots_saved} | "
        f"Error pair terisolasi: {len(result.errors)}"
    )
    for item in result.watchlist:
        print(
            f"  - {item.symbol}: skor={item.score:.4f}, harga={item.price:.6g}, "
            f"chg24h={item.change_24h_pct:+.2f}%, spread={item.spread_pct:.3f}%, "
            f"depth1%={item.depth_1pct_usdt:.0f}"
        )
    return 0


def _handle_signal(
    config: BotConfig,
    db: Database,
    repo: BaseRepository,
    args: argparse.Namespace,
    logger: Any,
    *,
    clock: Clock | None = None,
    exchange_factory: Callable[[BotConfig], ExchangeClient] | None = None,
) -> int:
    try:
        eff_cfg, client, _info = _connect_exchange_with_public_fallback(
            config, logger, exchange_factory
        )
    except ExchangeConnectivityError as exc:
        repo.record_error("signal", str(exc))
        logger.error("%s", exc)
        print(f"[GAGAL] {exc}", file=sys.stderr)
        return 1

    cache = OHLCVCache(eff_cfg.paths.data_dir)
    runner = SignalModeRunner(eff_cfg, client, db, cache, clock=clock, logger=logger)

    if getattr(args, "once", False):
        res = runner.run_once()
        gap_msg = f" | Gap: {res.gap_detected_sec}s" if res.gap_detected_sec else ""
        wl_syms = ",".join(res.watchlist_symbols) if res.watchlist_symbols else "-"
        ex_id = res.exchange_id or eff_cfg.exchange_id
        print(
            f"[OK] Siklus sinyal selesai | Exchange: {ex_id} | Rezim BTC: {res.btc_regime} | "
            f"Snapshots: {res.snapshots_saved} | Watchlist ({res.watchlist_size}): {wl_syms} | "
            f"Evaluasi portofolio: {res.portfolio_evaluated} | "
            f"Sinyal baru: {len(res.signals_generated)} | "
            f"Outcome terselesaikan: {res.outcomes_resolved}{gap_msg} | Halted: {res.halted}"
        )
        for sig in res.signals_generated:
            print(
                f"  - SINYAL [{sig.strategy_id}] {sig.symbol}: entry={sig.entry:.6g}, "
                f"stop={sig.stop:.6g}, tp1={sig.tp1:.6g}, rr={sig.rr:.2f}"
            )
        return 0

    with ProcessLock(config.paths.lock_file):
        scheduler = BlockingScheduler(timezone=UTC)
        state = {
            "prev_wall": runner.clock.now_ts(),
            "prev_mono": runner.clock.monotonic(),
        }

        def _job() -> None:
            curr_wall = runner.clock.now_ts()
            curr_mono = runner.clock.monotonic()
            jump = detect_clock_jump(state["prev_wall"], state["prev_mono"], curr_wall, curr_mono)
            mono_jump: float | None = None
            if jump is not None:
                logger.warning("Terdeteksi lompatan jam/sleep sebesar %.1f detik.", jump)
                if jump > 0:
                    mono_jump = jump
            state["prev_wall"] = curr_wall
            state["prev_mono"] = curr_mono

            res = runner.run_once(monotonic_jump_sec=mono_jump)
            wl_syms = ",".join(res.watchlist_symbols) if res.watchlist_symbols else "-"
            ex_id = res.exchange_id or eff_cfg.exchange_id
            logger.info(
                "Siklus signal [%s | BTC:%s]: snapshots=%d watchlist=%d (%s) eval=%d "
                "sinyal_baru=%d outcomes=%d gap=%s",
                ex_id,
                res.btc_regime,
                res.snapshots_saved,
                res.watchlist_size,
                wl_syms,
                res.portfolio_evaluated,
                len(res.signals_generated),
                res.outcomes_resolved,
                res.gap_detected_sec,
            )

        def _shutdown_handler(signum: int, _frame: Any) -> None:
            logger.info("Menerima sinyal %d, menghentikan scheduler secara rapi.", signum)
            scheduler.shutdown(wait=False)

        os_signal.signal(os_signal.SIGINT, _shutdown_handler)
        os_signal.signal(os_signal.SIGTERM, _shutdown_handler)

        _job()
        scheduler.add_job(_job, "interval", minutes=config.scanner.interval_min)
        logger.info(
            "Mode signal berjalan (interval %d menit). Tekan Ctrl+C untuk berhenti.",
            config.scanner.interval_min,
        )
        scheduler.start()
    return 0


def _handle_report(
    config: BotConfig,
    db: Database,
    args: argparse.Namespace,
    *,
    clock: Clock | None = None,
) -> int:
    if getattr(args, "forward", False):
        raw_frozen = getattr(args, "frozen_after", None)
        try:
            frozen_ts = parse_frozen_after_ts(raw_frozen) if raw_frozen is not None else None
        except ValueError as exc:
            print(f"[ERROR] Format --frozen-after tidak valid: {exc}", file=sys.stderr)
            return 1

        resamples = int(getattr(args, "resamples", 10_000))
        if resamples < 10_000:
            print("[ERROR] --resamples minimal 10000 sesuai Master Prompt v3.", file=sys.stderr)
            return 1

        fgen = ForwardReportGenerator(config, db, clock=clock)
        out_path, report = fgen.generate(
            output_path=getattr(args, "output", None),
            frozen_after_ts=frozen_ts,
            resamples=resamples,
        )
        print(
            f"[OK] Laporan forward v3 tersimpan di {out_path} | "
            f"Bootstrap: {report['bootstrap_resamples']:,} | "
            f"Varian historis: {report['total_historical_variants_tested']}"
        )
        for sid, st in report["strategies"].items():
            pf_val = st["profit_factor"]
            pf_str = "inf" if pf_val == float("inf") else f"{pf_val:.3f}"
            br = st["bootstrap_r"]
            print(
                f"  - [{sid}] {st['verdict']} | "
                f"Trade: {st['resolved_trades']}/{st['minimum_required']} | "
                f"Exp: {st['expectancy_r']:+.4f} R ({st['expectancy_pct']:+.3f}%) | "
                f"PF: {pf_str} | MaxDD: {st['max_drawdown_pct']:.2f}% | "
                f"P(Exp>0): {br['prob_positive'] * 100:.1f}% | "
                f"CI80 low: {br['ci80_low']:+.4f} R"
            )
            if st["suspicious_flag"]:
                print(
                    f"    [PERINGATAN MENCURIGAKAN] [{sid}] "
                    f"{'; '.join(st['suspicious_reasons'])} -> wajib audit look-ahead/leakage!"
                )
        return 0

    gen = SignalReportGenerator(config, db, clock=clock)
    out_path, metrics = gen.generate(output_path=getattr(args, "output", None))
    print(
        f"[OK] Laporan tersimpan di {out_path} | Sinyal: {metrics['total_signals']} | "
        f"Win rate: {metrics['win_rate_pct']:.2f}% | "
        f"Expectancy bersih: {metrics['expectancy_pct']:+.3f}%"
    )
    if metrics["sample_warning"]:
        print("[PERINGATAN] Sampel sinyal < 50: belum signifikan secara statistik.")
    return 0


def _handle_dashboard(config: BotConfig, args: argparse.Namespace) -> int:
    app_path = Path(__file__).resolve().parent / "src" / "dashboard" / "app.py"
    env = os.environ.copy()
    env["BOT_CONFIG_PATH"] = str(Path(args.config).resolve())
    cmd = [
        sys.executable,
        "-m",
        "streamlit",
        "run",
        str(app_path),
        "--server.address",
        config.dashboard.host,
        "--server.port",
        str(config.dashboard.port),
        "--server.headless",
        "true",
    ]
    print(f"Menjalankan dashboard lokal di http://{config.dashboard.host}:{config.dashboard.port}")
    proc = subprocess.run(cmd, env=env, check=False)
    return int(proc.returncode)


def _resolve_download_pairs(
    config: BotConfig,
    db: Database,
    client: ExchangeClient,
    explicit_pairs: Sequence[str] | None,
) -> list[str]:
    if explicit_pairs:
        return [p.strip().upper() for p in explicit_pairs if p.strip()]

    watchlist = WatchlistManager(db).get_current_watchlist()
    if watchlist:
        return [str(item["symbol"]) for item in watchlist if item.get("symbol")]

    markets = client.get_spot_markets(config.quote_asset)
    tickers = client.fetch_tickers()
    ranked: list[tuple[float, str]] = []
    for mkt in markets:
        t = tickers.get(mkt.symbol) or {}
        try:
            qvol = float(t.get("quoteVolume") or 0.0)
        except (TypeError, ValueError):
            qvol = 0.0
        ranked.append((qvol, mkt.symbol))
    ranked.sort(key=lambda item: (-item[0], item[1]))
    return [sym for _vol, sym in ranked[: config.scanner.watchlist_size]]


def _handle_data_download(
    config: BotConfig,
    db: Database,
    repo: BaseRepository,
    args: argparse.Namespace,
    logger: Any,
    *,
    clock: Clock | None = None,
    exchange_factory: Callable[[BotConfig], ExchangeClient] | None = None,
) -> int:
    if args.days <= 0:
        print("[ERROR] --days harus > 0.", file=sys.stderr)
        return 1

    client = _build_exchange(config, logger, exchange_factory)
    try:
        client.check_connectivity()
    except ExchangeConnectivityError as exc:
        repo.record_error("data.download", str(exc))
        logger.error("%s", exc)
        print(f"[GAGAL] {exc}", file=sys.stderr)
        return 1

    pairs = _resolve_download_pairs(config, db, client, args.pairs)
    if not pairs:
        print("[ERROR] Tidak ada pair target untuk diunduh.", file=sys.stderr)
        return 1

    cache = OHLCVCache(config.paths.data_dir)
    downloader = OHLCVDownloader(
        client,
        cache,
        clock=clock,
        fmt=args.format,
        logger=logger,
    )
    results = downloader.download_many(pairs, args.timeframes, days=args.days)
    failed = [r for r in results if r.error is not None]
    for r in results:
        if r.error:
            print(f"[GAGAL] {r.symbol} {r.timeframe}: {r.error}", file=sys.stderr)
        else:
            resumed = f" (resume dari {r.resumed_from_ts})" if r.resumed_from_ts else ""
            print(
                f"[OK] {r.symbol} {r.timeframe}: +{r.fetched_bars} bar "
                f"(total {r.total_bars}){resumed} -> {r.path}"
            )
    if results and len(failed) == len(results):
        return 1
    return 0


def _handle_data_check(config: BotConfig, args: argparse.Namespace) -> int:
    cache = OHLCVCache(config.paths.data_dir)
    files = cache.list_cached_files(exchange_id=args.exchange)
    if not files:
        print(f"[INFO] Belum ada file cache OHLCV di '{config.paths.data_dir}'.")
        return 0

    from src.data.validator import validate_ohlcv

    has_issues = False
    for ex_id, tf, symbol, _fmt, file_path in files:
        df = cache.load_path(file_path)
        report = validate_ohlcv(df, tf, symbol=symbol, path=str(file_path))
        status = "OK" if report.ok else "MASALAH"
        if not report.ok:
            has_issues = True
        print(
            f"[{status}] {ex_id} {report.symbol} {report.timeframe}: "
            f"rows={report.row_count}, dup={report.duplicate_count}, "
            f"gap={report.gap_count}, invalid={report.invalid_ohlc_count}, "
            f"non_mono={report.non_monotonic_count}"
        )
    return 1 if has_issues else 0


def _handle_stop(config: BotConfig, repo: BaseRepository, logger: Any) -> int:
    stop_path = Path(config.paths.stop_file)
    stop_path.parent.mkdir(parents=True, exist_ok=True)
    stop_path.write_text(f"STOPPED at {now_utc().isoformat()}\n", encoding="utf-8")
    repo.set_state("status", "STOPPED")
    repo.enqueue_command("STOP", {"source": "cli"})
    logger.warning("Kill switch diaktifkan via CLI: file %s dibuat.", stop_path)
    print(f"[OK] Kill switch aktif. File '{stop_path}' dibuat dan status diset STOPPED.")
    return 0


def _handle_resume(config: BotConfig, repo: BaseRepository, logger: Any) -> int:
    stop_path = Path(config.paths.stop_file)
    if stop_path.exists():
        stop_path.unlink()
    repo.set_state("status", "RUNNING")
    repo.set_state("halt_reason", "")
    repo.set_state("pause_until_day", "")
    repo.set_state("pause_reason", "")
    repo.set_state("consecutive_sl_count", "0")
    curr_eq = repo.get_state("equity")
    if curr_eq is not None:
        repo.set_state("peak_equity", curr_eq)
        repo.set_state("daily_start_equity", curr_eq)
    repo.enqueue_command("RESUME", {"source": "cli"})
    logger.info("Status bot di-reset ke RUNNING via CLI resume.")
    print("[OK] Status bot di-reset ke RUNNING.")
    return 0


def _run_execution_mode(
    runner: TradingBotRunner,
    config: BotConfig,
    args: argparse.Namespace,
    logger: Any,
) -> int:
    reconcile = runner.startup_check()
    if not reconcile.ok:
        print(
            f"[HALTED] Rekonsiliasi startup gagal: {'; '.join(reconcile.mismatches)}",
            file=sys.stderr,
        )
        return 1

    if getattr(args, "once", False):
        res = runner.run_once()
        print(
            f"[OK] Siklus {res.mode} selesai | Watchlist: {res.watchlist_size} | "
            f"Sinyal: {len(res.signals_generated)} | Dibuka: {len(res.positions_opened)} | "
            f"Ditutup: {res.positions_closed} | Equity: {res.equity:.2f} | Halted: {res.halted}"
        )
        for pos in res.positions_opened:
            print(
                f"  + POSISI #{pos.id} {pos.symbol}: qty={pos.qty:.6g}, "
                f"entry={pos.entry:.6g}, stop={pos.stop:.6g}, tp1={pos.tp1:.6g}"
            )
        return 0

    with ProcessLock(config.paths.lock_file):
        scheduler = BlockingScheduler(timezone=UTC)
        state = {
            "prev_wall": runner.clock.now_ts(),
            "prev_mono": runner.clock.monotonic(),
        }

        def _job() -> None:
            curr_wall = runner.clock.now_ts()
            curr_mono = runner.clock.monotonic()
            jump = detect_clock_jump(state["prev_wall"], state["prev_mono"], curr_wall, curr_mono)
            if jump is not None:
                logger.warning("Terdeteksi lompatan jam/sleep sebesar %.1f detik.", jump)
                runner.position_manager.recover_from_downtime(now_ts=int(curr_wall))
            state["prev_wall"] = curr_wall
            state["prev_mono"] = curr_mono

            res = runner.run_once()
            logger.info(
                "Siklus %s: watchlist=%d sinyal=%d buka=%d tutup=%d equity=%.2f halted=%s",
                res.mode,
                res.watchlist_size,
                len(res.signals_generated),
                len(res.positions_opened),
                res.positions_closed,
                res.equity,
                res.halted,
            )

        def _shutdown_handler(signum: int, _frame: Any) -> None:
            logger.info("Menerima sinyal %d, menghentikan scheduler secara rapi.", signum)
            scheduler.shutdown(wait=False)

        os_signal.signal(os_signal.SIGINT, _shutdown_handler)
        os_signal.signal(os_signal.SIGTERM, _shutdown_handler)

        _job()
        scheduler.add_job(_job, "interval", minutes=config.scanner.interval_min)
        logger.info(
            "Mode %s berjalan (interval %d menit). Tekan Ctrl+C untuk berhenti.",
            runner.mode.value,
            config.scanner.interval_min,
        )
        scheduler.start()
    return 0


def _handle_paper(
    config: BotConfig,
    db: Database,
    repo: BaseRepository,
    args: argparse.Namespace,
    logger: Any,
    *,
    clock: Clock | None = None,
    exchange_factory: Callable[[BotConfig], ExchangeClient] | None = None,
) -> int:
    client = _build_exchange(config, logger, exchange_factory)
    try:
        client.check_connectivity()
    except ExchangeConnectivityError as exc:
        repo.record_error("paper", str(exc))
        logger.error("%s", exc)
        print(f"[GAGAL] {exc}", file=sys.stderr)
        return 1

    cache = OHLCVCache(config.paths.data_dir)
    broker = PaperBroker(config, client, db, clock=clock, logger=logger, mode_label="paper")
    runner = TradingBotRunner(
        config,
        client,
        db,
        cache,
        broker,
        mode=Mode.PAPER,
        clock=clock,
        logger=logger,
    )
    return _run_execution_mode(runner, config, args, logger)


def _handle_semi(
    config: BotConfig,
    db: Database,
    repo: BaseRepository,
    args: argparse.Namespace,
    input_fn: Callable[[str], str],
    logger: Any,
    *,
    clock: Clock | None = None,
    exchange_factory: Callable[[BotConfig], ExchangeClient] | None = None,
) -> int:
    if config.execution_target == ExecutionTarget.LIVE:
        if config.llm.enabled and config.llm.role == "strategy":
            raise LiveSafetyError(
                "LLM role 'strategy' diblokir pada target eksekusi live; hanya untuk signal/paper."
            )
        if not config.live_enabled or not getattr(args, "i_understand_the_risk", False):
            check_live_safeguards(
                config,
                cli_ack_risk=bool(getattr(args, "i_understand_the_risk", False)),
                confirmation_text=None,
            )
        try:
            typed = input_fn(
                "SEMI TARGET LIVE (MODAL NYATA). Ketik 'LIVE' untuk melanjutkan: "
            ).strip()
        except EOFError:
            typed = ""
        check_live_safeguards(config, cli_ack_risk=True, confirmation_text=typed)

    client = _build_exchange(config, logger, exchange_factory)
    if config.execution_target == ExecutionTarget.LIVE and not client.has_credentials():
        raise LiveSafetyError(
            "Mode semi execution_target=live ditolak: API key/secret exchange tidak tersedia."
        )

    try:
        client.check_connectivity()
    except ExchangeConnectivityError as exc:
        repo.record_error("semi", str(exc))
        logger.error("%s", exc)
        print(f"[GAGAL] {exc}", file=sys.stderr)
        return 1

    cache = OHLCVCache(config.paths.data_dir)
    if config.execution_target == ExecutionTarget.LIVE:
        notifier = NotificationService(db, config, clock=clock, logger=logger)
        broker: Any = LiveBroker(
            config, client, db, clock=clock, notifier=notifier, logger=logger, mode_label="live"
        )
    else:
        broker = PaperBroker(config, client, db, clock=clock, logger=logger, mode_label="paper")

    runner = TradingBotRunner(
        config,
        client,
        db,
        cache,
        broker,
        mode=Mode.SEMI,
        clock=clock,
        logger=logger,
    )
    return _run_execution_mode(runner, config, args, logger)


def _handle_llm_test(
    config: BotConfig,
    db: Database,
    logger: Any,
    *,
    clock: Clock | None = None,
) -> int:
    try:
        from src.llm.service import LLMService
    except ImportError as exc:
        print(
            f"[ERROR] Dependency LLM belum terpasang ({exc}). "
            "Jalankan: pip install -r requirements-llm.txt",
            file=sys.stderr,
        )
        return 1

    svc = LLMService(config, db, clock=clock, logger=logger)
    res = svc.test_connection()
    if not res.get("ok"):
        print(f"[GAGAL] Tes LLM gagal: {res.get('error')}", file=sys.stderr)
        return 1

    print(
        f"[OK] LLM terhubung | Provider: {res['provider']} | Model: {res['model']} | "
        f"Latensi: {res['latency_ms']:.1f}ms | "
        f"Token: {res['input_tokens']}+{res['output_tokens']} | "
        f"Biaya: ${res['cost_usd']:.6f}"
    )
    print(f"  Output JSON valid: {res['output']}")
    return 0


def _handle_llm_report(
    config: BotConfig,
    db: Database,
    args: argparse.Namespace,
    *,
    clock: Clock | None = None,
) -> int:
    try:
        from src.llm.report import LLMABReportGenerator
    except ImportError as exc:
        print(
            f"[ERROR] Modul laporan LLM gagal dimuat ({exc}). "
            "Jalankan: pip install -r requirements-llm.txt",
            file=sys.stderr,
        )
        return 1

    gen = LLMABReportGenerator(config, db, clock=clock)
    out_path, metrics = gen.generate(output_path=getattr(args, "output", None))
    print(
        f"[OK] Laporan A/B LLM tersimpan di {out_path} | "
        f"Total panggilan LLM: {metrics['total_llm_ok_calls']}"
    )
    if metrics["sample_warning"]:
        print("[PERINGATAN] Sampel evaluasi LLM < 50: belum signifikan secara statistik.")
    return 0


def _handle_live(
    config: BotConfig,
    db: Database,
    repo: BaseRepository,
    args: argparse.Namespace,
    input_fn: Callable[[str], str],
    logger: Any,
    *,
    clock: Clock | None = None,
    exchange_factory: Callable[[BotConfig], ExchangeClient] | None = None,
) -> int:
    if config.llm.enabled and config.llm.role == "strategy":
        raise LiveSafetyError(
            "LLM role 'strategy' diblokir pada mode live; hanya diperbolehkan di signal/paper."
        )
    if not config.live_enabled or not getattr(args, "i_understand_the_risk", False):
        check_live_safeguards(
            config,
            cli_ack_risk=bool(getattr(args, "i_understand_the_risk", False)),
            confirmation_text=None,
        )

    try:
        typed = input_fn("PERINGATAN MODAL NYATA. Ketik 'LIVE' untuk melanjutkan: ").strip()
    except EOFError:
        typed = ""

    check_live_safeguards(config, cli_ack_risk=True, confirmation_text=typed)

    client = _build_exchange(config, logger, exchange_factory)
    if not client.has_credentials():
        raise LiveSafetyError(
            "Mode live ditolak: kredensial API exchange belum dikonfigurasi di environment."
        )

    try:
        client.check_connectivity()
    except ExchangeConnectivityError as exc:
        repo.record_error("live", str(exc))
        logger.error("%s", exc)
        print(f"[GAGAL] {exc}", file=sys.stderr)
        return 1

    cache = OHLCVCache(config.paths.data_dir)
    notifier = NotificationService(db, config, clock=clock, logger=logger)
    broker = LiveBroker(
        config, client, db, clock=clock, notifier=notifier, logger=logger, mode_label="live"
    )
    runner = TradingBotRunner(
        config,
        client,
        db,
        cache,
        broker,
        mode=Mode.LIVE,
        notifier=notifier,
        clock=clock,
        logger=logger,
    )
    logger.warning("Mode LIVE diaktifkan oleh operator (testnet=%s).", config.live.use_testnet)
    return _run_execution_mode(runner, config, args, logger)


def _handle_backtest(config: BotConfig, db: Database, args: argparse.Namespace) -> int:
    from dataclasses import replace

    eff_config = config
    strat_override = getattr(args, "strategy", None)
    if strat_override:
        eff_config = replace(
            config, strategy=replace(config.strategy, name=str(strat_override).lower())
        )

    cache = OHLCVCache(eff_config.paths.data_dir)
    ex_id = (args.exchange or eff_config.exchange_id).lower()
    tf_sig = eff_config.strategy.tf_signal
    tf_conf = eff_config.strategy.tf_confirm

    if args.pairs:
        target_pairs = [p.strip().upper() for p in args.pairs if p.strip()]
    else:
        cached = cache.list_cached_files(exchange_id=ex_id)
        target_pairs = sorted({sym for _ex, tf, sym, _fmt, _p in cached if tf == tf_sig})

    if not target_pairs:
        print(
            f"[ERROR] Tidak ada data OHLCV '{tf_sig}' untuk exchange '{ex_id}' "
            f"di {eff_config.paths.data_dir}. Jalankan 'python main.py data download' dulu.",
            file=sys.stderr,
        )
        return 1

    ohlcv_sig = {}
    ohlcv_conf = {}
    for sym in target_pairs:
        df_s = cache.load(ex_id, sym, tf_sig)
        df_c = cache.load(ex_id, sym, tf_conf)
        if len(df_s) > 0 and len(df_c) > 0:
            ohlcv_sig[sym] = df_s
            ohlcv_conf[sym] = df_c

    if not ohlcv_sig:
        print(
            f"[ERROR] Data OHLCV lengkap ({tf_sig} + {tf_conf}) tidak ada untuk {target_pairs}.",
            file=sys.stderr,
        )
        return 1

    regime_df = None
    if eff_config.strategy.regime_symbol:
        loaded_reg = cache.load(
            ex_id, eff_config.strategy.regime_symbol, eff_config.strategy.regime_tf
        )
        if len(loaded_reg) > 0:
            regime_df = loaded_reg
        else:
            print(
                f"[PERINGATAN] Data rezim {eff_config.strategy.regime_symbol} "
                f"({eff_config.strategy.regime_tf}) tidak ditemukan di cache '{ex_id}'.",
                file=sys.stderr,
            )

    engine = BacktestEngine(eff_config)
    if args.mode == "scanner":
        result = engine.run_scanner_replay(db, ohlcv_sig, ohlcv_conf, regime_df=regime_df)
    else:
        result = engine.run_pairs(ohlcv_sig, ohlcv_conf, regime_df=regime_df)

    is_oos = run_is_oos_split(ohlcv_sig, ohlcv_conf, eff_config, regime_df=regime_df)
    wf = (
        run_walk_forward(ohlcv_sig, ohlcv_conf, eff_config, regime_df=regime_df)
        if getattr(args, "walk_forward", False)
        else None
    )
    sens = (
        run_sensitivity_analysis(ohlcv_sig, ohlcv_conf, eff_config, regime_df=regime_df)
        if getattr(args, "sensitivity", False)
        else None
    )

    out_dir = args.output_dir or eff_config.paths.reports_dir
    prefix = (
        f"backtest_{args.mode}"
        if eff_config.strategy.name == "three_phase"
        else f"backtest_{args.mode}_{eff_config.strategy.name}"
    )
    artifacts = save_backtest_artifacts(
        result,
        out_dir,
        is_oos=is_oos,
        walk_forward=wf,
        sensitivity=sens,
        prefix=prefix,
    )

    m = result.metrics
    print(
        f"[OK] Backtest ({args.mode}, {eff_config.strategy.name}) selesai | "
        f"Pair: {len(result.symbols)} | Trades: {m['trade_count']} | "
        f"Win rate: {m['win_rate_pct']:.2f}% | Return: {m['total_return_pct']:+.2f}% | "
        f"MaxDD: {m['max_drawdown_pct']:.2f}% | PF: {m['profit_factor']} | "
        f"Exp: {m['expectancy_r']:+.3f} R"
    )
    print(f"  Laporan: {artifacts['report']} | Trades CSV: {artifacts['trades']}")
    for warn in result.warnings:
        print(f"  [PERINGATAN] {warn}")
    if is_oos.get("overfitting_warning"):
        print("  [PERINGATAN] Out-of-sample jauh lebih buruk dari in-sample (indikasi overfit).")
    return 0


def main(
    argv: Sequence[str] | None = None,
    *,
    exchange_factory: Callable[[BotConfig], ExchangeClient] | None = None,
    clock: Clock | None = None,
    input_fn: Callable[[str], str] = input,
) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    try:
        config, db, repo, logger = _init_runtime(args.config, args.env)
    except BotError as exc:
        print(f"[ERROR] {exc}", file=sys.stderr)
        return 1

    try:
        if args.command == "healthcheck":
            return _handle_healthcheck(config, repo, logger, exchange_factory=exchange_factory)
        if args.command == "scan":
            return _handle_scan(
                config, db, repo, logger, clock=clock, exchange_factory=exchange_factory
            )
        if args.command == "signal":
            return _handle_signal(
                config, db, repo, args, logger, clock=clock, exchange_factory=exchange_factory
            )
        if args.command == "paper":
            return _handle_paper(
                config, db, repo, args, logger, clock=clock, exchange_factory=exchange_factory
            )
        if args.command == "semi":
            return _handle_semi(
                config,
                db,
                repo,
                args,
                input_fn=input_fn,
                logger=logger,
                clock=clock,
                exchange_factory=exchange_factory,
            )
        if args.command == "backtest":
            return _handle_backtest(config, db, args)
        if args.command == "report":
            return _handle_report(config, db, args, clock=clock)
        if args.command == "dashboard":
            return _handle_dashboard(config, args)
        if args.command == "data" and args.data_command == "download":
            return _handle_data_download(
                config, db, repo, args, logger, clock=clock, exchange_factory=exchange_factory
            )
        if args.command == "data" and args.data_command == "check":
            return _handle_data_check(config, args)
        if args.command == "llm" and args.llm_command == "test":
            return _handle_llm_test(config, db, logger, clock=clock)
        if args.command == "llm" and args.llm_command == "report":
            return _handle_llm_report(config, db, args, clock=clock)
        if args.command == "stop":
            return _handle_stop(config, repo, logger)
        if args.command == "resume":
            return _handle_resume(config, repo, logger)
        if args.command == "live":
            return _handle_live(
                config,
                db,
                repo,
                args,
                input_fn=input_fn,
                logger=logger,
                clock=clock,
                exchange_factory=exchange_factory,
            )
    except LiveSafetyError as exc:
        logger.error("Penolakan mode live: %s", exc)
        print(f"[DITOLAK] {exc}", file=sys.stderr)
        return 1
    except BotError as exc:
        logger.error("Kesalahan eksekusi CLI: %s", exc)
        print(f"[ERROR] {exc}", file=sys.stderr)
        return 1

    print(f"[ERROR] Perintah tidak dikenal: {args.command}", file=sys.stderr)
    return 1


if __name__ == "__main__":
    sys.exit(main())
