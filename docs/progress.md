# Progres Master Prompt v3 (Evidence-First)

## Langkah 1: Rapikan Branch, Freeze Parameter, Log Eksperimen, & Review Independen
- **Branch:** `feature/trend-breakout-v3` -> **MERGED ke `main`**
- **Status:** SELESAI (Review Independen Putaran 2: `VERDICT: APPROVE`, `ruff` bersih, `pytest`: 92 lulus)
- **Artefak:**
  - `src/strategy/trend_breakout.py` + pembaruan indikator kausal (`atr`, `donchian_*_prior`, `align_regime_timeframe`)
  - `config.trend_breakout.example.yaml` (sizing beku `risk_per_trade_pct: 0.35`, `max_positions: 3`, `max_exposure_per_coin_pct: 20.0`, `max_drawdown_pct: 10.0`; historis 3y: `PF 1.83`, `MaxDD 9.17%`, `Return +24.95%` vs B&H `-18.13%`)
  - `docs/frozen_params.yaml`, `docs/experiment_log.md` (43 varian), `docs/engine_changes.md`, `docs/data_manifest.md` (64 file OKX)
  - `tests/test_trend_breakout.py` (9 test komprehensif: non-vacuous anti-lookahead, batas 4h/1d, SL vs Donchian, B1-B4)

## Langkah 2: Portofolio Dual-Strategi Mode Signal, Snapshot 5 Menit, & Gap Handling
- **Branch:** `feature/portfolio-forward-signal` -> **MERGED ke `main`**
- **Status:** SELESAI (Review Independen Putaran 2: `VERDICT: APPROVE`, `ruff` bersih, `pytest`: 99 lulus)
- **Artefak:**
  - Migrasi SQLite v3 (`src/storage/schema.py`): kolom `strategy_id` & `frozen_config_hash` di `signals`, `strategy_id` di `positions`, serta tabel `downtime_gaps`
  - `src/core/config.py`: parser blok opsional `portfolio:` dengan hash SHA-256 deterministik (`compute_frozen_config_hash`)
  - `config.portfolio.example.yaml`: preset beku berdampingan `three_phase_v2` (scanner watchlist `1h/4h`) + `trend_breakout_v1` (12 pair likuid tetap `4h/1d`), `mode: signal`, `live_enabled: false`, `llm.enabled: false`
  - `src/tracker/signal_runner.py`, `src/tracker/repository.py`, `src/notify/base.py`: isolasi active/cooldown per `strategy_id`, label `btc_regime`, notifikasi bertag `[strategy_id]`, deteksi & backfill gap/sleep laptop dengan fallback OKX/cache
  - `run.sh` (mendukung `--config`), `docs/fedora_setup.md` (panduan git clone private GitHub, `run.sh`, `systemd --user`)
  - `tests/test_portfolio_signal.py` (7 test komprehensif)

## Langkah 3: Penyempurnaan Dashboard Per-Strategi, Gap Log, & Kontrol Mode Signal (Tanpa Ubah Strategi)
- **Branch:** `feature/dashboard-signal-hardening` -> **MERGED ke `main`**
- **Status:** SELESAI (Review Independen: `VERDICT: APPROVE`, `ruff` bersih, `pytest`: 100 lulus, nol perubahan strategi)
- **Artefak:**
  - `src/dashboard/queries.py` & `src/dashboard/app.py`: filter per `strategy_id` di halaman Sinyal & Performa Sinyal, tampilan `frozen_config_hash`, resolusi otomatis timeframe OHLCV (1h vs 4h), garis Donchian High pada grafik, tabel **Riwayat Gap / Sleep (`downtime_gaps`)** di halaman Log & Error, tetap nol API key & nol impor `src.llm`
  - `src/tracker/report.py`: dukungan filter opsional `strategy_id` pada `compute_metrics`
  - `src/tracker/signal_runner.py`: pemrosesan antrean perintah dashboard `STOP`/`RESUME` dan sinkronisasi `active_mode` saat restart
  - `tests/test_dashboard.py`: uji isolasi per strategi, resolusi timeframe, `downtime_gaps`, batas nol secret/LLM, dan perintah `STOP`/`RESUME` mode signal

## Langkah 4: Laporan Forward Test Evidence-First (`report --forward`) & Bootstrap >= 10.000
- **Branch:** `feature/forward-report-bootstrap`
- **Status:** Dalam verifikasi, audit Analyst kuantitatif, & review independen
- **Artefak:**
  - `src/tracker/forward_report.py`: `ForwardReportGenerator`, `bootstrap_expectancy` (>= 10.000 resampel deterministik, `P(exp > 0)`, CI 80% & 95%), `compute_deflated_sharpe` (N=43 + Bonferroni), uji ex-top-3, konsistensi 4 jendela waktu, breakdown per koin & per rezim BTC, biaya nyata (fee, slippage, biaya API LLM dari `llm_decisions`), guard hasil mencurigakan (`hit_rate > 70%` / `PF > 3` / `Sharpe > 3`), dan verdict 3 tingkat ketat (`BELUM SIGNIFIKAN` / `TIDAK LOLOS` / `LOLOS KE PAPER`)
  - `main.py`: subperintah `python main.py report --forward [--frozen-after ...] [--resamples 10000] [--output reports/forward_report.md]`
  - `src/dashboard/queries.py` & `src/dashboard/app.py`: halaman baru **Forward Test (v3)** read-only di dashboard lokal
  - `tests/test_forward_report.py`: uji matematika bootstrap/DSR, filter pra-beku, semua 3 tier verdict, tiap kriteria gagal Bagian 1, guard hasil mencurigakan, CLI, dan dashboard provider
