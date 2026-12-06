# Bot Swing/Intraday Top Gainers (Crypto Spot, Fedora Local)

Bot pemindai anomali volume dan setup pullback pasca-pump untuk pasar spot kripto yang berjalan penuh di laptop Linux (Fedora) menggunakan state persisten SQLite WAL. Mode bawaan adalah **signal-only (`mode: signal`, `live_enabled: false`)** untuk mengumpulkan data forward outcome dan mengukur apakah strategi memiliki edge nyata setelah biaya transaksi dan slippage.

> **Peringatan Risiko & Kejujuran Performa:** Tidak ada jaminan profit. Pada uji benchmark independen 60 hari terhadap Freqtrade menggunakan data publik OKX (`20261009-20261206`, 5 pair altcoin saat rata-rata pasar turun `-40.56%`), strategi 3 fase menghasilkan **-6.14% (-61.45 USDT)** dengan biaya penuh (`0.1% fee + 0.3% slippage` per sisi, Profit Factor `0.367`, Win Rate `12.00%`, 25 trade) dan **-2.12%** pada simulasi tanpa slippage (26 trade; lihat rincian lengkap di [docs/benchmark.md](docs/benchmark.md)). Jumlah sampel masih `< 100` dan didominasi fase koreksi pasar, sehingga bot tidak layak dijalankan pada modal riil sebelum tervalidasi di mode `signal` dan `paper`.

---

## Daftar Isi
1. [Instalasi & Lingkungan Fedora Linux](#1-instalasi--lingkungan-fedora-linux)
2. [Arsitektur Proyek](#2-arsitektur-proyek)
3. [Referensi Perintah CLI](#3-referensi-perintah-cli)
4. [4 Mode Operasi & 4 Lapisan Pengaman Live](#4-4-mode-operasi--4-lapisan-pengaman-live)
5. [Manajemen Risiko, Exit Rules, Ketahanan Laptop & Kill Switch](#5-manajemen-risiko-exit-rules-ketahanan-laptop--kill-switch)
6. [Modul LLM Opsional (Nonaktif Default)](#6-modul-llm-opsional-nonaktif-default)
7. [Kriteria Promosi Mode (Signal -> Paper -> Live)](#7-kriteria-promosi-mode-signal---paper---live)
8. [Atribusi Open Source & Lisensi](#8-atribusi-open-source--lisensi)

---

## 1. Instalasi & Lingkungan Fedora Linux

Bot dirancang khusus untuk **Fedora Linux** dengan Python 3.11+ di dalam virtualenv `.venv` (jangan memakai `sudo pip`).

### Prasyarat & Pemasangan Inti

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
```

Salin file konfigurasi contoh sebelum menjalankan bot (gunakan `config.portfolio.example.yaml` untuk portofolio forward test v3 `three_phase_v2` + `trend_breakout_v1`; panduan lengkap Fedora & `git clone` private GitHub tersedia di [docs/fedora_setup.md](docs/fedora_setup.md)):

```bash
cp config.portfolio.example.yaml config.yaml
cp .env.example .env
```

Mode publik (`healthcheck`, `scan`, `signal`, `data download`, `backtest`, `report`, `paper`) **tidak membutuhkan API key**. API key di `.env` (`EXCHANGE_API_KEY`, `EXCHANGE_API_SECRET` atau `TESTNET_API_KEY`, `TESTNET_API_SECRET`) hanya diperlukan bila Anda menguji testnet atau mengaktifkan mode live secara eksplisit.

### Pemasangan Opsional Modul LLM

Engine inti berjalan penuh tanpa dependensi LLM. Jika ingin mengaktifkan modul `src/llm/`, pasang paket tambahan secara terpisah:

```bash
pip install -r requirements-llm.txt
```

### Menjalankan Secara Aman dari Sleep Laptop (`run.sh`)

Skrip [run.sh](run.sh) menggunakan `systemd-inhibit --what=sleep --why="trading bot"` agar laptop Fedora tidak otomatis sleep selama proses berjalan:

```bash
chmod +x run.sh
./run.sh signal
./run.sh paper
./run.sh dashboard
```

### Contoh Unit `systemd --user` (Manual, Tidak Aktif Otomatis)

Unit contoh tersedia di [systemd/bot.service](systemd/bot.service) dan [systemd/dashboard.service](systemd/dashboard.service) dengan `Restart=on-failure`. Pemasangannya bersifat manual:

```bash
mkdir -p ~/.config/systemd/user
cp systemd/bot.service systemd/dashboard.service ~/.config/systemd/user/
systemctl --user daemon-reload
systemctl --user enable --now bot.service
systemctl --user enable --now dashboard.service
```

---

## 2. Arsitektur Proyek

```text
TradingOtonomCrypto/
|-- main.py                     # Entrypoint CLI terpadu
|-- config.example.yaml         # Konfigurasi default aman (mode signal, live false, llm false)
|-- .env.example                # Template variabel rahasia (.env diabaikan git)
|-- requirements.txt            # Dependensi inti terpin (tanpa paket LLM)
|-- requirements-llm.txt        # Dependensi opsional LLM (pydantic, httpx)
|-- run.sh                      # Wrapper bash dengan systemd-inhibit
|-- systemd/
|   |-- bot.service             # Contoh unit systemd --user untuk runner bot
|   `-- dashboard.service       # Contoh unit systemd --user untuk Streamlit dashboard
|-- docs/
|   |-- research.md             # Riset referensi open source & checklist anti-lookahead (Tahap 0)
|   `-- benchmark.md            # Perbandingan independen vs Freqtrade (Tahap 6B)
|-- benchmarks/freqtrade/       # Sandbox terpisah benchmark Freqtrade (venv & GPLv3 terisolasi)
|-- src/
|   |-- core/                   # Config loader ketat, Clock (UTC), ProcessLock, logger + redaksi secret
|   |-- storage/                # Koneksi SQLite mode WAL, migrasi skema, BaseRepository, audit state
|   |-- exchange/               # Wrapper ccxt sync (enableRateLimit, retry, circuit breaker, precision)
|   |-- data/                   # Downloader pagination/resume, cache Parquet/CSV, validator, snapshot collector
|   |-- scanner/                # Filter top gainers/volume spike, whitelist JUP/SUPER, depth +/-1%, watchlist
|   |-- strategy/               # Interface Strategy, indikator kausal (EMA, VWAP, vol shift), ThreePhasePullbackStrategy
|   |-- notify/                 # Notifikasi log, desktop libnotify + PipeWire/PulseAudio, Telegram opsional
|   |-- tracker/                # SignalRepository, forward outcome (+15m..+48h), laporan Markdown, SignalModeRunner
|   |-- dashboard/              # UI Streamlit lokal 127.0.0.1:8501 (read/queue DB only, tanpa API key)
|   |-- backtest/               # Engine event-driven bebas look-ahead (Mode 1 pairs & Mode 2 scanner replay)
|   |-- risk/                   # RiskManager non-bypassable (sizing Decimal, batas rugi harian, pause/halt)
|   |-- execution/              # Broker abstraction, PaperBroker, LiveBroker, PositionManager, gap recovery
|   `-- llm/                    # Add-on opsional provider-agnostic (diimpor hanya jika llm.enabled: true)
`-- tests/                      # Suite unit, hardening fault injection, & mock-HTTP offline (pytest)
```

---

## 3. Referensi Perintah CLI

Seluruh perintah menerima opsi global `--config <path>` (default `config.yaml`) dan `--env <path>` (default `.env`).

| Perintah | Fungsi |
| --- | --- |
| `python main.py healthcheck` | Validasi config, inisialisasi DB SQLite WAL, dan uji endpoint publik exchange |
| `python main.py scan` | Jalankan satu siklus scanner top gainers + likuiditas dan simpan snapshot |
| `python main.py signal [--once]` | Jalankan mode sinyal saja (scanner, strategi 3 fase, notifikasi, outcome tracker) |
| `python main.py paper [--once]` | Jalankan mode paper trading penuh dengan simulasi slippage, fee, dan eksekusi |
| `python main.py semi [--once] [--i-understand-the-risk]` | Mode semi-otomatis: sinyal masuk status `pending`, menunggu approval manual |
| `python main.py live [--once] [--i-understand-the-risk]` | Mode trading spot live (diblokir default hingga seluruh 4 pengaman terpenuhi) |
| `python main.py data download [--days N] [--pairs ...] [--timeframes ...] [--format parquet\|csv]` | Unduh dan simpan cache OHLCV historis dengan resume checkpoint |
| `python main.py data check [--exchange NAME]` | Audit integritas cache OHLCV (duplikat, gap, bar tidak urut, OHLC tidak valid) |
| `python main.py backtest [--mode pairs\|scanner] [--pairs ...] [--exchange NAME] [--walk-forward] [--sensitivity] [--output-dir DIR]` | Jalankan backtest historis, walk-forward, dan uji sensitivitas parameter/biaya |
| `python main.py report [--forward] [--frozen-after TS] [--resamples N] [--output PATH]` | Hasilkan laporan sinyal atau laporan forward test v3 (`--forward`: bootstrap >= 10.000, CI 80/95%, verdict 3 tingkat ke `reports/forward_report.md`) |
| `python main.py dashboard` | Jalankan dashboard Streamlit lokal di `127.0.0.1:8501` |
| `python main.py stop` | Aktifkan kill switch (tulis file `STOP`, kirim perintah `STOP`, hentikan bot) |
| `python main.py resume` | Hapus `STOP` dan reset status `HALTED`/`STOPPED` setelah verifikasi manual |
| `python main.py llm test` | Uji konektivitas, validasi JSON Pydantic, latensi, dan estimasi biaya provider LLM |
| `python main.py llm report [--output PATH]` | Buat laporan perbandingan A/B performa Advisor dan Strategy LLM per model |

Catatan jaringan: jika endpoint publik Binance (`api.binance.com`) terkena pembatasan wilayah (HTTP 451), ganti `exchange_id` di `config.yaml` (misalnya `okx` atau `bybit`) lalu verifikasi ulang dengan `python main.py healthcheck`.

---

## 4. 4 Mode Operasi & 4 Lapisan Pengaman Live

1. **`signal` (Default):** Memindai pasar, mencatat sinyal, mengirim notifikasi desktop, dan mengevaluasi hasil forward (`+15m`, `+1h`, `+4h`, `+24h`, `+48h`, first-touch SL/TP) tanpa menyentuh order.
2. **`paper`:** Menjalankan seluruh alur `RiskManager`, `PaperBroker`, slippage guard, partial TP1, trailing stop, time stop, dan pemulihan downtime dengan saldo virtual.
3. **`semi`:** Sinyal yang lolos risk check berstatus `pending` dengan jendela konfirmasi 5 menit (`EXPIRED` jika lewat) dan tetap memvalidasi ulang drift harga di dashboard tab **Kontrol & Semi** sebelum dieksekusi ke `execution_target` (`paper` atau `live`).
4. **`live`:** Eksekusi spot long-only nyata (tanpa futures/margin/short). Diblokir total secara default kecuali **keempat lapisan pengaman** lolos berurutan:
   - Flag konfigurasi `live_enabled: true` secara eksplisit di `config.yaml`.
   - Argumen CLI `--i-understand-the-risk` disertakan saat menjalankan perintah.
   - Konfirmasi interaktif di terminal dengan mengetik persis kata `LIVE`.
   - Kredensial API valid terbaca dari `.env`, plus batas keras modal (`live.max_total_capital_usdt: 100.0`, `live.max_capital_per_trade_usdt: 50.0`), filter slippage, timeout order 30 detik, dan penempatan exchange Stop Loss wajib (bila penempatan SL di exchange gagal, bot segera menutup market sell darurat dan beralih ke `HALTED`).

Dashboard Streamlit (`127.0.0.1` only) dirancang khusus agar **tidak pernah memuat API key**, menolak pengalihan mode ke `live` dari antarmuka web, dan hanya menulis antrean perintah ke tabel SQLite `commands`.

---

## 5. Manajemen Risiko, Exit Rules, Ketahanan Laptop & Kill Switch

Parameter inti pada `RiskManager` divalidasi oleh schema `config.py` agar tidak dapat dimatikan atau diset ke nilai nol/ekstrem:

- **Position Sizing & Konsistensi:** Berbasis risiko per trade (`risk_per_trade_pct: 0.5%`), dikurangkan dengan presisi `Decimal` antara `entry` dan `stop`, dibatasi oleh `max_positions: 3`, `max_exposure_per_coin_pct: 30%`, serta pembulatan `step_size`/`min_notional` pasar spot.
- **Pembatas Kerugian Otomatis:**
  - `daily_loss_limit_pct: 2.0%` per hari kalender trading (berhenti membuka posisi baru sampai hari berganti).
  - `max_consecutive_sl: 3` kali beruntun menjeda bot sementara.
  - `max_drawdown_pct: 10.0%` dari peak equity langsung menetapkan status `HALTED` permanen hingga inspeksi manual.
  - Cooldown per koin `cooldown_after_sl_hours: 6.0` jam setelah terkena SL.
- **Aturan Exit Konservatif:**
  - SL maksimal `sl_max_pct: 4.0%`; bila candle yang sama menyentuh SL dan TP1, **SL selalu diprioritaskan lebih dulu**.
  - TP1 pada `+4.0%` menutup `50%` posisi (`tp1_fraction: 0.5`), menggeser stop ke breakeven + buffer biaya, lalu sisanya mengikuti trailing stop `2.5%`.
  - Time stop `48` jam apabila gain `< 1.0%`, serta emergency exit apabila candle konfirmasi 1h berbalik merah dengan volume >= `3x` rata-rata 20 bar.
- **Ketahanan Sleep/Offline Laptop:** Mendeteksi lonjakan jam sistem (`sleep gap`), memperbarui data OHLCV yang tertinggal saat bangun, mengevaluasi posisi terbuka secara kronologis pada candle yang terlewat, dan menjalankan startup reconciliation terhadap order/saldo pada broker live.
- **Kill Switch:** Dapat dipicu kapan saja via `touch STOP`, `python main.py stop`, atau tombol darurat di dashboard; mencegah siklus baru dan menutup runner secara bersih.

---

## 6. Modul LLM Opsional (Nonaktif Default)

Modul LLM (`src/llm/`) bersifat add-on murni dan **nonaktif secara default (`llm.enabled: false`)**. Saat mati, tidak ada modul LLM atau dependensi `pydantic`/`httpx` yang diimpor oleh runtime maupun backtest. Backtest engine selalu mengabaikan LLM untuk menjaga keaslian uji historis deterministik.

- **Provider-Agnostic via Config:** Adapter seragam `LLMClient.complete(messages, schema, timeout)` mendukung `openai_compatible` (DeepSeek, OpenRouter, Groq, Together, LM Studio, dll.), `anthropic`, `gemini`, dan `local` (Ollama). Nama model, `base_url`, variabel environment key (`api_key_env`), dan harga token per 1M diatur sepenuhnya dari `config.yaml` tanpa nilai hardcode.
- **Fallback & Fail-Safe:** Mendukung daftar `llm.fallback_providers`; jika penyedia utama gagal/timeout atau mengembalikan JSON invalid (gagal validasi Pydantic), bot otomatis mencoba fallback atau mengabaikan output LLM tanpa mengganggu strategi utama. Jika `llm.enabled: true` namun key/model kosong, bot tetap berjalan dengan LLM nonaktif disertai log peringatan.
- **Dua Peran (`llm.role`):**
  1. `advisor` (disarankan): Memberi `risk_score` (0-100), `confidence`, dan ringkasan alasan terstruktur pada sinyal yang **sudah lolos strategi 3 fase**, lalu menampilkannya di notifikasi dan dashboard. Advisor tidak dapat membuat atau membatalkan sinyal.
  2. `strategy` (eksperimen): `LLMStrategy` berjalan berdampingan dengan strategi 3 fase hanya pada mode `signal` dan `paper`, sementara entry/stop/sizing deterministik tetap dipegang penuh oleh kode dan `RiskManager`. Peran `strategy` **diblokir keras di mode `live`**.
- **Keamanan Prompt, Kuota, & Audit A/B:** Seluruh teks eksternal disanitasi dan dibungkus tag `<external_data_not_instructions>` sebelum dikirim; input strategi memakai fitur numerik terhitung alih-alih bar OHLCV mentah. Setiap panggilan diaudit ke tabel SQLite `llm_decisions` beserta latensi, token, biaya USD, batas `max_calls_per_hour` / `daily_budget_usd`, dan dievaluasi dengan `python main.py llm test` serta `python main.py llm report`.

---

## 7. Kriteria Promosi Mode (`Signal -> Paper -> Live`)

Jangan memindahkan modal riil sebelum seluruh syarat berikut terpenuhi pada riwayat Anda sendiri:

1. **Tahap `signal`:** Minimal 100 sinyal tercatat dengan outcome forward lengkap (`+15m` hingga `+48h`), expectancy positif sesudah estimasi fee dan slippage, serta tidak ada error sinkronisasi data.
2. **Tahap `paper`:** Berjalan konsisten minimal beberapa minggu (termasuk melewati kondisi laptop sleep/restart), win rate, profit factor, dan drawdown nyata selaras dengan hasil backtest out-of-sample/walk-forward, serta nol anomali rekonsiliasi.
3. **Tahap `semi` -> `live`:** Uji dengan modal sangat kecil di bawah batas `live.max_total_capital_usdt` dan pastikan eksekusi riil tidak melebihi batas slippage (`max_slippage_pct`).

---

## 8. Atribusi Open Source & Lisensi

Desain modul proyek ini terinspirasi dari studi baca-saja repositori open source yang dirangkum di [docs/research.md](docs/research.md):

- **`freqtrade/freqtrade`** (GNU GPLv3): Inspirasi arsitektur pemisahan interface strategi, alignment anti-lookahead timeframe konfirmasi, filter pairlist bertahap, prioritas exit intrabar konservatif, serta metodologi `lookahead-analysis` dan `recursive-analysis` yang dijadikan pembanding independen pada [docs/benchmark.md](docs/benchmark.md). Seluruh kode di `src/` ditulis ulang dari nol agar bebas dari kewajiban copyleft GPLv3.
- **`freqtrade/freqtrade-strategies`** (GNU GPLv3): Pola baseline volume `.shift(1)` dan kesadaran anti-pola kebocoran indikator global.
- **`itstofi/trade-alerts`** (MIT), **`brianleect/binance-pump-alerts`**, & **`San4ouzs/Crypto-volume-spike-bot`**: Referensi konseptual deteksi anomali lonjakan volume/harga serta proteksi whitelist token spot sah (`JUP`, `SUPER`) dari filter substring leveraged token.
