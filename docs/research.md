# Riset Referensi Open Source (Tahap 0)

## 1. Ringkasan Eksekutif & Aturan Lisensi

Riset dilakukan secara baca-saja via `gh` CLI terhadap tiga kategori repositori referensi:

1. **`freqtrade/freqtrade`** (branch `develop`, ~57.6k stars) - Lisensi: **GNU GPLv3** (copyleft kuat).
2. **`freqtrade/freqtrade-strategies`** (branch `main`, ~5.7k stars) - Lisensi: **GNU GPLv3** (copyleft kuat).
3. **CEX Volume Tracker / Alert Sederhana**:
   - `brianleect/binance-pump-alerts` (~155 stars) - Lisensi: **Tanpa lisensi / All Rights Reserved**.
   - `San4ouzs/Crypto-volume-spike-bot` (~2 stars) - Lisensi: **Tanpa lisensi / All Rights Reserved**.
   - `itstofi/trade-alerts` (0 stars) - Lisensi: **MIT**.

**Aturan hukum & desain:** Dilarang menyalin kode dari repo berlisensi GPLv3 maupun repo tanpa lisensi ke proyek ini. Seluruh ide arsitektur ditulis ulang dari nol dengan implementasi mandiri, dan sumber inspirasi akan dicatat di `README.md` mulai Tahap 1.

---

## 2. Analisis per Repositori

### A. `freqtrade/freqtrade`
- **Lisensi:** GNU GPLv3.
- **Ide layak pakai:**
  - **Interface strategi (`freqtrade/strategy/interface.py`):** Pemisahan deterministik `populate_indicators`, `populate_entry_trend`, `populate_exit_trend`, properti `startup_candle_count`, dan flag `process_only_new_candles=True`.
  - **Anti-lookahead multi-timeframe (`strategy_helper.py`):** Fungsi `merge_informative_pair` menggeser timestamp candle timeframe besar maju satu interval sebelum forward-fill, sehingga bar 15m pukul 15:00 hanya melihat bar 1h pukul 14:00 yang sudah close.
  - **Pairlist dinamis modular (`plugins/pairlist/`):** Pipeline berantai `VolumePairList`, `PercentChangePairList`, `SpreadFilter` (`1 - bid / ask`), `AgeFilter` (memeriksa candle `1d` dengan `PeriodicCache`), dan `DelistFilter`. Filter berbasis ticker real-time ditandai `SupportsBacktesting.NO`.
  - **Retry & rate-limit (`exchange/common.py`):** Decorator `@retrier` memakai backoff kuadratik `(max_retries - remaining) ** 2 + 1` khusus error sementara (`DDosProtection`, `TemporaryError`), pengecekan kapabilitas (`EXCHANGE_HAS_REQUIRED`), dan `log_once` untuk mencegah spam log.
  - **Backtesting & laporan (`optimize/backtesting.py`, `optimize_reports.py`):** Prioritas intrabar konservatif (`exit_signal -> stoploss -> ROI -> trailing`, low mendahului high untuk SL), opsi `timeframe_detail` (mis. 5m/1m), dan metrik lengkap (CAGR, Profit Factor, Expectancy, Sharpe, Sortino, Max Drawdown absolut/relatif, breakdown per pair & periode).
  - **Audit bias (`optimize/analysis/`):** `LookaheadAnalysis` (membandingkan run penuh vs run terpotong pada timestamp sinyal) dan `RecursiveAnalysis` (menguji stabilitas indikator pada variasi `startup_candle_count` 199 sampai 1999).
  - **Rekonsiliasi restart (`freqtradebot.py`):** `startup_update_open_orders()` menyinkronkan status order terbuka di SQLite terhadap exchange pada mode live.
- **Kelemahan:** Dependensi berat (SQLAlchemy, TA-Lib C); backtest bawaan mengasumsikan **zero slippage** (order terisi persis di harga target selama masuk rentang `[low, high]`) dan memakai trading limits terbaru bukan historis (sumber selisih penting untuk Tahap 6B); pairlist bawaan belum menyaring kedalaman order book `+/-1%`; mode dry-run tidak mengisi gap candle akibat laptop sleep.
- **Risiko keamanan:** Permukaan serang lebih luas (REST API/UI/plugin eksternal jika salah konfigurasi); penyalinan kode GPLv3 memaksa proyek turunan ikut GPLv3.

### B. `freqtrade/freqtrade-strategies`
- **Lisensi:** GNU GPLv3.
- **Ide layak pakai:** Pola merge multi-timeframe (`InformativeSample.py`); dynamic SL dan breakeven yang memperhitungkan fee dua sisi `open_rate * (1 + fee_open + fee_close)` (`FixedRiskRewardLoss.py`); baseline volume memakai `.shift(1)` agar candle berjalan tidak mencemari rata-rata dirinya (`EMASkipPump.py`); serta katalog nyata anti-pola lookahead di folder `lookahead_bias/` (`.min()`/`.max()` seluruh dataframe dan `MinMaxScaler.fit_transform` penuh).
- **Kelemahan:** Kualitas kode komunitas tidak seragam, banyak strategi usang atau overfit, dan bergantung `talib`/`qtpylib`. Di `FixedRiskRewardLoss.py`, `self.custom_info` disimpan di memori sehingga hilang saat restart atau trade panjang.
- **Risiko keamanan:** Strategi pihak ketiga dapat menyembunyikan lookahead bias atau angka backtest menyesatkan; wajib diaudit ulang memakai data, fee, dan slippage sendiri.

### C. Repo Volume Tracker / Alert Sederhana
- **Lisensi:** `brianleect/binance-pump-alerts` & `San4ouzs/Crypto-volume-spike-bot` tanpa lisensi (All Rights Reserved); `itstofi/trade-alerts` berlisensi MIT.
- **Ide layak pakai:**
  - Kombinasi ambang persentase + z-score volume dan cooldown berbasis SQLite (`Crypto-volume-spike-bot`).
  - Jendela pantau multi-interval dengan pemangkasan buffer berkala agar memori stabil (`binance-pump-alerts`).
  - Fungsi skoring murni deterministik, validasi `math.isfinite`, dan **temuan krusial filter leveraged token** dari `trade-alerts`: pencocokan substring `UP` secara naif akan membuang token spot sah seperti `JUP` dan `SUPER`.
- **Kelemahan:**
  - `binance-pump-alerts`: `requests.get()` tanpa timeout, retry rekursif (risiko `RecursionError` saat offline lama), bug rumus `price_delta / current_price` (seharusnya dibagi harga awal), seluruh state di RAM, tanpa filter likuiditas/spread/depth.
  - `Crypto-volume-spike-bot`: membuat instance ccxt dan memanggil `load_markets()` ulang di dalam loop per koin (boros rate-limit), memakai candle terakhir `ohlcv[-1]` yang belum close, `except Exception: return []` menyembunyikan error, SQLite tanpa WAL, dan bergantung CoinGecko Top-50 sehingga melewatkan top gainers mid/small-cap.
  - `trade-alerts`: masih tahap awal, khusus Binance, tanpa order-book depth dan tanpa backtest.
- **Risiko keamanan:** Status tanpa lisensi pada dua repo melarang penyalinan kode; silent failure dan request tanpa timeout berbahaya bagi bot persisten; sejumlah tracker publik meminta token/API key eksternal.

---

## 3. Penerapan Temuan ke Desain Tahap 1-4

1. **Tahap 1 (Fondasi):**
   - Gunakan satu instance sinkron `ccxt` (`enableRateLimit=True`) dengan cache `load_markets()`, capability check saat startup, timeout eksplisit, retry iteratif (bukan rekursif) dengan backoff eksponensial/kuadratik pada error 429/5xx/jaringan, circuit breaker, dan cek sinkronisasi waktu exchange (peringatan jika drift > 1 detik).
   - Simpan seluruh state (status bot, posisi, cooldown, watchlist, checkpoint) di SQLite mode WAL sejak awal.
2. **Tahap 2 (Data & Scanner):**
   - Susun pipeline filter berurutan (quote -> status aktif -> blacklist/stablecoin/leveraged -> gain 24h atau spike 1h -> likuiditas: vol 24h, spread `1 - bid / ask`, depth `+/-1%`, listing age) dengan isolasi error per pair.
   - Filter leveraged token memakai pencocokan sufiks/daftar eksplisit agar `JUP` dan `SUPER` tidak terbuang.
   - Deteksi spike hanya mengevaluasi candle yang sudah close dengan baseline `.shift(1)`, dan menyimpan `snapshots` tiap siklus untuk backtest Mode 2 (mengatasi limitasi `SupportsBacktesting.NO`).
3. **Tahap 3 (Strategi & Daftar Pemeriksaan Look-Ahead):**
   - Implementasikan `Strategy.on_candle(df, context)` murni dengan `startup_candle_count` eksplisit dan alignment timeframe 1h -> 15m yang menggeser timestamp 1h maju satu interval sebelum forward-fill.
   - **Checklist Anti-Lookahead & Anti-Recursive (wajib lolos `pytest`):**
     1. *Truncation invariance:* hasil indikator & sinyal pada bar `t` identik antara `df[:t+1]` dan `df` penuh.
     2. *Warmup convergence:* selisih nilai EMA21 setelah `startup_candle_count` bar < 1e-6 meski panjang histori ditambah.
     3. Larangan agregasi global (`.min()`, `.max()`, `.mean()`, `MinMaxScaler`, `.shift(-k)`, rolling centered).
     4. Evaluasi hanya pada candle **closed** (bar parsial dibuang/diabaikan).
     5. Baseline volume pompa memakai `.shift(1)` (strictly sebelum candle puncak P).
     6. Eksekusi entry pada `open` candle `t+1`, bukan `close` candle `t`.
4. **Tahap 4 & Persiapan Tahap 6/6B (Tracker, Laporan & Benchmark):**
   - Adopsi kelengkapan metrik laporan ala Freqtrade (return, CAGR, profit factor, expectancy R & %, Sharpe, Sortino, max drawdown, breakdown per koin/waktu, distribusi MFE/MAE, peringatan sampel < 50 / < 100), ditambah model **slippage** eksplisit dan urutan intrabar konservatif (SL didahulukan jika SL dan TP tersentuh di candle yang sama; first-touch diverifikasi dengan candle 1m/5m).
   - Asumsi zero-slippage dan limit terbaru di Freqtrade dicatat sebagai penyebab utama potensi selisih saat benchmark Tahap 6B.
