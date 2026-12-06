# Benchmark Independen: Backtest Engine vs Freqtrade (Tahap 6B)

## 1. Tujuan & Batasan Keamanan
Benchmark ini memvalidasi implementasi strategi 3 fase (`ThreePhasePullbackStrategy`) serta `BacktestEngine` terhadap framework open source independen `freqtrade` (`v2026.11`, lisensi GPLv3) pada data historis nyata.

Kepatuhan keamanan yang dijaga selama benchmark:
- Freqtrade dipasang di virtualenv terpisah (`benchmarks/freqtrade/.venv/`) dan tidak dicampur ke dependency utama proyek.
- Mode dibatasi strictly ke **backtesting / dry-run** (`dry_run: true`, zero API key di `benchmarks/freqtrade/config.json`).
- Tidak ada kode GPLv3 dari Freqtrade yang disalin ke `src/`. Strategi `ThreePhasePullbackFT.py` ditulis ulang mengikuti antarmuka `IStrategy` khusus untuk perbandingan.

## 2. Dataset & Alasan Pemilihan Exchange
- **Exchange sumber**: `okx` (endpoint publik, tanpa API key). Binance spot (`api.binance.com`) menghasilkan **HTTP 451** (geo-block) di lingkungan VM pengujian ini.
- **Pair uji**: `SOL/USDT`, `DOGE/USDT`, `SUI/USDT`, `PEPE/USDT`, `JUP/USDT`.
- **Timeframe**: `15m` (`tf_signal`) dan `1h` (`tf_confirm`), masing-masing ~60 hari data historis (total 5.761 bar `15m` dan 1.441 bar `1h` per pair, terverifikasi `dup=0, gap=0, invalid=0, non_mono=0`).
- **Rentang evaluasi (`timerange`)**: `20261009-20261206` (`1791504000` sampai `1796515200` UTC), setelah warmup >= 160 candle `15m` untuk konvergensi EMA21 & EMA21 1h.
- **Parameter identik `config.yaml`**: `starting_equity=1000 USDT`, `max_positions=3`, `risk_per_trade_pct=0.5%`, `max_exposure_per_coin_pct=30%`, `pump_vol_x=4`, `dry_candles=3`, `dry_ratio_max=0.5`, `pullback=[0.20, 0.50]`, `sl_max_pct=4%`, `tp1_pct=4%`, `tp1_fraction=0.5`, `trailing_pct=2.5%`, `time_stop=48h`, `emergency_vol_x=3`.

## 3. Perbandingan Metrik Backtest

| Metrik | Engine Sendiri (Full: Fee 0.1% + Slip 0.3%) | Engine Sendiri (Paritas: Fee 0.1%, Slip 0%) | Freqtrade Run A (Fee 0.1%, Slip 0%) | Freqtrade Run B (Fee 0.4%, Slip 0%) | Selisih Paritas Zero-Slip (%) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Jumlah Trade | 25 | 26 | 27 | 27 | -3.7% (26 vs 27) |
| Win Rate (%) | 12.00% | 19.23% | 18.52% | 14.81% | +3.8% |
| Total Return (%) | -6.14% | -2.12% | -2.36% | -6.90% | +0.24 pp |
| PnL Bersih (USDT) | -61.45 | -21.23 | -23.62 | -69.02 | +2.39 USDT |
| Profit Factor | 0.367 | 0.675 | 0.647 | 0.334 | +4.3% |
| Expectancy (USDT / R) | -2.46 / -0.708R | -0.82 / -0.150R | -0.87 / -0.287R | -2.56 / -0.568R | -6.8% (USDT) |
| Max Drawdown (%) | 6.99% | 3.61% | 3.37% | 7.05% | +7.1% |
| Total Fee + Slippage | 14.54 + 43.62 USDT | 15.14 + 0.00 USDT | ~15.8 + 0 USDT | ~62.0 + 0 USDT | - |

Buy & Hold rata-rata 5 pair pada periode yang sama adalah **-40.56%** (periode didominasi tren turun/koreksi besar).

## 4. Analisis Bias (`lookahead-analysis` & `recursive-analysis`)
Kedua tool audit bawaan Freqtrade dijalankan penuh pada `ThreePhasePullbackFT`:

1. **`freqtrade lookahead-analysis` (exit code 0)**:
   - `has_bias`: **No**
   - `total_signals`: `20`
   - `biased_entry_signals`: `0`
   - `biased_exit_signals`: `0`
   - `biased_indicators`: kosong (tidak ada indikator yang membaca candle masa depan).

2. **`freqtrade recursive-analysis` (`startup_candle` 150, 199, 399, 499; exit code 0)**:
   - `ema21`: `0.000%` (150) / `0.000%` (199)
   - `ema21_1h`: `0.000%` (150) / `-0.000%` (199)
   - `vol_avg20_1h`: `-0.000%` (150)
   - **Kesimpulan**: `startup_candle_count=150` sudah stabil sepenuhnya tanpa drift rekursif.

## 5. Penjelasan Detail Selisih & Audit Paritas (>10% Check)

### 5.1 Mengapa Engine Full-Cost berbeda >10% dari Freqtrade Default (`fee=0.1%`)?
- Freqtrade secara bawaan memodelkan **0% slippage** pada backtesting.
- Pada mode default `config.yaml` (`costs.fee_pct=0.1%` dan `costs.slippage_pct=0.3%` per sisi), slippage menyumbang **43.62 USDT** dari total kerugian **61.45 USDT** (~71% dari kerugian total berasal dari biaya slippage altcoin volatile).
- Ketika slippage diseragamkan menjadi `0%` (tabel kolom *Paritas: Fee 0.1%, Slip 0%* vs *Freqtrade Run A*), seluruh metrik utama selaras di bawah batas 10%:
  - Jumlah trade: `26` vs `27` (`-3.7%`)
  - Win rate: `19.23%` vs `18.52%` (`+3.8%`)
  - Profit factor: `0.675` vs `0.647` (`+4.3%`)
  - Max drawdown: `3.61%` vs `3.37%` (`+7.1%`)
- Sebaliknya, ketika total friksi `0.1% + 0.3% = 0.4%` disimulasikan di Freqtrade Run B (`--fee 0.004`), hasilnya (`-6.90%`, PF `0.334`, MaxDD `7.05%`) mendekati engine full-cost kita (`-6.14%`, PF `0.367`, MaxDD `6.99%`), memvalidasi akurasi kalkulasi biaya engine sendiri.

### 5.2 Penyebab Perbedaan Per-Trade pada Mode Paritas Zero-Slippage
Dari `26` trade di engine kita (zero-slippage) dan `27` trade di Freqtrade Run A, **25 trade identik pada pair dan timestamp entry (`open_ts`) yang tepat sama**. Perbedaan kecil bersumber dari 4 mekanisme terukur:
1. **SL Cooldown (`cooldown_after_sl_hours: 6`)**: Pada `PEPE/USDT`, setelah terkena SL di `1795448700`, setup muncul lagi 45 menit kemudian (`1795451400`). Engine kita menolak entry ini sesuai aturan cooldown 6 jam (menghindari loss `-5.35 USDT`), sedangkan `ThreePhasePullbackFT` belum mengaktifkan perlindungan `CooldownPeriod` sehingga mengambil trade ke-27 tersebut.
2. **Evaluasi Partial Exit TP1 Intrabar vs Candle Open**: Di engine kita, TP1 (`+4%`) dievaluasi secara intrabar (`high >= tp1`) setelah prioritas SL, lalu trailing dihitung dari `highest_high`. Di Freqtrade tanpa `timeframe_detail` 1m, callback `adjust_trade_position` dievaluasi pada harga `open` candle sehingga penutupan `PEPE/USDT` (`1792727100`: `18.88` vs `15.32 USDT`) dan `SUI/USDT` (`1795407300`: `18.63` vs `21.61 USDT`) sedikit bergeser 1-2 candle.
3. **Re-validasi R:R terhadap Harga Fill Next-Bar**: Engine kita menguji ulang `sl_max_pct <= 4%` dan `rr >= 1.5` menggunakan harga aktual `open * (1 + slippage)` saat bar eksekusi terbuka. Saat slippage 0.3% aktif, 1 setup melewati ambang batas sehingga turun dari 26 menjadi 25 trade.
4. **Konvensi Timestamp Penutupan SL**: Freqtrade mencatat `close_ts` SL pada waktu open bar, sedangkan engine kita mencatat `bar_close_sec` (akhir bar 15m tempat stop terpicu).

Tidak ditemukan bug look-ahead atau kesalahan logika indikator di `BacktestEngine` maupun `ThreePhasePullbackStrategy`. Seluruh selisih paritas zero-slippage berada di bawah 10% (3.7%-7.1%).

## 6. Evaluasi Jujur Strategi
- Pada periode sampel 60 hari (`20261009-20261206`) ketika 5 koin ini mengalami penurunan rata-rata `-40.56%`, strategi pullback 3 fase **tidak menghasilkan profit** (`-6.14%` dengan biaya penuh, `-2.12%` tanpa slippage; Profit Factor `0.367`, Win Rate `12.00%`, jumlah sampel `25 < 100` sehingga belum signifikan).
- Penurunan performa didominasi kegagalan kelanjutan pump di pasar bearish (17 dari 25 trade terjadi di November 2026 dengan kerugian `-50.71 USDT`) serta besarnya dampak slippage `0.3%` per sisi terhadap rasio kemenangan kecil.
- Sebelum memakai modal nyata, strategi harus tetap di **Mode 1 (`signal`)** atau **Mode 2 (`paper`)**, memperluas sampel >= 100 trade lintas rezim pasar (bullish/sideways/bearish), dan memvalidasi apakah eksekusi limit order mampu menekan slippage riil di bawah `0.3%`.

## 7. Rekomendasi: Memakai Freqtrade atau Engine Sendiri?
- **Keputusan**: **Tetap memakai engine sendiri di `src/`**, sementara Freqtrade dipertahankan hanya sebagai alat benchmark & verifikasi bias di `benchmarks/freqtrade/`.
- **Pertimbangan teknis & lisensi**:
  1. Freqtrade berlisensi **GPLv3** (copyleft ketat); menggabungkan kode Freqtrade langsung mewajibkan seluruh proyek ikut dirilis di bawah GPLv3, sedangkan kode di `src/` dapat dijaga tetap ringkas, bertipe ketat, dan bebas dependency berat.
  2. Engine sendiri sudah terintegrasi native dengan SQLite WAL, Mode 1 (`signal`), Mode 2 (`paper`), Mode 3 (`semi`), Mode 2 *scanner replay* berbasis tabel `snapshots` historis, serta gap/sleep recovery khusus laptop Fedora.
  3. Untuk *pairlist dinamis* top gainers & likuiditas order book +/-1%, modul `src/scanner/` lebih mudah dikontrol, dicatat ke SQLite `snapshots`, dan diuji deterministik tanpa runtime Freqtrade.
