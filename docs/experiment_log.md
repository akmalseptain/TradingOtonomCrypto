# Log Eksperimen & Koreksi Multiple Testing (Anti-Overfitting)

Sesuai Master Prompt v3 Bagian 2, dokumen ini mencatat **seluruh varian strategi, parameter, dan skenario biaya/universe** yang pernah diuji selama fase riset (sebelum parameter dibekukan pada `2026-12-06T19:32:00Z`). Tidak ada varian gagal yang disembunyikan.

- **Total varian historis yang diuji (`N_variants`):** **43**
- **Status bukti saat ini:** Seluruh angka di bawah adalah data **riset/validasi historis** (bukan forward test). Keputusan promosi ke `paper` hanya boleh memakai sinyal **forward baru (`>= 100` sinyal per strategi)** setelah parameter dibekukan.
- **Peringatan Data Mining & Multiple Testing:**
  - Karena telah menguji `N = 43` konfigurasi pada data historis, ambang signifikansi p-value sederhana dengan koreksi **Bonferroni** untuk tingkat alpha `0.05` menyempit dari `0.05` menjadi `0.05 / 43 = 0.00116` (setara z-score `~3.25`).
  - Estimasi penalti ekspektasi Sharpe maksimum akibat seleksi dari `N = 43` uji coba independen (pendekatan *Deflated Sharpe Ratio*, Bailey & Lopez de Prado): untuk `T_years = 3`, nilai harapan Sharpe maksimum acak di bawah hipotesis nol adalah `E[max SR_0] ~= 2.22 / sqrt(3) ~= 1.28` (aproksimasi Euler-Mascheroni; batas atas kasar `sqrt(2 * ln(43)) / sqrt(3) ~= 1.58`), sehingga noise seleksi semata dapat melampaui Sharpe historis (`1.01`) meski edge sejati nol.
  - Oleh karena itu, performa historis **tidak cukup** menjadi bukti edge; hanya hasil **forward test** dengan parameter beku yang sah dievaluasi pada Bagian 1.

---

## Ringkasan Seluruh 43 Varian Historis (2026-12-06)

### Grup 1: Benchmark 60 Hari OKX (5 Pair: SOL, DOGE, SUI, PEPE, JUP; B&H `-41.85%`)
| # | Tanggal | Varian / Strategi | Parameter Utama | Biaya (Fee/Slip) | Trades | WR | Return | PF | Exp (R) | Max DD | Catatan |
| ---: | --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| 1 | 2026-12-06 | `ThreePhase` Baseline (60d) | 15m/1h, pump 4x, dry 3, sl_max 4%, tp1 4% | 0.1% / 0.3% | 25 | 12.0% | -6.14% | 0.37 | -0.708 | 6.99% | Sampel < 100, bear crash |
| 2 | 2026-12-06 | `ThreePhase` Zero-Slip (60d) | Sama #1 (paritas Freqtrade) | 0.1% / 0.0% | 26 | 19.2% | -2.12% | 0.68 | -0.150 | 3.61% | Paritas < 10% vs Freqtrade |
| 3 | 2026-12-06 | `ThreePhase` Costs +50% (60d) | Sama #1, biaya +50% | 0.15% / 0.45% | 25 | 12.0% | -8.75% | 0.27 | -0.952 | 9.18% | Negatif berat |
| 4 | 2026-12-06 | `ThreePhase` Sensitivitas (8 varian +/-20%) | `pump_vol_x`, `pullback`, `tp1`, `trailing` +/-20% | 0.1% / 0.3% | 16-31 | 10.7-16.1% | -4.19% s/d -7.12% | 0.30-0.54 | -0.83 s/d -0.37 | 4.19-7.23% | Semua negatif (dihitung 8 varian: #4-#11) |

### Grup 2: Riset 180 Hari OKX (11 Altcoin; B&H `-4.48%`)
| # | Tanggal | Varian / Strategi | Parameter Utama | Biaya | Trades | WR | Return | PF | Exp (R) | Max DD | OOS (30%) |
| ---: | --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 12 | 2026-12-06 | S0 `ThreePhase` Baseline 15m/1h | Default config | 0.1%/0.3% | 211 | 14.2% | -42.14% | 0.26 | -0.826 | 42.31% | -12.02% |
| 13 | 2026-12-06 | S0 `ThreePhase` Limit 15m/1h | Default config | 0.1%/0.1% | 212 | 18.9% | -26.33% | 0.44 | -0.499 | 26.59% | -7.29% |
| 14 | 2026-12-06 | S1 `ThreePhase V2` 15m/1h | ATR 1.5, sl_min 1.5%, HTF EMA50, BTC 4h | 0.1%/0.3% | 103 | 21.4% | -15.67% | 0.53 | -0.325 | 15.67% | -6.14% |
| 15 | 2026-12-06 | S1 `ThreePhase V2` 15m/1h (limit) | Sama #14 | 0.1%/0.1% | 102 | 29.4% | -6.07% | 0.79 | -0.123 | 8.73% | -5.18% |
| 16 | 2026-12-06 | S2 `ThreePhase V2` 1h/4h (BEKU A) | pump 3x, dry 2, ATR 1.8, sl_min 2%, BTC 4h | 0.1%/0.3% | 67 | 28.4% | -3.58% | 0.85 | -0.096 | 7.73% | +0.07% |
| 17 | 2026-12-06 | S2 `ThreePhase V2` 1h/4h (limit) | Sama #16 | 0.1%/0.1% | 68 | 30.9% | +0.36% | 1.01 | +0.025 | 6.54% | +0.16% |
| 18 | 2026-12-06 | S3 `TrendPullback` 1h/4h | EMA21 reclaim + BTC 4h | 0.1%/0.3% | 87 | 32.2% | -3.62% | 0.89 | -0.067 | 10.78% | +0.00% |
| 19 | 2026-12-06 | S4 `Donchian24` 1h/4h | Break 24h + vol 1.5x + BTC 4h | 0.1%/0.3% | 71 | 31.0% | -2.23% | 0.92 | -0.042 | 11.96% | +0.00% |
| 20 | 2026-12-06 | S4b `Donchian48` 1h/4h | Break 48h + vol 1.3x + BTC 4h | 0.1%/0.3% | 62 | 22.6% | -6.45% | 0.77 | -0.189 | 16.94% | +0.00% |

### Grup 3: Riset 365 Hari OKX (11 Altcoin; B&H `-39.63%`, BTC `-53.21%`)
| # | Tanggal | Varian / Strategi | Parameter Utama | Biaya | Trades | WR | Return | PF | Exp (R) | Max DD | OOS |
| ---: | --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 21 | 2026-12-06 | F1 `Donchian20` 4h + Chandelier 3ATR | BTC 4h > EMA50 | 0.1%/0.3% | 115 | 22.6% | -21.92% | 0.63 | -0.147 | 31.72% | +0.59% |
| 22 | 2026-12-06 | F2 `Turtle30` 4h + DonchianLow10 | BTC 4h EMA21>50, ATR 2.5 | 0.1%/0.3% | 75 | 21.3% | +4.46% | 1.10 | +0.143 | 16.46% | +8.09% |
| 23 | 2026-12-06 | F3a `MeanRev` 4h RSI<28+BB | Target SMA20 | 0.1%/0.3% | 92 | 40.2% | -9.75% | 0.81 | -0.105 | 17.34% | -6.91% |
| 24 | 2026-12-06 | F3b `MeanRev` 1h RSI<25+BB+Vol | Target SMA20 | 0.1%/0.3% | 131 | 32.1% | -34.82% | 0.45 | -0.378 | 38.19% | -11.09% |
| 25 | 2026-12-06 | F4 `RelStrength Top3` 4h + Chand | 7d ROC Top 3 vs BTC | 0.1%/0.3% | 99 | 25.2% | -16.37% | 0.71 | -0.164 | 27.82% | +0.01% |
| 26 | 2026-12-06 | F5 `ThreePhase V2` 1h/4h (365d) | ATR 2.0 + BTC 4h | 0.1%/0.3% | 127 | 26.8% | -25.32% | 0.65 | -0.231 | 35.54% | +2.25% |

### Grup 4: Riset & Validasi 3 Tahun OKX (12 Pair Inti; B&H `-18.13%`, BTC `-2.25%`)
| # | Tanggal | Varian / Strategi | Parameter Utama | Risiko | Trades | WR | Return | PF | Exp (R) | Max DD | OOS |
| ---: | --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 27 | 2026-12-06 | H1 `Turtle30` + BTC4h + DonLo10 | E30 X10 ATR2.5 | 1.0%/4p | 351 | 29.6% | +7.47% | 1.04 | +0.09 | 35.2% | -11.6% |
| 28 | 2026-12-06 | H2 `Turtle30` + BTC1d50 + DonLo10 | E30 X10 ATR2.5 | 1.0%/4p | 306 | 30.7% | +24.57% | 1.13 | +0.14 | 37.3% | +5.4% |
| 29 | 2026-12-06 | H2b `Turtle30` + BTC1d21>50 + DonLo10 | E30 X10 ATR2.5 | 1.0%/4p | 250 | 30.8% | +17.55% | 1.11 | +0.11 | 31.5% | -2.4% |
| 30 | 2026-12-06 | H2-20 `Turtle20` + BTC1d50 + DonLo10 | E20 X10 ATR2.5 | 1.0%/4p | 334 | 28.7% | +2.82% | 1.01 | +0.07 | 41.8% | -2.6% |
| 31 | 2026-12-06 | H2-15 `Turtle30` + BTC1d50 + DonLo15 | E30 X15 ATR2.5 | 1.0%/4p | 264 | 30.3% | +53.54% | 1.24 | +0.26 | 32.4% | -1.6% |
| 32 | 2026-12-06 | H2-40 `Turtle40` + BTC1d50 + DonLo15 | E40 X15 ATR2.5 | 1.0%/4p | 249 | 28.9% | +97.73% | 1.36 | +0.41 | 35.6% | -0.6% |
| 33 | 2026-12-06 | H4 `ThreePhase 4h` + BTC1d50 + DonLo10 | 4h/1d ATR 2.5 | 1.0%/4p | 193 | 32.1% | +2.01% | 1.02 | +0.07 | 26.4% | -1.3% |
| 34 | 2026-12-06 | V3 Base `E40 X15 ATR3.0` | BTC 1d > EMA50 | 1.0%/4p | 236 | 31.4% | +81.10% | 1.38 | +0.34 | 32.0% | +2.5% |
| 35 | 2026-12-06 | V3 + `coin1d50` | Tambah coin > EMA50 1d | 1.0%/4p | 230 | 30.9% | +74.92% | 1.36 | +0.32 | 32.9% | -2.0% |
| 36 | 2026-12-06 | V3 + `btcSlope(5)` | EMA50 BTC naik 5 bar | 1.0%/4p | 198 | 32.8% | +101.11% | 1.55 | +0.45 | 30.3% | +3.2% |
| 37 | 2026-12-06 | V3 + `RS>BTC(14d)` | Return 14d > BTC | 1.0%/4p | 200 | 31.0% | +86.06% | 1.47 | +0.40 | 31.5% | +3.4% |
| 38 | 2026-12-06 | V3 + `btcSlope(5) + RS>BTC(14d)` | 12 pair inti, risiko 1.0% | 1.0%/4p | 163 | 36.8% | +112.50% | 1.77 | +0.573 | 25.21% | +2.45% |
| 39 | 2026-12-06 | V3 Daily `1d Turtle20 X10 + RS` | Timeframe harian 1d | 1.5%/4p | 79 | 39.2% | +65.34% | 1.85 | +0.50 | 30.8% | +0.3% |
| 40 | 2026-12-06 | Blind Unseen 8 Pair Lama (V3 #38) | BNB/AAVE/UNI/LTC/BCH/TRX/DOT/ATOM | 1.0%/4p | 120 | 30.0% | -14.96% | 0.75 | -0.14 | 24.7% | -6.1% |
| 41 | 2026-12-06 | 20 Pair Gabungan (V3 #38) | 12 inti + 8 tambahan | 1.0%/4p | 194 | 35.0% | +87.59% | 1.51 | +0.405 | 23.49% | -7.41% |
| 42 | 2026-12-06 | V3 #38 + `RS>=+5%` + Top-6 | Filter RS lebih ketat (lebih buruk) | 1.0%/4p | 170 | 34.1% | +46.05% | 1.37 | +0.30 | 28.0% | -1.0% |
| 43 | 2026-12-06 | **BEKU B (`trend_breakout_v1`)** | **Sama #38 dengan risiko beku 0.35%, max 3 pos, max exp 20%** | **0.35%/3p** | **138** | **34.1%** | **+24.95%** | **1.83** | **+0.55** | **9.17%** | **-0.01%** |

---

## Catatan Penghentian Riset Historis (Freeze Gate)
Mulai `2026-12-06T19:32:00Z`, penyetelan parameter pada data historis dihentikan sepenuhnya. Kedua strategi (`three_phase_v2` dan `trend_breakout_v1`) dibekukan pada [docs/frozen_params.yaml](frozen_params.yaml) untuk memulai pengumpulan bukti **forward test** (`>= 100` sinyal per strategi).
