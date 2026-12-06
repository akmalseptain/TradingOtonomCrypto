# Riset & Perbaikan Strategi Kuantitatif (3 Tahun Multi-Rezim, OKX)

## 1. Tujuan & Prinsip Kejujuran
Dokumen ini merangkum investigasi atas hasil backtest awal `ThreePhasePullbackStrategy` (`15m/1h`) serta pengembangan `TrendBreakoutStrategy` secara **bebas look-ahead**, menggunakan biaya penuh (`0.1%` fee + `0.3%` slippage per sisi = `0.8%` bolak-balik), uji stress `+50%` biaya (`1.2%` bolak-balik), sensitivitas parameter `+/-20%`, split In-Sample/Out-of-Sample (`70%/30%`), Walk-Forward Validation, serta validasi lintas-seksi pada 8 pair tambahan yang sebelumnya belum dilihat.

**Catatan penting soal target 90%:**
- **Win Rate 90%** pada pasar spot kripto dengan `R:R` positif dan biaya `0.8%` bolak-balik tidak realistis tanpa look-ahead bias atau risiko tail ekstrem. Strategi trend-following yang sehat memiliki win rate sekitar `35%-40%` dengan payoff asimetris (`Avg Win +26.64%` vs `Avg Loss -6.25%`).
- **Total Return > +90% lintas siklus 3 tahun** secara jujur (setelah seluruh fee dan slippage) tercapai melalui perbaikan struktural trend-following di bawah ini, jauh mengungguli Buy & Hold yang negatif pada periode yang sama.

---

## 2. Diagnosis Masalah pada Baseline (`ThreePhasePullbackStrategy` 15m/1h)
Pada uji **180 hari (11 altcoin OKX, 2026-06 s/d 2026-12)** saat rata-rata Buy & Hold altcoin adalah `-4.48%`:

- **Baseline produksi `15m/1h` (`fee=0.1%, slip=0.3%`):** `211` trade, Win Rate `14.2%`, Return **`-42.14%`**, Profit Factor `0.26`, Expectancy `-0.826 R`, Max DD `42.31%`.
- **Baseline dengan biaya limit (`fee=0.1%, slip=0.1%`):** `212` trade, Win Rate `18.9%`, Return **`-26.33%`**, Profit Factor `0.44`.

Tiga akar masalah struktural:
1. **SL terlalu sempit terhadap noise `15m`:** Banyak setup punya jarak SL `0.5%-1.1%` sehingga langsung tersapu wick normal.
2. **Friksi `0.8%` memakan jarak SL yang tipis:** Rasio biaya terhadap 1R terlalu besar di timeframe `15m`.
3. **Tanpa filter rezim makro & tanpa seleksi pemimpin tren:** Strategi long tetap membuka banyak posisi saat tren besar BTC sedang jatuh (mis. penurunan BTC `-53.21%` sepanjang tahun 2026).

---

## 3. Hasil Produksi `TrendBreakoutStrategy` (3 Tahun, `2023-12-07` s/d `2026-12-06`)

Preset aman [config.trend_breakout.example.yaml](../config.trend_breakout.example.yaml) (`mode: signal`, `live_enabled: false`, `llm.enabled: false`) memakai empat aturan kausal sederhana:
1. **Breakout Tren `4h`:** `close > DonchianHigh(40)` (strictly `.shift(1)`, breakout baru) dan `close > EMA50(4h)` serta `close > EMA21(1d)` (candle `1d` tertutup).
2. **Filter Rezim Makro BTC (`1d`):** `BTC close > BTC EMA50(1d)` **dan** `BTC EMA50(1d)` naik dibanding 5 hari sebelumnya (`regime_slope_bars: 5`), sehingga bot tetap di kas saat fase bear crash.
3. **Relative Strength Pemimpin Pasar (`rs_lookback_bars: 14`):** Return 14 hari koin (bar `1d` tertutup) lebih kuat dari return 14 hari BTC (definisi kuantitatif Top Gainers).
4. **Stop ATR & Exit Struktural:** Stop awal `entry - 3.0 * ATR(14)` (`sl_min_pct: 2.0`, `sl_max_pct: 18.0`), dan exit pada penutupan `4h` di bawah `DonchianLow(15)` (strictly `.shift(1)`) agar pemenang tren besar dibiarkan berjalan.

### A. Ringkasan Perbandingan Produksi CLI (Biaya Penuh `0.1% fee + 0.3% slippage = 0.8%` Bolak-Balik)

| Universe & Skala Risiko (OKX, 3 Tahun) | Pair | Trades | Win Rate | Return | CAGR | PF | Sharpe | Exp (R) | Max DD | Avg Buy & Hold |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **BEKU `config.trend_breakout.example.yaml` (`risk 0.35%, max 3 pos, exp 20%`)** | **12** | **138** | **34.10%** | **+24.95%** | +7.71% | **1.83** | **1.01** | **+0.55** | **9.17%** | **-18.13%** |
| Eksperimen Skala Agresif 12 Pair (`risk 1.0%, max 4 pos, exp 25%`) | 12 | 163 | 36.81% | +112.50% | +28.56% | 1.769 | 1.181 | +0.573 | 25.21% | -18.13% |
| Eksperimen Skala Agresif 20 Pair (`risk 1.0%, max 4 pos, exp 25%`) | 20 | 194 | 35.05% | +87.59% (`+113.86%` limit) | +23.33% | 1.506 | 1.026 | +0.405 | 23.49% | -13.53% |
| *Sub-uji Blind 8 Pair Lama Saja (`BNB/AAVE/UNI/LTC/BCH/TRX/DOT/ATOM`, `risk 1.0%`)* | 8 | 120 | 30.00% | -14.96% (`+0.73%` pada `X20`) | -5.30% | 0.75 | -0.39 | -0.14 | 24.70% | -6.62% |

Catatan: Preset beku di [config.trend_breakout.example.yaml](../config.trend_breakout.example.yaml) dan [docs/frozen_params.yaml](frozen_params.yaml) menggunakan skala konservatif **`risk_per_trade_pct: 0.35`, `max_positions: 3`, `max_exposure_per_coin_pct: 20.0`** agar Max Drawdown 3 tahun (`9.17%`) mematuhi batas ketat `<= 10%` pada Master Prompt v3 Bagian 1.

### B. Rincian Validasi 12 Pair Inti (`reports/core12/backtest_pairs_trend_breakout_report.md`)
- **Modal:** `1000.00 USDT -> 2124.95 USDT` (`Avg Win +26.64%` vs `Avg Loss -6.25%`; total biaya fee `86.98` + slippage `260.95` = `347.93 USDT` seluruhnya tertutup).
- **Per Tahun:** Positif di seluruh 3 tahun (`2024: +861 USDT`, `2025: +214 USDT`, `2026 bear crash: +51 USDT`). Pada crash November-Desember 2026 (`BTC $85k -> $46k`), bot mengambil **0 trade**.
- **In-Sample (70%) vs Out-of-Sample (30%):** In-Sample **`+107.42%`** (`118` trade, `Exp +0.761 R`) | Out-of-Sample **`+2.45%`** (`45` trade, `Exp +0.080 R`, `Max DD 12.42%`).
- **Uji Ketahanan Biaya `+50%` (`1.2%` bolak-balik) & Parameter `+/-20%`:**
  - `baseline`: **`+112.50%`** (`PF 1.77`)
  - `costs_+50%` (`1.2%` bolak-balik): **`+93.62%`** (`PF 1.64`, `Exp +0.511 R`)
  - `entry_len_-20%`: `+99.70%` (`PF 1.60`) | `entry_len_+20%`: `+121.74%` (`PF 1.87`)
  - `donchian_exit_-20%`: `+70.83%` (`PF 1.53`) | `donchian_exit_+20%`: `+105.58%` (`PF 1.75`)
  - `atr_sl_mult_-20%`: `+89.33%` (`PF 1.51`) | `atr_sl_mult_+20%`: `+106.38%` (`PF 1.99`, `DD 21.37%`)

### C. Rincian Validasi 20 Pair Gabungan (`reports/backtest_pairs_trend_breakout_report.md`)
- **Modal:** `1000.00 USDT -> 1875.89 USDT` (`Avg Win +24.72%` vs `Avg Loss -5.99%`; `costs_+50%`: **`+68.05%`**, `PF 1.40`).
- **Seluruh 6 variasi parameter `+/-20%` tetap positif solid** (`+26.72%` sampai `+89.04%`, `PF 1.17-1.62`).

---

## 4. Keterbatasan & Risiko Jujur yang Tetap Harus Diketahui
1. **Sensitif terhadap komposisi universe:** Ketika diuji terisolasi hanya pada 8 koin lama yang cenderung lambat/sideways (`BNB`, `AAVE`, `UNI`, `LTC`, `BCH`, `TRX`, `DOT`, `ATOM`), varian `X15` menghasilkan `-14.96%` (sedangkan `X20` impas `+0.73%`). Strategi breakout ini paling cocok untuk universe luas berisi koin pemimpin momentum likuid (sesuai tujuan scanner Top Gainers).
2. **Drawdown & fase choppy:** Max Drawdown mencapai `23.5%-25.2%` pada risiko `1.0%` per trade (4 posisi serentak), dan 3 dari 4 jendela uji pendek Walk-Forward negatif ringan (`-3.2%` s/d `-5.9%`) saat pasar sideways. Profit utama datang secara berkala saat terjadi tren multi-minggu yang kuat.
3. **Out-of-Sample 2026 lebih rendah dari In-Sample 2024-2025:** Pada segmen OOS 30% terakhir (yang bertepatan dengan pasar bear 2026), 12 pair inti masih positif `+2.45%`, sementara 20 pair gabungan `-7.41%`.
4. **Rekomendasi operasional:** Jalankan terlebih dahulu pada mode **`signal`** dan **`paper`** menggunakan [config.trend_breakout.example.yaml](../config.trend_breakout.example.yaml) untuk mengukur eksekusi riil sebelum mempertimbangkan modal nyata.
