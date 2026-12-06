# Catatan Perubahan Engine Backtest & Eksekusi (`docs/engine_changes.md`)

Sesuai Master Prompt v3 Bagian 2, setiap perubahan pada engine backtest, modul risiko, atau manajer posisi wajib dicatat alasan teknisnya, diuji dengan test baru, serta diaudit oleh **Reviewer independen** sebelum merge ke `main`.

**Jaminan Integritas:** Tidak ada perubahan pada definisi biaya transaksi (`fee_pct`, `slippage_pct`), urutan prioritas SL konservatif (`low <= stop` selalu dievaluasi lebih dulu dari TP/exit pada candle yang sama), penundaan fill ke `open` candle `t+1`, maupun formula metrik performa.

---

## Perubahan 1: Dukungan Multi-Strategi, Filter Rezim Kausal, & Perbaikan Timestamp Equity Curve
- **Branch:** `feature/trend-breakout-v3`
- **Tanggal:** 2026-12-06
- **File Terdampak:**
  1. `src/backtest/engine.py`:
     - Menambahkan dispatch strategi berdasarkan `config.strategy.name` (`three_phase` vs `trend_breakout`) serta meneruskan `regime_df` kausal ke fungsi prekomputasi.
     - Menambahkan validasi opsional `strategy.sl_min_pct` saat evaluasi entry next-bar (default `0.0`, sehingga perilaku default identik 100%).
     - Menambahkan cabang exit struktural opsional `exit.donchian_exit_len >= 2` (default `0` nonaktif): dievaluasi **setelah** Priority 1 SL konservatif pada candle yang sama, menggunakan `donchian_low_prior` (`.shift(1)`, strictly causal) dengan harga exit `close * (1 - slip_rate)` + `fee_rate`.
     - **Perbaikan bug nyata (line 465):** Sebelumnya timestamp kurva ekuitas menggunakan konstanta hardcode `900_000` ms (`15m`). Diperbaiki menjadi `first_tf_ms` (`tf_signal_ms` aktual) agar kurva ekuitas dan CAGR akurat pada timeframe `1h` dan `4h`.
  2. `src/backtest/validation.py`:
     - Meneruskan parameter `regime_df` ke `run_is_oos_split`, `run_walk_forward`, dan `run_sensitivity_analysis`.
     - Menambahkan skenario sensitivitas khusus `trend_breakout` (`costs_+50%`, `entry_len +/-20%`, `donchian_exit +/-20%`, `atr_sl_mult +/-20%`). Skenario `three_phase` tidak berubah.
  3. `src/execution/position_manager.py`:
     - Menambahkan paritas exit `donchian_exit` saat `exit.donchian_exit_len >= 2` (setelah prioritas SL konservatif) agar simulasi paper/live identik dengan `BacktestEngine`.
- **Test Baru:** `tests/test_trend_breakout.py` (3 suite mencakup validasi indikator kausal, truncation invariance anti-lookahead, blokir rezim/RS, `BacktestEngine`, `validation.py`, dan CLI end-to-end).
- **Status Review Independen:** Menunggu audit Reviewer sebelum merge ke `main` (diperbarui setelah verdict Reviewer diterima).
