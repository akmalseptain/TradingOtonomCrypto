# Catatan Perubahan Engine Backtest & Eksekusi (`docs/engine_changes.md`)

Sesuai Master Prompt v3 Bagian 2, setiap perubahan pada engine backtest, modul risiko, atau manajer posisi wajib dicatat alasan teknisnya, diuji dengan test baru, serta diaudit oleh **Reviewer independen** sebelum merge ke `main`.

**Jaminan Integritas:** Tidak ada perubahan pada definisi biaya transaksi (`fee_pct`, `slippage_pct`), urutan prioritas SL konservatif (`low <= stop` selalu dievaluasi lebih dulu dari TP/exit pada candle yang sama), penundaan fill ke `open` candle `t+1`, maupun formula metrik performa.

---

## Perubahan 1: Dukungan Multi-Strategi, Filter Rezim Kausal, Exit Donchian, & Perbaikan Timestamp
- **Branch:** `feature/trend-breakout-v3`
- **Tanggal:** 2026-12-06
- **File Terdampak:**
  1. `src/backtest/engine.py`:
     - Menambahkan dispatch strategi berdasarkan `config.strategy.name` (`three_phase` vs `trend_breakout`) serta meneruskan `regime_df` kausal ke fungsi prekomputasi.
     - Menambahkan validasi opsional `strategy.sl_min_pct` dengan toleransi epsilon IEEE-754 `1e-9` agar pembulatan float64 tidak menolak stop yang tepat di batas `sl_min_pct` (default `0.0`, sehingga perilaku lama identik 100%).
     - Menambahkan cabang exit struktural opsional `exit.donchian_exit_len >= 2` (default `0` nonaktif):
       - **Prioritas tetap konservatif:** Priority 1 (`low <= stop`) tetap dievaluasi lebih dulu pada candle yang sama.
       - **Pengungkapan eksplisit perilaku bypass saat `donchian_exit_len >= 2`:** Setelah Priority 1 SL, engine mengevaluasi exit penutupan bar (`close < donchian_low_prior`) lalu `continue`, sehingga Priority 2 (TP1/BE), Priority 3 (trailing stop persentase), Priority 4 (`time_stop`), dan Priority 5 (`emergency_volume`) **dinonaktifkan secara sengaja** agar tren besar dibiarkan berjalan tanpa target tetap. Filter `rr < 1.5` terhadap `tp1_pct` juga dilewati saat `donchian_exit_len >= 2` karena upside tidak dibatasi `tp1_pct`.
       - **Perilaku cooldown/streak pada `donchian_exit`:** Exit via `donchian_exit` (termasuk yang rugi) dicatat dengan `exit_reason = "donchian_exit"` dan **tidak** memicu `cooldown_after_sl_hours` atau `consecutive_sl_count` (hanya `stop_loss` keras `3.0 * ATR` yang memicu cooldown/streak, disengaja karena pembalikan kanal Donchian adalah rotasi tren normal).
     - **Perbaikan bug timestamp:** Timestamp kurva ekuitas diperbaiki dari konstanta hardcode `900_000` ms menjadi `first_tf_ms` (`tf_signal_ms` aktual) agar kurva ekuitas dan CAGR akurat untuk `1h` dan `4h`.
  2. `src/backtest/validation.py`:
     - Meneruskan parameter `regime_df` ke `run_is_oos_split`, `run_walk_forward`, dan `run_sensitivity_analysis`.
     - Menambahkan skenario sensitivitas khusus `trend_breakout` (`costs_+50%`, `entry_len +/-20%`, `atr_sl_mult +/-20%`, serta `donchian_exit +/-20%` **hanya jika** `config.exit.donchian_exit_len >= 2`; bila `0`, menguji `tp1 +/-20%` agar tidak mengaktifkan Donchian exit secara diam-diam).
  3. `src/execution/position_manager.py`:
     - Menambahkan paritas exit `donchian_exit` saat `exit.donchian_exit_len >= 2` (setelah Priority 1 SL konservatif, menonaktifkan Priority 2-5 secara eksplisit persis seperti `BacktestEngine`).
     - Memperbesar lookback backfill `recover_from_downtime()` menjadi `max(25, donchian_exit_len + 5)` bar agar `donchian_low_prior` selalu terisi saat pemulihan gap/sleep.
- **Test Baru:** `tests/test_trend_breakout.py` (anti-lookahead penuh tanpa pre-slicing, batas candle 4h/1d, SL-mengalahkan-Donchian pada candle sama di `BacktestEngine` dan `PositionManager`, regresi IEEE-754 `sl_min_pct=2.0`, `regime_slope_bearish`, `regime_df=None`, self-exemption BTC, serta validasi ketat config & `validation.py`).
- **Status Review Independen:** Putaran 1 (`49487e1`) REJECT (B1-B4 ditemukan); Putaran 2 (`460b438`) **VERDICT: APPROVE** oleh Reviewer independen (92 test lulus, ruff bersih, nol look-ahead/kebocoran data).
