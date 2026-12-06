# Progres Master Prompt v3 (Evidence-First)

## Langkah 1: Rapikan Branch, Freeze Parameter, Log Eksperimen, & Review Independen
- **Branch:** `feature/trend-breakout-v3` -> **MERGED ke `main`**
- **Status:** SELESAI (Review Independen Putaran 2: `VERDICT: APPROVE`, `ruff` bersih, `pytest`: 92 lulus)
- **Artefak:**
  - `src/strategy/trend_breakout.py` + pembaruan indikator kausal (`atr`, `donchian_*_prior`, `align_regime_timeframe`)
  - `config.trend_breakout.example.yaml` (sizing beku `risk_per_trade_pct: 0.35`, `max_positions: 3`, `max_exposure_per_coin_pct: 20.0`, `max_drawdown_pct: 10.0`; historis 3y: `PF 1.83`, `MaxDD 9.17%`, `Return +24.95%` vs B&H `-18.13%`)
  - `docs/frozen_params.yaml`, `docs/experiment_log.md` (43 varian), `docs/engine_changes.md`, `docs/data_manifest.md` (64 file OKX)
  - `tests/test_trend_breakout.py` (9 test komprehensif: non-vacuous anti-lookahead, batas 4h/1d, SL vs Donchian, B1-B4)
