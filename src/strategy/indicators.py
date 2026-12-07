"""Causal technical indicators and anti-lookahead multi-timeframe alignment."""

from __future__ import annotations

import pandas as pd

from src.core.clock import parse_timeframe_seconds


def ema(series: pd.Series, period: int) -> pd.Series:
    """Compute causal Exponential Moving Average without future-data leakage."""
    if period < 1:
        raise ValueError(f"EMA period harus >= 1, dapat {period}")
    return series.astype("float64").ewm(span=period, adjust=False, min_periods=period).mean()


def rsi(series: pd.Series, period: int = 14) -> pd.Series:
    """Compute strictly causal Wilder-smoothed Relative Strength Index without zero-div warnings."""
    if period < 1:
        raise ValueError(f"RSI period harus >= 1, dapat {period}")
    if series is None or len(series) == 0:
        return pd.Series(dtype="float64")

    delta = series.astype("float64").diff()
    gain = delta.clip(lower=0.0)
    loss = (-delta).clip(lower=0.0)

    avg_gain = gain.ewm(alpha=1.0 / period, adjust=False, min_periods=period).mean()
    avg_loss = loss.ewm(alpha=1.0 / period, adjust=False, min_periods=period).mean()

    valid = avg_gain.notna() & avg_loss.notna()
    positive_loss = avg_loss > 0.0
    rs = avg_gain / avg_loss.where(positive_loss)
    out = 100.0 - (100.0 / (1.0 + rs))
    both_zero = valid & (avg_loss == 0.0) & (avg_gain == 0.0)
    gain_only = valid & (avg_loss == 0.0) & (avg_gain > 0.0)
    out = out.where(~gain_only, 100.0)
    out = out.where(~both_zero, 50.0)
    return out.where(valid).astype("float64")


def vwap_intraday(df: pd.DataFrame) -> pd.Series:
    """Compute causal UTC daily-resetting Volume Weighted Average Price."""
    if df is None or len(df) == 0:
        return pd.Series(dtype="float64")

    tp = (
        df["high"].astype("float64") + df["low"].astype("float64") + df["close"].astype("float64")
    ) / 3.0
    vol = df["volume"].astype("float64")
    tpv = tp * vol

    utc_days = pd.to_datetime(df["timestamp"], unit="ms", utc=True).dt.floor("D")
    cum_tpv = tpv.groupby(utc_days, sort=False).cumsum()
    cum_vol = vol.groupby(utc_days, sort=False).cumsum()

    vwap = cum_tpv / cum_vol.where(cum_vol > 0)
    return vwap.astype("float64")


def rolling_volume_mean_prior(volume: pd.Series, window: int = 20) -> pd.Series:
    """Compute rolling volume mean over strictly prior bars (.shift(1))."""
    if window < 1:
        raise ValueError(f"Rolling window harus >= 1, dapat {window}")
    return volume.astype("float64").rolling(window=window, min_periods=window).mean().shift(1)


def atr(df: pd.DataFrame, period: int = 14) -> pd.Series:
    """Compute strictly causal Wilder-style Average True Range."""
    if period < 1:
        raise ValueError(f"ATR period harus >= 1, dapat {period}")
    if df is None or len(df) == 0:
        return pd.Series(dtype="float64")
    high = df["high"].astype("float64")
    low = df["low"].astype("float64")
    prev_close = df["close"].astype("float64").shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    return tr.ewm(alpha=1.0 / period, adjust=False, min_periods=period).mean()


def donchian_high_prior(high: pd.Series, window: int) -> pd.Series:
    """Compute rolling highest high over strictly prior bars (.shift(1))."""
    if window < 1:
        raise ValueError(f"Donchian window harus >= 1, dapat {window}")
    return high.astype("float64").rolling(window=window, min_periods=window).max().shift(1)


def donchian_low_prior(low: pd.Series, window: int) -> pd.Series:
    """Compute rolling lowest low over strictly prior bars (.shift(1))."""
    if window < 1:
        raise ValueError(f"Donchian window harus >= 1, dapat {window}")
    return low.astype("float64").rolling(window=window, min_periods=window).min().shift(1)


def align_confirm_timeframe(
    signal_df: pd.DataFrame,
    confirm_df: pd.DataFrame,
    tf_signal: str,
    tf_confirm: str,
    *,
    rs_bars: int = 14,
) -> pd.DataFrame:
    """Align higher-timeframe closed candles onto signal_df without lookahead bias.

    Matches each signal candle by its close timestamp (sig_open + tf_signal_ms) against the
    latest higher-timeframe candle whose close timestamp (conf_open + tf_confirm_ms) <= sig_close.
    """
    if signal_df is None or len(signal_df) == 0:
        return pd.DataFrame(
            columns=[
                "timestamp",
                "confirm_close",
                "confirm_ema21",
                "confirm_ema50",
                "confirm_ret",
                "confirm_volume",
                "confirm_vol_avg20",
                "confirm_is_red",
            ]
        )

    tf_sig_ms = parse_timeframe_seconds(tf_signal) * 1000
    tf_conf_ms = parse_timeframe_seconds(tf_confirm) * 1000

    sig_work = pd.DataFrame(
        {
            "_orig_pos": range(len(signal_df)),
            "timestamp": signal_df["timestamp"].astype("int64").to_numpy(),
            "sig_close_ts": signal_df["timestamp"].astype("int64").to_numpy() + tf_sig_ms,
        }
    ).sort_values("sig_close_ts", kind="mergesort")

    if confirm_df is None or len(confirm_df) == 0:
        out = sig_work.sort_values("_orig_pos").reset_index(drop=True)
        out["confirm_close"] = float("nan")
        out["confirm_ema21"] = float("nan")
        out["confirm_ema50"] = float("nan")
        out["confirm_ret"] = float("nan")
        out["confirm_volume"] = float("nan")
        out["confirm_vol_avg20"] = float("nan")
        out["confirm_is_red"] = False
        return out.drop(columns=["_orig_pos", "sig_close_ts"])

    conf_valid = confirm_df.dropna(subset=["timestamp"]).copy()
    if len(conf_valid) == 0:
        out = sig_work.sort_values("_orig_pos").reset_index(drop=True)
        out["confirm_close"] = float("nan")
        out["confirm_ema21"] = float("nan")
        out["confirm_ema50"] = float("nan")
        out["confirm_ret"] = float("nan")
        out["confirm_volume"] = float("nan")
        out["confirm_vol_avg20"] = float("nan")
        out["confirm_is_red"] = False
        return out.drop(columns=["_orig_pos", "sig_close_ts"])

    conf_sorted = conf_valid.sort_values("timestamp", kind="mergesort").reset_index(drop=True)
    conf_close = conf_sorted["close"].astype("float64")
    ret_period = max(1, int(rs_bars))
    conf_features = pd.DataFrame(
        {
            "conf_close_ts": conf_sorted["timestamp"].astype("int64") + tf_conf_ms,
            "confirm_close": conf_close,
            "confirm_ema21": ema(conf_close, 21),
            "confirm_ema50": ema(conf_close, 50),
            "confirm_ret": conf_close.pct_change(ret_period),
            "confirm_volume": conf_sorted["volume"].astype("float64"),
            "confirm_vol_avg20": rolling_volume_mean_prior(conf_sorted["volume"], 20),
            "confirm_is_red": (conf_close < conf_sorted["open"].astype("float64")),
        }
    ).sort_values("conf_close_ts", kind="mergesort")

    merged = pd.merge_asof(
        sig_work,
        conf_features,
        left_on="sig_close_ts",
        right_on="conf_close_ts",
        direction="backward",
    )
    merged = merged.sort_values("_orig_pos").reset_index(drop=True)
    return merged.drop(columns=["_orig_pos", "sig_close_ts", "conf_close_ts"])


def align_regime_timeframe(
    signal_df: pd.DataFrame,
    regime_df: pd.DataFrame | None,
    tf_signal: str,
    tf_regime: str,
    *,
    slope_bars: int = 5,
    rs_bars: int = 14,
) -> pd.DataFrame:
    """Align closed market-regime benchmark candles (e.g. BTC 1d) onto signal_df causally."""
    if signal_df is None or len(signal_df) == 0:
        return pd.DataFrame(
            columns=[
                "timestamp",
                "regime_close",
                "regime_ema21",
                "regime_ema50",
                "regime_ema50_prev",
                "regime_ret",
            ]
        )

    tf_sig_ms = parse_timeframe_seconds(tf_signal) * 1000
    tf_reg_ms = parse_timeframe_seconds(tf_regime) * 1000

    sig_work = pd.DataFrame(
        {
            "_orig_pos": range(len(signal_df)),
            "timestamp": signal_df["timestamp"].astype("int64").to_numpy(),
            "sig_close_ts": signal_df["timestamp"].astype("int64").to_numpy() + tf_sig_ms,
        }
    ).sort_values("sig_close_ts", kind="mergesort")

    reg_valid = regime_df.dropna(subset=["timestamp"]).copy() if regime_df is not None else None
    if reg_valid is None or len(reg_valid) == 0:
        out = sig_work.sort_values("_orig_pos").reset_index(drop=True)
        out["regime_close"] = float("nan")
        out["regime_ema21"] = float("nan")
        out["regime_ema50"] = float("nan")
        out["regime_ema50_prev"] = float("nan")
        out["regime_ret"] = float("nan")
        return out.drop(columns=["_orig_pos", "sig_close_ts"])

    reg_sorted = reg_valid.sort_values("timestamp", kind="mergesort").reset_index(drop=True)
    reg_close = reg_sorted["close"].astype("float64")
    reg_e50 = ema(reg_close, 50)
    shift_n = max(1, int(slope_bars))
    ret_n = max(1, int(rs_bars))
    reg_features = pd.DataFrame(
        {
            "reg_close_ts": reg_sorted["timestamp"].astype("int64") + tf_reg_ms,
            "regime_close": reg_close,
            "regime_ema21": ema(reg_close, 21),
            "regime_ema50": reg_e50,
            "regime_ema50_prev": reg_e50.shift(shift_n),
            "regime_ret": reg_close.pct_change(ret_n),
        }
    ).sort_values("reg_close_ts", kind="mergesort")

    merged = pd.merge_asof(
        sig_work,
        reg_features,
        left_on="sig_close_ts",
        right_on="reg_close_ts",
        direction="backward",
    )
    merged = merged.sort_values("_orig_pos").reset_index(drop=True)
    return merged.drop(columns=["_orig_pos", "sig_close_ts", "reg_close_ts"])
