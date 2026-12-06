"""Causal technical indicators and anti-lookahead multi-timeframe alignment."""

from __future__ import annotations

import pandas as pd

from src.core.clock import parse_timeframe_seconds


def ema(series: pd.Series, period: int) -> pd.Series:
    """Compute causal Exponential Moving Average without future-data leakage."""
    if period < 1:
        raise ValueError(f"EMA period harus >= 1, dapat {period}")
    return series.astype("float64").ewm(span=period, adjust=False, min_periods=period).mean()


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


def align_confirm_timeframe(
    signal_df: pd.DataFrame,
    confirm_df: pd.DataFrame,
    tf_signal: str,
    tf_confirm: str,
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
        out["confirm_volume"] = float("nan")
        out["confirm_vol_avg20"] = float("nan")
        out["confirm_is_red"] = False
        return out.drop(columns=["_orig_pos", "sig_close_ts"])

    conf_sorted = confirm_df.sort_values("timestamp", kind="mergesort").reset_index(drop=True)
    conf_features = pd.DataFrame(
        {
            "conf_close_ts": conf_sorted["timestamp"].astype("int64") + tf_conf_ms,
            "confirm_close": conf_sorted["close"].astype("float64"),
            "confirm_ema21": ema(conf_sorted["close"], 21),
            "confirm_volume": conf_sorted["volume"].astype("float64"),
            "confirm_vol_avg20": rolling_volume_mean_prior(conf_sorted["volume"], 20),
            "confirm_is_red": (
                conf_sorted["close"].astype("float64") < conf_sorted["open"].astype("float64")
            ),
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
