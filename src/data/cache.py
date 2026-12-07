"""Atomic Parquet/CSV OHLCV disk cache with normalization and deduplication."""

from __future__ import annotations

import os
import tempfile
from pathlib import Path

import pandas as pd

OHLCV_COLUMNS: tuple[str, ...] = ("timestamp", "open", "high", "low", "close", "volume")
_SUPPORTED_FORMATS = frozenset({"parquet", "csv"})


def symbol_to_filename(symbol: str) -> str:
    """Convert spot symbol like 'BTC/USDT' to safe filename stem 'BTC_USDT'."""
    return symbol.strip().upper().replace("/", "_")


def filename_to_symbol(stem: str) -> str:
    """Convert filename stem like 'BTC_USDT' back to 'BTC/USDT'."""
    if "/" in stem:
        return stem
    if "_" not in stem:
        return stem
    base, quote = stem.rsplit("_", 1)
    return f"{base}/{quote}"


def empty_ohlcv_df() -> pd.DataFrame:
    """Return an empty DataFrame with canonical OHLCV dtypes."""
    return pd.DataFrame(
        {
            "timestamp": pd.Series(dtype="int64"),
            "open": pd.Series(dtype="float64"),
            "high": pd.Series(dtype="float64"),
            "low": pd.Series(dtype="float64"),
            "close": pd.Series(dtype="float64"),
            "volume": pd.Series(dtype="float64"),
        }
    )


class OHLCVCache:
    """Manages local Parquet/CSV OHLCV files with atomic writes and deduplication."""

    def __init__(self, data_dir: str | Path = "data/ohlcv") -> None:
        self.data_dir = Path(data_dir)

    @staticmethod
    def _validate_fmt(fmt: str) -> str:
        norm = fmt.strip().lower()
        if norm not in _SUPPORTED_FORMATS:
            raise ValueError(f"Format cache tidak didukung: '{fmt}'. Pilih parquet|csv")
        return norm

    def path_for(
        self,
        exchange_id: str,
        symbol: str,
        timeframe: str,
        fmt: str = "parquet",
    ) -> Path:
        norm_fmt = self._validate_fmt(fmt)
        safe_symbol = symbol_to_filename(symbol)
        return self.data_dir / exchange_id.lower() / timeframe / f"{safe_symbol}.{norm_fmt}"

    @staticmethod
    def normalize_df(df: pd.DataFrame) -> pd.DataFrame:
        """Enforce canonical columns, numeric dtypes, ascending sort, and unique timestamps."""
        if df is None or len(df) == 0:
            return empty_ohlcv_df()

        missing = [col for col in OHLCV_COLUMNS if col not in df.columns]
        if missing:
            raise ValueError(f"Kolom OHLCV hilang: {', '.join(missing)}")

        out = df.loc[:, list(OHLCV_COLUMNS)].copy()
        out["timestamp"] = pd.to_numeric(out["timestamp"], errors="coerce")
        out = out.dropna(subset=["timestamp"])
        if len(out) == 0:
            return empty_ohlcv_df()

        out["timestamp"] = out["timestamp"].astype("int64")
        for col in ("open", "high", "low", "close", "volume"):
            out[col] = pd.to_numeric(out[col], errors="coerce").astype("float64")

        out = out.sort_values("timestamp", ascending=True, kind="mergesort")
        out = out.drop_duplicates(subset=["timestamp"], keep="last")
        return out.reset_index(drop=True)

    def load(
        self,
        exchange_id: str,
        symbol: str,
        timeframe: str,
        fmt: str = "parquet",
    ) -> pd.DataFrame:
        path = self.path_for(exchange_id, symbol, timeframe, fmt=fmt)
        if not path.is_file():
            return empty_ohlcv_df()
        norm_fmt = self._validate_fmt(fmt)
        df = pd.read_parquet(path, engine="pyarrow") if norm_fmt == "parquet" else pd.read_csv(path)
        return self.normalize_df(df)

    def load_path(self, path: str | Path) -> pd.DataFrame:
        file_path = Path(path)
        if not file_path.is_file():
            return empty_ohlcv_df()
        suffix = file_path.suffix.lstrip(".").lower()
        fmt = self._validate_fmt(suffix)
        df = (
            pd.read_parquet(file_path, engine="pyarrow")
            if fmt == "parquet"
            else pd.read_csv(file_path)
        )
        return self.normalize_df(df)

    def save(
        self,
        exchange_id: str,
        symbol: str,
        timeframe: str,
        df: pd.DataFrame,
        fmt: str = "parquet",
    ) -> Path:
        norm_fmt = self._validate_fmt(fmt)
        path = self.path_for(exchange_id, symbol, timeframe, fmt=norm_fmt)
        path.parent.mkdir(parents=True, exist_ok=True)
        normalized = self.normalize_df(df)

        fd, tmp_name = tempfile.mkstemp(
            dir=path.parent,
            prefix=f".{path.stem}.",
            suffix=f".{norm_fmt}.tmp",
        )
        os.close(fd)
        tmp_path = Path(tmp_name)
        try:
            if norm_fmt == "parquet":
                normalized.to_parquet(tmp_path, engine="pyarrow", index=False)
            else:
                normalized.to_csv(tmp_path, index=False)
            os.replace(tmp_path, path)
        except Exception:
            if tmp_path.exists():
                tmp_path.unlink()
            raise
        return path

    def merge_and_save(
        self,
        exchange_id: str,
        symbol: str,
        timeframe: str,
        new_df: pd.DataFrame,
        fmt: str = "parquet",
    ) -> pd.DataFrame:
        existing = self.load(exchange_id, symbol, timeframe, fmt=fmt)
        if len(existing) == 0:
            merged = self.normalize_df(new_df)
        elif len(new_df) == 0:
            merged = existing
        else:
            norm_new = self.normalize_df(new_df)
            merged = self.normalize_df(pd.concat([existing, norm_new], ignore_index=True))
        self.save(exchange_id, symbol, timeframe, merged, fmt=fmt)
        return merged

    def get_last_timestamp(
        self,
        exchange_id: str,
        symbol: str,
        timeframe: str,
        fmt: str = "parquet",
    ) -> int | None:
        df = self.load(exchange_id, symbol, timeframe, fmt=fmt)
        if len(df) == 0:
            return None
        return int(df["timestamp"].iloc[-1])

    def get_first_timestamp(
        self,
        exchange_id: str,
        symbol: str,
        timeframe: str,
        fmt: str = "parquet",
    ) -> int | None:
        df = self.load(exchange_id, symbol, timeframe, fmt=fmt)
        if len(df) == 0:
            return None
        return int(df["timestamp"].iloc[0])

    def list_cached_files(
        self,
        exchange_id: str | None = None,
    ) -> list[tuple[str, str, str, str, Path]]:
        if not self.data_dir.is_dir():
            return []

        results: list[tuple[str, str, str, str, Path]] = []
        target_ex = exchange_id.lower() if exchange_id else None
        for ex_dir in sorted(self.data_dir.iterdir()):
            if not ex_dir.is_dir():
                continue
            if target_ex is not None and ex_dir.name.lower() != target_ex:
                continue
            for tf_dir in sorted(ex_dir.iterdir()):
                if not tf_dir.is_dir():
                    continue
                for file_path in sorted(tf_dir.iterdir()):
                    if not file_path.is_file():
                        continue
                    ext = file_path.suffix.lstrip(".").lower()
                    if ext not in _SUPPORTED_FORMATS:
                        continue
                    results.append(
                        (
                            ex_dir.name,
                            tf_dir.name,
                            filename_to_symbol(file_path.stem),
                            ext,
                            file_path,
                        )
                    )
        return results
