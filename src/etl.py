"""Station 1 ETL for Project B foundation inputs.

All raw datasets are loaded through src.data_access, copied immediately, cleaned
without mutating cached source objects, and validated before feature construction.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import pandas as pd

from src import data_access


CRYPTO_END_DATE = pd.Timestamp("2023-12-31")
EXTREME_RETURN_THRESHOLD = 0.20

PRICE_COLUMNS = {"ticker", "date", "open", "high", "low", "close", "adjClose", "volume"}
EQUITY_COLUMNS = PRICE_COLUMNS | {"sector"}
CRYPTO_COLUMNS = PRICE_COLUMNS
NEWS_COLUMNS = {"date", "ticker", "sector", "title", "url", "publisher"}


@dataclass(frozen=True)
class CleaningDiagnostics:
    """Small immutable record of checks performed during cleaning."""

    raw_rows: int
    cleaned_rows: int
    duplicate_rows_removed: int = 0
    post_cap_rows_removed: int = 0
    duplicate_key_rows: int = 0
    start_date: pd.Timestamp | None = None
    end_date: pd.Timestamp | None = None
    unique_tickers: int = 0
    extreme_return_count: int = 0
    missing_values: dict[str, int] | None = None


def validate_required_columns(df: pd.DataFrame, required: Iterable[str], name: str) -> None:
    """Raise a clear error if a dataset is missing required columns."""
    missing = set(required).difference(df.columns)
    if missing:
        raise ValueError(f"{name} is missing required columns: {sorted(missing)}")


def normalise_date_column(series: pd.Series) -> pd.Series:
    """Return timezone-naive midnight-normalised datetimes."""
    dates = pd.to_datetime(series)
    if isinstance(dates.dtype, pd.DatetimeTZDtype):
        dates = dates.dt.tz_convert(None)
    return dates.dt.normalize().astype("datetime64[ns]")


def duplicate_count(df: pd.DataFrame, keys: list[str]) -> int:
    """Count duplicate rows on a key without altering the data."""
    validate_required_columns(df, keys, "duplicate check input")
    return int(df.duplicated(keys).sum())


def _extreme_return_count(df: pd.DataFrame, price_col: str = "adjClose") -> int:
    returns = (
        df.sort_values(["ticker", "date"])
        .groupby("ticker", sort=False)[price_col]
        .pct_change(fill_method=None)
        .abs()
    )
    return int((returns > EXTREME_RETURN_THRESHOLD).sum())


def _attach_diagnostics(df: pd.DataFrame, diagnostics: CleaningDiagnostics) -> pd.DataFrame:
    df.attrs["diagnostics"] = diagnostics
    return df


def load_clean_equities() -> pd.DataFrame:
    """Load, copy, validate, date-normalise, sort, and return full equity prices."""
    raw = data_access.load_equity_prices()
    df = raw.copy(deep=True)
    validate_required_columns(df, EQUITY_COLUMNS, "equity prices")

    df["date"] = normalise_date_column(df["date"])
    df = df.sort_values(["ticker", "date"], kind="mergesort").reset_index(drop=True)

    duplicate_rows = duplicate_count(df, ["ticker", "date"])
    if duplicate_rows:
        raise ValueError(f"equity prices has {duplicate_rows} duplicate rows on ticker + date")

    diagnostics = CleaningDiagnostics(
        raw_rows=len(raw),
        cleaned_rows=len(df),
        duplicate_key_rows=duplicate_rows,
        start_date=df["date"].min(),
        end_date=df["date"].max(),
        unique_tickers=int(df["ticker"].nunique()),
        extreme_return_count=_extreme_return_count(df),
        missing_values={col: int(value) for col, value in df.isna().sum().items()},
    )
    return _attach_diagnostics(df, diagnostics)


def load_clean_crypto() -> pd.DataFrame:
    """Load, copy, validate, cap at 2023-12-31, and return daily crypto prices."""
    raw = data_access.load_crypto_prices()
    df = raw.copy(deep=True)
    validate_required_columns(df, CRYPTO_COLUMNS, "crypto prices")

    df["date"] = normalise_date_column(df["date"])
    post_cap_rows = int((df["date"] > CRYPTO_END_DATE).sum())
    df = df.loc[df["date"] <= CRYPTO_END_DATE].copy()
    df = df.sort_values(["ticker", "date"], kind="mergesort").reset_index(drop=True)

    duplicate_rows = duplicate_count(df, ["ticker", "date"])
    if duplicate_rows:
        raise ValueError(f"crypto prices has {duplicate_rows} duplicate rows on ticker + date")

    diagnostics = CleaningDiagnostics(
        raw_rows=len(raw),
        cleaned_rows=len(df),
        post_cap_rows_removed=post_cap_rows,
        duplicate_key_rows=duplicate_rows,
        start_date=df["date"].min(),
        end_date=df["date"].max(),
        unique_tickers=int(df["ticker"].nunique()),
        extreme_return_count=_extreme_return_count(df),
        missing_values={col: int(value) for col, value in df.isna().sum().items()},
    )
    return _attach_diagnostics(df, diagnostics)


def load_clean_news() -> pd.DataFrame:
    """Load, copy, validate, date-normalise, exact-deduplicate, and sort headlines."""
    raw = data_access.load_news_headlines()
    df = raw.copy(deep=True)
    validate_required_columns(df, NEWS_COLUMNS, "news headlines")

    df["date"] = normalise_date_column(df["date"])
    exact_duplicates = duplicate_count(df, ["ticker", "date", "title"])
    df = df.drop_duplicates(["ticker", "date", "title"], keep="first").copy()
    df = df.sort_values(["ticker", "date", "title"], kind="mergesort").reset_index(drop=True)

    diagnostics = CleaningDiagnostics(
        raw_rows=len(raw),
        cleaned_rows=len(df),
        duplicate_rows_removed=exact_duplicates,
        start_date=df["date"].min(),
        end_date=df["date"].max(),
        unique_tickers=int(df["ticker"].nunique()),
        missing_values={col: int(value) for col, value in df.isna().sum().items()},
    )
    return _attach_diagnostics(df, diagnostics)


__all__ = [
    "CRYPTO_END_DATE",
    "CRYPTO_COLUMNS",
    "EQUITY_COLUMNS",
    "EXTREME_RETURN_THRESHOLD",
    "NEWS_COLUMNS",
    "CleaningDiagnostics",
    "duplicate_count",
    "load_clean_crypto",
    "load_clean_equities",
    "load_clean_news",
    "normalise_date_column",
    "validate_required_columns",
]
