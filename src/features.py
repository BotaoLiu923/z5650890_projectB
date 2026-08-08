"""Station 2 foundation features for Project B modelling inputs.

This module prepares return matrices and a headline-to-trading-day panel only.
It deliberately does not score sentiment, optimise portfolios, or backtest.
"""
from __future__ import annotations

import pandas as pd

from src import etl


RETURN_COL = "return"


def _normalise_date(series: pd.Series) -> pd.Series:
    return etl.normalise_date_column(series)


def _require_unique_price_keys(prices: pd.DataFrame) -> None:
    duplicate_rows = int(prices.duplicated(["ticker", "date"]).sum())
    if duplicate_rows:
        raise ValueError(f"prices has {duplicate_rows} duplicate rows on ticker + date")


def daily_returns(prices: pd.DataFrame, price_col: str = "adjClose") -> pd.DataFrame:
    """Calculate simple daily returns from adjusted close within each ticker.

    Returns are produced as a deterministic wide panel with dates as the index and
    tickers as columns. Missing first observations and missing prices are left as
    NaN; no forward-fill, backfill, zero-fill, or cross-ticker calculation is used.
    """
    required = {"ticker", "date", price_col}
    etl.validate_required_columns(prices, required, "prices")

    out = prices[["ticker", "date", price_col]].copy()
    out["date"] = _normalise_date(out["date"])
    out = out.sort_values(["ticker", "date"], kind="mergesort").reset_index(drop=True)
    _require_unique_price_keys(out)

    out[RETURN_COL] = out.groupby("ticker", sort=False)[price_col].pct_change(fill_method=None)
    wide = out.pivot(index="date", columns="ticker", values=RETURN_COL)
    wide = wide.sort_index().sort_index(axis=1)
    wide.columns.name = None
    wide.index.name = "date"
    return wide


def build_return_panels(
    equities: pd.DataFrame,
    crypto: pd.DataFrame,
    price_col: str = "adjClose",
) -> dict[str, pd.DataFrame]:
    """Build equity, crypto full-calendar, and equity-calendar combined panels."""
    equity_returns = daily_returns(equities, price_col=price_col)
    crypto_returns = daily_returns(crypto, price_col=price_col)
    combined = equity_returns.join(crypto_returns, how="left")
    combined = combined.reindex(equity_returns.index)
    return {
        "equity_returns": equity_returns,
        "crypto_returns_full_calendar": crypto_returns,
        "combined_returns": combined,
    }


def _calendar_frame(equity_trading_dates: pd.Series | pd.Index | list) -> pd.DataFrame:
    dates = pd.DatetimeIndex(_normalise_date(pd.Series(equity_trading_dates)).dropna().unique()).sort_values()
    if dates.empty:
        raise ValueError("equity_trading_dates must contain at least one valid date")
    return pd.DataFrame({"trading_date": dates})


def map_headlines_to_trading_days(
    headlines: pd.DataFrame,
    equity_trading_dates: pd.Series | pd.Index | list,
) -> pd.DataFrame:
    """Map each headline date to the same or next available equity trading date."""
    required = {"date", "ticker", "sector", "title"}
    etl.validate_required_columns(headlines, required, "headlines")

    news = headlines.copy()
    news["headline_date"] = _normalise_date(news["date"])
    news["_headline_order"] = range(len(news))
    calendar = _calendar_frame(equity_trading_dates)

    mapped = pd.merge_asof(
        news.sort_values("headline_date", kind="mergesort"),
        calendar,
        left_on="headline_date",
        right_on="trading_date",
        direction="forward",
    )
    return mapped.sort_values("_headline_order", kind="mergesort").drop(columns="_headline_order").reset_index(drop=True)


def assemble_headline_panel(
    headlines: pd.DataFrame,
    equity_trading_dates: pd.Series | pd.Index | list,
) -> pd.DataFrame:
    """Return clean headline rows mapped to an explicit equity trading calendar.

    The output preserves one row per headline, including original and mapped
    dates. It keeps raw title text for later sentiment scoring and deliberately
    creates no sentiment score.
    """
    mapped = map_headlines_to_trading_days(headlines, equity_trading_dates)
    mapped.attrs["unmapped_headlines"] = int(mapped["trading_date"].isna().sum())

    keep_cols = ["ticker", "sector", "title", "headline_date", "trading_date"]
    optional_cols = [col for col in ["url", "publisher"] if col in mapped.columns]
    panel = mapped.loc[mapped["trading_date"].notna(), keep_cols + optional_cols].copy()
    panel = panel.sort_values(["trading_date", "ticker", "headline_date", "title"], kind="mergesort").reset_index(drop=True)
    panel.attrs["unmapped_headlines"] = mapped.attrs["unmapped_headlines"]
    return panel


__all__ = [
    "RETURN_COL",
    "assemble_headline_panel",
    "build_return_panels",
    "daily_returns",
    "map_headlines_to_trading_days",
]
