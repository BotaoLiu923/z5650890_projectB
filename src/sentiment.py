"""Baseline VADER headline sentiment and an equal-weight sector index.

Headline text is passed to VADER unchanged. Weekend and holiday alignment is
performed upstream in :mod:`src.features`; this module aggregates the resulting
``trading_date`` and lags the sector index by one equity trading observation.
"""
from __future__ import annotations

from collections.abc import Iterable
import math
from numbers import Integral, Real
from typing import Any

import pandas as pd
from nltk.sentiment import SentimentIntensityAnalyzer


HEADLINE_COLUMNS = [
    "headline_date",
    "trading_date",
    "ticker",
    "sector",
    "title",
    "vader_negative",
    "vader_neutral",
    "vader_positive",
    "sentiment_score",
]
TICKER_DAY_COLUMNS = [
    "trading_date",
    "ticker",
    "sector",
    "sentiment_score",
    "headline_count",
    "has_news",
]
SECTOR_INDEX_COLUMNS = [
    "trading_date",
    "sector",
    "sentiment_score",
    "lagged_sentiment_score",
    "ticker_count",
    "covered_ticker_count",
    "headline_count",
    "coverage_ratio",
    "historical_sentiment_mean",
    "historical_sentiment_std",
    "standardised_sentiment_score",
    "lagged_sentiment_signal",
    "signal_available",
]


def _require_columns(frame: pd.DataFrame, required: Iterable[str], name: str) -> None:
    missing = set(required).difference(frame.columns)
    if missing:
        raise ValueError(f"{name} is missing required columns: {sorted(missing)}")


def _normalise_dates(values: Iterable[Any]) -> pd.Series:
    dates = pd.to_datetime(pd.Series(values), errors="raise")
    if isinstance(dates.dtype, pd.DatetimeTZDtype):
        dates = dates.dt.tz_convert(None)
    return dates.dt.normalize().astype("datetime64[ns]")


def _calendar_index(equity_trading_calendar: Iterable[Any]) -> pd.DatetimeIndex:
    dates = _normalise_dates(equity_trading_calendar).dropna().unique()
    calendar = pd.DatetimeIndex(dates).sort_values()
    if calendar.empty:
        raise ValueError("equity_trading_calendar must contain at least one valid date")
    return calendar


def _new_analyser() -> SentimentIntensityAnalyzer:
    try:
        return SentimentIntensityAnalyzer()
    except LookupError as exc:
        raise LookupError(
            "NLTK's vader_lexicon is unavailable. Install it once with: "
            "python -m nltk.downloader vader_lexicon"
        ) from exc


def score_headlines(
    panel: pd.DataFrame,
    *,
    analyser: Any | None = None,
) -> pd.DataFrame:
    """Score each unique raw title once and map plain VADER scores to all rows."""
    required = {"headline_date", "trading_date", "ticker", "sector", "title"}
    _require_columns(panel, required, "headline panel")

    work = panel.loc[:, list(required)].copy(deep=True)
    if work[list(required)].isna().any().any():
        raise ValueError("headline panel contains missing required values")
    if not work["title"].map(lambda value: isinstance(value, str)).all():
        raise ValueError("headline panel title values must be strings")

    work["headline_date"] = _normalise_dates(work["headline_date"])
    work["trading_date"] = _normalise_dates(work["trading_date"])
    vader = analyser if analyser is not None else _new_analyser()

    unique_titles = pd.unique(work["title"])
    title_scores: dict[str, dict[str, float]] = {}
    required_score_keys = {"neg", "neu", "pos", "compound"}
    for title in unique_titles:
        result = vader.polarity_scores(title)
        missing_keys = required_score_keys.difference(result)
        if missing_keys:
            raise ValueError(f"VADER result is missing score keys: {sorted(missing_keys)}")
        title_scores[title] = {key: float(result[key]) for key in required_score_keys}

    work["vader_negative"] = work["title"].map(lambda title: title_scores[title]["neg"])
    work["vader_neutral"] = work["title"].map(lambda title: title_scores[title]["neu"])
    work["vader_positive"] = work["title"].map(lambda title: title_scores[title]["pos"])
    work["sentiment_score"] = work["title"].map(lambda title: title_scores[title]["compound"])
    work = work.sort_values(
        ["trading_date", "ticker", "headline_date", "title"], kind="mergesort"
    ).reset_index(drop=True)
    out = work.loc[:, HEADLINE_COLUMNS].copy()
    out.attrs["diagnostics"] = {
        "headline_rows": int(len(out)),
        "unique_titles_scored": int(len(unique_titles)),
    }
    return out


def _validate_ticker_sector_mapping(scores: pd.DataFrame) -> pd.DataFrame:
    if scores[["ticker", "sector"]].isna().any().any():
        raise ValueError("sentiment scores contain missing ticker or sector values")
    sector_counts = scores.groupby("ticker", sort=False, dropna=False)["sector"].nunique(
        dropna=False
    )
    conflicts = sector_counts.loc[sector_counts != 1].index.tolist()
    if conflicts:
        raise ValueError(
            "each ticker must map to exactly one sector; conflicting tickers: "
            f"{sorted(conflicts)}"
        )
    return (
        scores[["ticker", "sector"]]
        .drop_duplicates()
        .sort_values(["ticker", "sector"], kind="mergesort")
        .reset_index(drop=True)
    )


def _validate_standardisation_parameters(
    minimum_history: int,
    signal_scale: float,
) -> tuple[int, float]:
    if (
        isinstance(minimum_history, bool)
        or not isinstance(minimum_history, Integral)
        or minimum_history <= 0
    ):
        raise ValueError("minimum_history must be a positive integer")
    if (
        isinstance(signal_scale, bool)
        or not isinstance(signal_scale, Real)
        or not math.isfinite(float(signal_scale))
        or signal_scale <= 0
    ):
        raise ValueError("signal_scale must be positive and finite")
    return int(minimum_history), float(signal_scale)


def _add_historical_standardisation(
    sector_index: pd.DataFrame,
    *,
    minimum_history: int,
    signal_scale: float,
) -> pd.DataFrame:
    """Add expanding, strictly historical sector z-scores and tradable signals."""
    minimum_history, signal_scale = _validate_standardisation_parameters(
        minimum_history, signal_scale
    )
    work = sector_index.copy(deep=True)
    grouped = work.groupby("sector", sort=False)["sentiment_score"]
    work["historical_sentiment_mean"] = grouped.transform(
        lambda values: values.expanding(
            min_periods=minimum_history
        ).mean().shift(1)
    )
    work["historical_sentiment_std"] = grouped.transform(
        lambda values: values.expanding(
            min_periods=minimum_history
        ).std(ddof=1).shift(1)
    )
    valid_std = work["historical_sentiment_std"].gt(0)
    work["standardised_sentiment_score"] = (
        (work["sentiment_score"] - work["historical_sentiment_mean"])
        / work["historical_sentiment_std"]
    ).where(valid_std)
    work["lagged_sentiment_signal"] = (
        work.groupby("sector", sort=False)["standardised_sentiment_score"]
        .shift(1)
        .div(signal_scale)
        .clip(lower=-1.0, upper=1.0)
    )
    work["signal_available"] = work["lagged_sentiment_signal"].notna()
    return work


def aggregate_ticker_day_sentiment(
    scores: pd.DataFrame,
    equity_trading_calendar: Iterable[Any] | None = None,
) -> pd.DataFrame:
    """Mean-aggregate headlines and build a neutral-filled ticker-day grid."""
    required = {"trading_date", "ticker", "sector", "sentiment_score"}
    _require_columns(scores, required, "headline sentiment scores")
    if scores.empty:
        raise ValueError("headline sentiment scores must contain at least one row")

    work = scores.loc[:, list(required)].copy(deep=True)
    if work[["trading_date", "sentiment_score"]].isna().any().any():
        raise ValueError("headline sentiment scores contain missing required values")
    work["trading_date"] = _normalise_dates(work["trading_date"])
    ticker_map = _validate_ticker_sector_mapping(work)

    calendar_values = (
        work["trading_date"]
        if equity_trading_calendar is None
        else equity_trading_calendar
    )
    calendar = _calendar_index(calendar_values)
    outside = ~work["trading_date"].isin(calendar)
    if outside.any():
        bad_dates = (
            work.loc[outside, "trading_date"].drop_duplicates().sort_values().tolist()
        )
        raise ValueError(
            f"sentiment scores contain dates outside equity_trading_calendar: {bad_dates}"
        )

    observed = (
        work.groupby(
            ["trading_date", "ticker", "sector"], sort=True, as_index=False
        ).agg(
            sentiment_score=("sentiment_score", "mean"),
            headline_count=("sentiment_score", "size"),
        )
    )
    grid = pd.MultiIndex.from_product(
        [calendar, ticker_map["ticker"].tolist()],
        names=["trading_date", "ticker"],
    ).to_frame(index=False)
    grid = grid.merge(ticker_map, on="ticker", how="left", validate="many_to_one")
    grid = grid.merge(
        observed,
        on=["trading_date", "ticker", "sector"],
        how="left",
        validate="one_to_one",
    )
    grid["headline_count"] = grid["headline_count"].fillna(0).astype("int64")
    grid["has_news"] = grid["headline_count"].gt(0)
    grid["sentiment_score"] = grid["sentiment_score"].fillna(0.0).astype(float)
    grid = grid.sort_values(
        ["trading_date", "ticker"], kind="mergesort"
    ).reset_index(drop=True)
    out = grid.loc[:, TICKER_DAY_COLUMNS].copy()
    out.attrs["diagnostics"] = {
        "ticker_count": int(ticker_map["ticker"].nunique()),
        "trading_date_count": int(len(calendar)),
        "no_news_ticker_days": int((~out["has_news"]).sum()),
    }
    return out


def sector_sentiment_index(
    scores: pd.DataFrame,
    equity_trading_calendar: Iterable[Any] | None = None,
    *,
    minimum_history: int = 60,
    signal_scale: float = 2.5,
) -> pd.DataFrame:
    """Build raw and historically standardised ticker-equal-weight sector signals."""
    minimum_history, signal_scale = _validate_standardisation_parameters(
        minimum_history, signal_scale
    )
    ticker_days = aggregate_ticker_day_sentiment(
        scores, equity_trading_calendar
    )
    index = (
        ticker_days.groupby(
            ["trading_date", "sector"], sort=True, as_index=False
        ).agg(
            sentiment_score=("sentiment_score", "mean"),
            ticker_count=("ticker", "nunique"),
            covered_ticker_count=("has_news", "sum"),
            headline_count=("headline_count", "sum"),
        )
    )
    index["ticker_count"] = index["ticker_count"].astype("int64")
    index["covered_ticker_count"] = index["covered_ticker_count"].astype("int64")
    index["headline_count"] = index["headline_count"].astype("int64")
    index["coverage_ratio"] = (
        index["covered_ticker_count"] / index["ticker_count"]
    )
    index = index.sort_values(
        ["trading_date", "sector"], kind="mergesort"
    ).reset_index(drop=True)
    index["lagged_sentiment_score"] = index.groupby(
        "sector", sort=False
    )["sentiment_score"].shift(1)
    index = _add_historical_standardisation(
        index,
        minimum_history=minimum_history,
        signal_scale=signal_scale,
    )
    out = index.loc[:, SECTOR_INDEX_COLUMNS].copy()
    out.attrs["diagnostics"] = {
        "ticker_day_rows": int(len(ticker_days)),
        "sector_count": int(out["sector"].nunique()),
        "minimum_history": minimum_history,
        "signal_scale": signal_scale,
        "available_signal_rows": int(out["signal_available"].sum()),
    }
    return out


__all__ = [
    "HEADLINE_COLUMNS",
    "SECTOR_INDEX_COLUMNS",
    "TICKER_DAY_COLUMNS",
    "aggregate_ticker_day_sentiment",
    "score_headlines",
    "sector_sentiment_index",
]
