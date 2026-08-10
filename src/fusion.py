"""Look-ahead-safe sector-sentiment fusion for validated portfolio targets."""
from __future__ import annotations

from collections.abc import Iterable, Mapping
from numbers import Real
import math

import numpy as np
import pandas as pd

from src import portfolios

DEFAULT_ALPHA = 0.35
AUDIT_COLUMNS = [
    "fund", "asset_family", "method", "rebalance_date", "ticker", "sector",
    "base_weight", "weight", "lagged_sentiment_signal", "signal_available",
    "tilt_multiplier", "weight_change_from_sentiment", "alpha",
]


def _normalise(values):
    result = pd.to_datetime(pd.Series(values), errors="raise")
    if isinstance(result.dtype, pd.DatetimeTZDtype):
        result = result.dt.tz_convert(None)
    return result.dt.normalize().astype("datetime64[ns]")


def _prepare_weights(weights, ticker_sectors, crypto_tickers, fund, method):
    if not isinstance(weights, pd.DataFrame) or weights.empty:
        raise ValueError("weights must be a non-empty pandas DataFrame")
    if {"rebalance_date", "ticker"} <= set(weights.columns):
        source = "base_weight" if "base_weight" in weights else "weight"
        if source not in weights:
            raise ValueError("long weights is missing required column: weight or base_weight")
        out = weights.copy()
        out["base_weight"] = out[source]
    else:
        wide = weights.copy()
        wide.index = pd.DatetimeIndex(pd.to_datetime(wide.index, errors="raise"))
        wide.index.name = "rebalance_date"
        out = wide.rename_axis(columns="ticker").stack().rename("base_weight").reset_index()
    out["rebalance_date"] = _normalise(out["rebalance_date"])
    out["ticker"] = out["ticker"].astype(str)
    if out.duplicated(["rebalance_date", "ticker"]).any():
        raise ValueError("weights contains duplicate rebalance_date + ticker keys")
    out["base_weight"] = pd.to_numeric(out["base_weight"], errors="coerce")
    if not np.isfinite(out["base_weight"]).all() or (out["base_weight"] < 0).any():
        raise ValueError("weights must be finite, long-only and non-negative")
    crypto = set(map(str, crypto_tickers))
    if "asset_family" in out:
        crypto |= set(out.loc[out["asset_family"].astype(str).str.lower().eq("crypto"), "ticker"])
    out["asset_family"] = np.where(out["ticker"].isin(crypto), "Crypto", "Equity")
    if "sector" not in out:
        out["sector"] = pd.NA
    if ticker_sectors is not None:
        if isinstance(ticker_sectors, Mapping):
            mapping = pd.DataFrame({"ticker": list(ticker_sectors), "_sector": list(ticker_sectors.values())})
        elif isinstance(ticker_sectors, pd.Series):
            mapping = ticker_sectors.rename("_sector").rename_axis("ticker").reset_index()
        elif isinstance(ticker_sectors, pd.DataFrame) and {"ticker", "sector"} <= set(ticker_sectors.columns):
            mapping = ticker_sectors[["ticker", "sector"]].rename(columns={"sector": "_sector"})
        else:
            raise ValueError("ticker_sectors must contain unique ticker and sector values")
        mapping["ticker"] = mapping["ticker"].astype(str)
        if mapping["ticker"].duplicated().any():
            raise ValueError("ticker_sectors contains duplicate ticker keys")
        out = out.merge(mapping, on="ticker", how="left", validate="many_to_one")
        comparable = out["sector"].notna() & out["_sector"].notna()
        conflict = out.loc[comparable, "sector"].ne(out.loc[comparable, "_sector"])
        if conflict.any():
            raise ValueError("conflicting ticker sector mappings")
        out["sector"] = out["sector"].fillna(out["_sector"])
        out = out.drop(columns="_sector")
    missing = out["asset_family"].eq("Equity") & out["sector"].isna()
    if missing.any():
        raise ValueError("equity weights are missing sector mappings")
    if not np.allclose(out.groupby("rebalance_date")["base_weight"].sum(), 1.0, atol=1e-8):
        raise ValueError("baseline weights must sum to one")
    if "fund" not in out:
        out["fund"] = fund or "Sentiment Tilt"
    if "method" not in out:
        out["method"] = method or "minimum_variance"
    return out


def _prepare_sentiment(sentiment):
    required = {"trading_date", "sector", "lagged_sentiment_signal"}
    if not isinstance(sentiment, pd.DataFrame) or not required <= set(sentiment.columns):
        missing = required - set(getattr(sentiment, "columns", []))
        raise ValueError(f"sentiment is missing required columns: {sorted(missing)}")
    columns = list(required) + (["signal_available"] if "signal_available" in sentiment else [])
    out = sentiment[columns].copy()
    out["trading_date"] = _normalise(out["trading_date"])
    if out.duplicated(["trading_date", "sector"]).any():
        raise ValueError("sentiment contains duplicate trading_date + sector keys")
    out["lagged_sentiment_signal"] = pd.to_numeric(out["lagged_sentiment_signal"], errors="coerce")
    finite = out["lagged_sentiment_signal"].dropna()
    if not np.isfinite(finite).all() or ((finite < -1) | (finite > 1)).any():
        raise ValueError("lagged_sentiment_signal must be finite and bounded to [-1, 1]")
    out["signal_available"] = (
        out["lagged_sentiment_signal"].notna() if "signal_available" not in out
        else out["signal_available"].fillna(False).astype(bool) & out["lagged_sentiment_signal"].notna()
    )
    return out


def _match(equities, signals):
    parts = []
    for sector, left in equities.groupby("sector", sort=False):
        right = signals.loc[signals["sector"].eq(sector)].rename(columns={"trading_date": "matched_signal_date"})
        if right.empty:
            part = left.assign(lagged_sentiment_signal=np.nan, signal_available=False, matched_signal_date=pd.NaT)
        else:
            part = pd.merge_asof(
                left.sort_values("rebalance_date"),
                right.drop(columns="sector").sort_values("matched_signal_date"),
                left_on="rebalance_date", right_on="matched_signal_date", direction="backward",
            )
            part["signal_available"] = part["signal_available"].fillna(False)
        parts.append(part)
    return pd.concat(parts, ignore_index=True)


def _capped(preferred, budget, cap):
    if len(preferred) * cap + 1e-10 < budget:
        raise ValueError("equity sleeve budget is infeasible under the single-asset cap")
    result = pd.Series(0.0, index=preferred.index)
    active, remaining = list(preferred.index), budget
    while active:
        values = preferred.loc[active]
        if values.sum() <= 0:
            raise ValueError("tilted equity weights are infeasible")
        proposed = remaining * values / values.sum()
        over = list(proposed.index[proposed > cap + 1e-12])
        if not over:
            result.loc[active] = proposed
            break
        result.loc[over] = cap
        remaining -= cap * len(over)
        active = [x for x in active if x not in over]
    return result


def apply_sentiment(weights, sentiment, *, alpha=DEFAULT_ALPHA, ticker_sectors=None,
                    crypto_tickers=(), max_weight="auto", fund=None, method=None):
    """Tilt equity targets using the latest lagged signal on or before rebalance."""
    if isinstance(alpha, bool) or not isinstance(alpha, Real):
        raise TypeError("alpha must be a finite number between 0 and 1")
    alpha = float(alpha)
    if not math.isfinite(alpha) or not 0 <= alpha <= 1:
        raise ValueError("alpha must be a finite number between 0 and 1")
    base = _prepare_weights(weights, ticker_sectors, crypto_tickers, fund, method)
    signals = _prepare_sentiment(sentiment)
    cap = portfolios._resolve_max_weight(max_weight, base["ticker"].nunique())
    results = []
    for _, group in base.groupby("rebalance_date", sort=True):
        if (group["base_weight"] > cap + 1e-8).any():
            raise ValueError("baseline weights exceed the applicable single-asset cap")
        crypto = group[group["asset_family"].eq("Crypto")].copy()
        equity = _match(group[group["asset_family"].eq("Equity")].copy(), signals)
        if equity.empty:
            raise ValueError("sentiment fusion requires equity assets")
        signal = equity["lagged_sentiment_signal"].where(equity["signal_available"], 0.0)
        equity["tilt_multiplier"] = 1 + alpha * signal
        indexed = equity.set_index("ticker")
        raw = indexed["base_weight"] * indexed["tilt_multiplier"]
        tilted = indexed["base_weight"] if alpha == 0 or np.allclose(equity["tilt_multiplier"], 1.0, atol=0) else _capped(raw, equity["base_weight"].sum(), cap)
        equity["weight"] = equity["ticker"].map(tilted)
        crypto["lagged_sentiment_signal"] = np.nan
        crypto["signal_available"] = False
        crypto["matched_signal_date"] = pd.NaT
        crypto["tilt_multiplier"] = 1.0
        crypto["weight"] = crypto["base_weight"]
        joined = pd.concat([equity, crypto], ignore_index=True, sort=False)
        joined["signal_available"] = joined["signal_available"].astype(bool)
        joined["weight_change_from_sentiment"] = joined["weight"] - joined["base_weight"]
        joined["alpha"] = alpha
        if abs(joined["weight"].sum() - 1) > 1e-8 or (joined["weight"] < -1e-10).any() or (joined["weight"] > cap + 1e-8).any():
            raise ValueError("tilted weights violate budget, long-only, or cap constraints")
        results.append(joined)
    out = pd.concat(results).sort_values(["rebalance_date", "ticker"]).reset_index(drop=True)
    return out[AUDIT_COLUMNS + ["matched_signal_date"]]


def _simulate(returns, targets, live_dates, cost_bps, periods):
    panel = portfolios._prepare_returns(returns).dropna(axis=0, how="any")
    live_dates = pd.DatetimeIndex(live_dates)
    if not live_dates.difference(panel.index).empty:
        raise ValueError("returns is missing baseline OOS dates")
    panel, targets = panel.loc[live_dates], targets.reindex(columns=panel.columns, fill_value=0.0)
    if targets.empty or targets.index[0] != live_dates[0] or not targets.index.isin(live_dates).all():
        raise ValueError("target dates must match the baseline OOS period")
    current = None
    gross, costs, net, actual, turnover = {}, {}, {}, {}, {}
    for date, day in panel.iterrows():
        if date in targets.index:
            target = targets.loc[date]
            pretrade = pd.Series(0.0, index=panel.columns) if current is None else current
            turn = 1.0 if current is None else 0.5 * float((target - pretrade).abs().sum())
            current, turnover[date] = target, turn
            cost = turn * cost_bps / 10000
        else:
            cost = 0.0
        actual[date], gross[date] = current.copy(), float((current * day).sum())
        costs[date], net[date] = cost, gross[date] - cost
        post = current * (1 + day)
        current = post / post.sum() if post.sum() > 0 else current
    daily, turns = pd.Series(net, name="portfolio_return"), pd.Series(turnover, name="turnover")
    metrics = portfolios.performance_metrics(daily, periods)
    metrics["average_rebalance_turnover"] = turns.mean()
    return {"daily_returns": daily,
            "gross_daily_returns": pd.Series(gross, name="gross_portfolio_return"),
            "transaction_costs": pd.Series(costs, name="transaction_cost"),
            "target_weights": targets,
            "actual_weights": pd.DataFrame(actual).T, "turnover": turns,
            "metrics": metrics, "first_live_date": live_dates[0],
            "settings": {"periods_per_year": periods, "transaction_cost_bps": cost_bps}}


def _metrics(daily, turnover, periods):
    m = portfolios.performance_metrics(daily, periods)
    return {"annualised_return": m["annualised_return"], "annualised_volatility": m["annualised_volatility"],
            "sharpe_ratio": m["sharpe_ratio"], "maximum_drawdown": m["max_drawdown"],
            "sortino_ratio": m["sortino_ratio"], "var_95": m["daily_var_95"],
            "cvar_95": m["daily_cvar_95"], "average_rebalance_turnover": float(turnover.mean())}


def evaluate_sentiment_fusion(returns, baseline, sentiment, *, ticker_sectors,
                              crypto_tickers=(), alpha=DEFAULT_ALPHA, max_weight="auto",
                              transaction_cost_bps=None, fund=None, method="minimum_variance"):
    """Compare actual baseline and tilted daily OOS returns on identical dates."""
    required = {"target_weights", "daily_returns", "turnover", "settings"}
    if not required <= set(baseline):
        raise ValueError(f"baseline is missing required entries: {sorted(required - set(baseline))}")
    periods = int(baseline["settings"].get("periods_per_year", 252))
    baseline_bps = float(baseline["settings"].get("transaction_cost_bps", 0))
    cost_bps = baseline_bps if transaction_cost_bps is None else float(transaction_cost_bps)
    if not math.isfinite(cost_bps) or cost_bps < 0 or not np.isclose(cost_bps, baseline_bps, atol=0):
        raise ValueError("baseline and enhanced transaction_cost_bps must be identical")
    audit = apply_sentiment(baseline["target_weights"], sentiment, alpha=alpha,
                            ticker_sectors=ticker_sectors, crypto_tickers=crypto_tickers,
                            max_weight=max_weight, fund=fund, method=method)
    targets = audit.pivot(index="rebalance_date", columns="ticker", values="weight").reindex(columns=baseline["target_weights"].columns)
    enhanced = _simulate(returns, targets, baseline["daily_returns"].index, cost_bps, periods)
    comparison = pd.DataFrame([
        _metrics(baseline["daily_returns"], baseline["turnover"], periods),
        _metrics(enhanced["daily_returns"], enhanced["turnover"], periods),
    ], index=["baseline", "enhanced"])
    comparison.loc["difference"] = comparison.loc["enhanced"] - comparison.loc["baseline"]
    return {"baseline": baseline, "enhanced": enhanced, "audit_weights": audit, "comparison": comparison}


__all__ = ["AUDIT_COLUMNS", "DEFAULT_ALPHA", "apply_sentiment", "evaluate_sentiment_fusion"]
