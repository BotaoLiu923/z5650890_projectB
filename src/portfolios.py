"""Station 3 portfolio construction and walk-forward backtesting.

The functions here are intentionally reusable across equity, crypto, and
combined return panels. Optimisers use annualised inputs for numerical scaling,
while the backtest applies target weights at monthly rebalance dates and lets
weights drift between rebalances.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np
import pandas as pd
from scipy.optimize import minimize


METHODS = {"equal_weight", "minimum_variance", "maximum_sharpe", "risk_parity"}
_METHOD_ALIASES = {
    "equal": "equal_weight",
    "equal_weight": "equal_weight",
    "ew": "equal_weight",
    "min_variance": "minimum_variance",
    "minimum_variance": "minimum_variance",
    "minimum-variance": "minimum_variance",
    "max_sharpe": "maximum_sharpe",
    "maximum_sharpe": "maximum_sharpe",
    "maximum-sharpe": "maximum_sharpe",
    "risk_parity": "risk_parity",
    "risk-parity": "risk_parity",
}


@dataclass(frozen=True)
class OptimisationResult:
    weights: pd.Series
    diagnostics: dict


def _canonical_method(method: str) -> str:
    try:
        return _METHOD_ALIASES[method.lower()]
    except KeyError as exc:
        valid = ", ".join(sorted(METHODS))
        raise ValueError(f"unknown method '{method}'; expected one of {valid}") from exc


def _prepare_returns(returns: pd.DataFrame) -> pd.DataFrame:
    if not isinstance(returns, pd.DataFrame):
        raise TypeError("returns must be a pandas DataFrame")
    if returns.empty:
        raise ValueError("returns must not be empty")
    out = returns.copy()
    out.index = pd.DatetimeIndex(pd.to_datetime(out.index)).tz_localize(None)
    out = out.sort_index()
    out = out.apply(pd.to_numeric, errors="coerce")
    out = out.loc[:, out.notna().any(axis=0)]
    if out.empty:
        raise ValueError("returns has no usable asset columns")
    return out


def _equal_weights(assets: pd.Index) -> pd.Series:
    if len(assets) == 0:
        raise ValueError("at least one asset is required")
    return pd.Series(np.full(len(assets), 1.0 / len(assets)), index=assets, dtype=float)


def _validate_weight_vector(weights: pd.Series, assets: pd.Index, tol: float = 1e-6) -> None:
    values = weights.reindex(assets).to_numpy(dtype=float)
    if not np.isfinite(values).all():
        raise ValueError("portfolio weights contain non-finite values")
    if values.min(initial=0.0) < -tol:
        raise ValueError("portfolio weights violate long-only bounds")
    if values.max(initial=0.0) > 1.0 + tol:
        raise ValueError("portfolio weights exceed long-only upper bound")
    if not np.isclose(values.sum(), 1.0, atol=tol):
        raise ValueError("portfolio weights do not sum to one")


def _annualised_inputs(estimation_returns: pd.DataFrame, periods_per_year: int) -> tuple[np.ndarray, np.ndarray]:
    mu = estimation_returns.mean().to_numpy(dtype=float) * periods_per_year
    cov = estimation_returns.cov().to_numpy(dtype=float) * periods_per_year
    cov = np.nan_to_num(cov, nan=0.0, posinf=0.0, neginf=0.0)
    cov = (cov + cov.T) / 2.0
    cov = cov + np.eye(cov.shape[0]) * 1e-10
    return mu, cov


def _risk_contributions(weights: np.ndarray, cov: np.ndarray) -> np.ndarray:
    portfolio_variance = float(weights @ cov @ weights)
    if portfolio_variance <= 1e-16 or not np.isfinite(portfolio_variance):
        return np.full_like(weights, np.nan, dtype=float)
    marginal = cov @ weights
    return weights * marginal / portfolio_variance


def _run_slsqp(
    objective: Callable[[np.ndarray], float],
    assets: pd.Index,
    method: str,
    extra_diagnostics: dict | None = None,
) -> OptimisationResult:
    n_assets = len(assets)
    initial = np.full(n_assets, 1.0 / n_assets)
    result = minimize(
        objective,
        initial,
        method="SLSQP",
        bounds=[(0.0, 1.0)] * n_assets,
        constraints={"type": "eq", "fun": lambda w: float(np.sum(w) - 1.0)},
        options={"maxiter": 1000, "ftol": 1e-12, "disp": False},
    )

    fallback_used = False
    raw_weights = np.asarray(result.x if result.x is not None else initial, dtype=float)
    weights = pd.Series(raw_weights, index=assets, dtype=float)
    try:
        clipped = weights.clip(lower=0.0, upper=1.0)
        if clipped.sum() <= 0 or not np.isfinite(clipped.to_numpy()).all():
            raise ValueError("optimiser returned invalid weights")
        weights = clipped / clipped.sum()
        _validate_weight_vector(weights, assets)
        if not bool(result.success):
            raise ValueError("optimiser did not report success")
    except ValueError:
        fallback_used = True
        weights = _equal_weights(assets)

    diagnostics = {
        "solver_success": bool(result.success),
        "solver_status": int(result.status),
        "solver_message": str(result.message),
        "objective_value": float(result.fun) if np.isfinite(result.fun) else np.nan,
        "fallback_used": fallback_used,
    }
    if extra_diagnostics:
        diagnostics.update(extra_diagnostics)
    return OptimisationResult(weights=weights, diagnostics=diagnostics)


def optimise_weights(
    estimation_returns: pd.DataFrame,
    method: str = "minimum_variance",
    periods_per_year: int = 252,
) -> OptimisationResult:
    """Estimate long-only portfolio weights from one historical window."""
    method = _canonical_method(method)
    clean = estimation_returns.dropna(axis=0, how="any")
    clean = clean.loc[:, clean.notna().all(axis=0)]
    if clean.empty or clean.shape[1] == 0:
        raise ValueError("estimation window has no complete asset return history")

    assets = clean.columns
    if method == "equal_weight":
        weights = _equal_weights(assets)
        diagnostics = {
            "solver_success": True,
            "solver_status": 0,
            "solver_message": "equal weights; no numerical optimiser used",
            "objective_value": np.nan,
            "fallback_used": False,
        }
        return OptimisationResult(weights=weights, diagnostics=diagnostics)

    mu, cov = _annualised_inputs(clean, periods_per_year)

    if method == "minimum_variance":
        def objective(w: np.ndarray) -> float:
            return float(w @ cov @ w)

        return _run_slsqp(objective, assets, method)

    if method == "maximum_sharpe":
        def objective(w: np.ndarray) -> float:
            variance = float(w @ cov @ w)
            if variance <= 1e-16 or not np.isfinite(variance):
                return 1e6
            expected = float(w @ mu)
            return -expected / np.sqrt(variance)

        return _run_slsqp(objective, assets, method)

    target = np.full(len(assets), 1.0 / len(assets))

    def objective(w: np.ndarray) -> float:
        contributions = _risk_contributions(w, cov)
        if not np.isfinite(contributions).all():
            return 1e6
        return float(np.sum((contributions - target) ** 2))

    rp = _run_slsqp(objective, assets, method)
    contributions = _risk_contributions(rp.weights.to_numpy(dtype=float), cov)
    dispersion = float(np.nanmax(contributions) - np.nanmin(contributions))
    rp.diagnostics["risk_contribution_dispersion"] = dispersion
    if dispersion > 1e-3 and not rp.diagnostics["fallback_used"]:
        rp.diagnostics["solver_message"] = f"{rp.diagnostics['solver_message']} | high risk contribution dispersion"
    return rp


def _monthly_rebalance_dates(index: pd.DatetimeIndex, start_pos: int) -> list[pd.Timestamp]:
    live_dates = index[start_pos:]
    if live_dates.empty:
        return []
    frame = pd.DataFrame({"date": live_dates, "month": live_dates.to_period("M")})
    return frame.groupby("month", sort=True)["date"].first().tolist()


def _drawdown_from_growth(growth: pd.Series) -> pd.Series:
    running_max = growth.cummax()
    return growth / running_max - 1.0


def performance_metrics(daily_returns: pd.Series, periods_per_year: int = 252) -> dict:
    """Annualised geometric return, volatility, Sharpe, and max drawdown."""
    returns = pd.Series(daily_returns, dtype=float).dropna()
    if returns.empty:
        return {
            "annualised_return": np.nan,
            "annualised_volatility": np.nan,
            "sharpe_ratio": np.nan,
            "max_drawdown": np.nan,
        }
    growth = (1.0 + returns).cumprod()
    total_growth = float(growth.iloc[-1])
    annualised_return = total_growth ** (periods_per_year / len(returns)) - 1.0
    daily_std = float(returns.std(ddof=1)) if len(returns) > 1 else 0.0
    annualised_volatility = float(daily_std * np.sqrt(periods_per_year)) if len(returns) > 1 else 0.0
    sharpe = float(returns.mean() / daily_std * np.sqrt(periods_per_year)) if daily_std > 1e-16 else np.nan
    max_drawdown = float(_drawdown_from_growth(growth).min())
    return {
        "annualised_return": float(annualised_return),
        "annualised_volatility": float(annualised_volatility),
        "sharpe_ratio": float(sharpe) if np.isfinite(sharpe) else np.nan,
        "max_drawdown": max_drawdown,
    }


def oos_backtest(
    returns: pd.DataFrame,
    method: str = "minimum_variance",
    estimation_window: int = 252,
    periods_per_year: int = 252,
) -> dict:
    """Run a strict monthly walk-forward out-of-sample portfolio backtest.

    A rebalance on date t estimates weights from the complete window ending at
    t-1, applies those target weights to the date-t return, and then lets the
    realised weights drift until the next monthly rebalance.
    """
    method = _canonical_method(method)
    if estimation_window <= 0:
        raise ValueError("estimation_window must be positive")
    if periods_per_year <= 0:
        raise ValueError("periods_per_year must be positive")

    panel = _prepare_returns(returns).dropna(axis=0, how="any")
    if panel.empty:
        raise ValueError("returns has no complete rows after dropping missing values")
    if len(panel) <= estimation_window:
        raise ValueError("returns length must exceed the estimation window")

    start_pos = estimation_window
    rebalance_dates = set(_monthly_rebalance_dates(panel.index, start_pos))
    if not rebalance_dates:
        raise ValueError("no live rebalance dates are available after the estimation window")

    assets = panel.columns
    current_weights: pd.Series | None = None
    daily_returns = []
    actual_weights = []
    target_weights = []
    turnovers = []
    diagnostics = []

    for pos in range(start_pos, len(panel)):
        date = panel.index[pos]
        day_returns = panel.iloc[pos].astype(float)
        tradable_assets = day_returns.index[day_returns.notna()]
        if len(tradable_assets) == 0:
            continue

        if date in rebalance_dates or current_weights is None:
            window = panel.iloc[pos - estimation_window:pos].loc[:, tradable_assets]
            eligible_assets = window.columns[window.notna().all(axis=0)]
            if len(eligible_assets) == 0:
                continue
            window = window.loc[:, eligible_assets]
            result = optimise_weights(window, method=method, periods_per_year=periods_per_year)
            new_target = pd.Series(0.0, index=assets, dtype=float)
            new_target.loc[result.weights.index] = result.weights
            _validate_weight_vector(new_target.loc[new_target > 0], new_target.index[new_target > 0])

            is_initial_rebalance = current_weights is None
            pre_trade = current_weights.reindex(assets).fillna(0.0) if current_weights is not None else pd.Series(0.0, index=assets)
            turnover = 1.0 if is_initial_rebalance else 0.5 * float((new_target - pre_trade).abs().sum())
            current_weights = new_target

            target_weights.append((date, new_target.copy()))
            turnovers.append((date, turnover))
            diag = {
                "method": method,
                "rebalance_date": date,
                "estimation_start": window.index[0],
                "estimation_end": window.index[-1],
                "estimation_observations": int(len(window)),
                "weight_sum": float(new_target.sum()),
                "min_weight": float(new_target.min()),
                "max_weight": float(new_target.max()),
                "pre_trade_weight_sum": float(pre_trade.sum()),
                "turnover": float(turnover),
                "turnover_convention": "initial_cash_to_invested_equals_1; later_rebalances_half_sum_abs_drifted_weights",
                **result.diagnostics,
            }
            diagnostics.append(diag)

        pre_return_weights = current_weights.reindex(assets).fillna(0.0)
        actual_weights.append((date, pre_return_weights.copy()))
        realised_returns = day_returns.reindex(assets).fillna(0.0)
        portfolio_return = float((pre_return_weights * realised_returns).sum())
        daily_returns.append((date, portfolio_return))

        post_values = pre_return_weights * (1.0 + realised_returns)
        post_total = float(post_values.sum())
        if post_total > 0 and np.isfinite(post_total):
            current_weights = post_values / post_total
        else:
            current_weights = pre_return_weights

    oos_returns = pd.Series(dict(daily_returns), name="portfolio_return", dtype=float).sort_index()
    growth = (1.0 + oos_returns).cumprod().rename("growth_of_one_dollar")
    drawdown = _drawdown_from_growth(growth).rename("drawdown")
    target = pd.DataFrame({date: weights for date, weights in target_weights}).T if target_weights else pd.DataFrame(columns=assets)
    target.index.name = "date"
    actual = pd.DataFrame({date: weights for date, weights in actual_weights}).T if actual_weights else pd.DataFrame(columns=assets)
    actual.index.name = "date"
    turnover = pd.Series(dict(turnovers), name="turnover", dtype=float).sort_index()
    diagnostics_frame = pd.DataFrame(diagnostics)

    return {
        "daily_returns": oos_returns,
        "growth": growth,
        "drawdown": drawdown,
        "target_weights": target,
        "actual_weights": actual,
        "turnover": turnover,
        "metrics": performance_metrics(oos_returns, periods_per_year=periods_per_year),
        "diagnostics": diagnostics_frame,
        "first_live_date": oos_returns.index[0] if not oos_returns.empty else pd.NaT,
        "settings": {
            "method": method,
            "estimation_window": int(estimation_window),
            "periods_per_year": int(periods_per_year),
            "rebalance_frequency": "monthly_first_available",
            "risk_free_rate_annual": 0.0,
            "transaction_cost": 0.0,
            "turnover_convention": "initial_cash_to_invested_equals_1; later_rebalances_half_sum_abs_drifted_weights",
        },
    }


__all__ = [
    "METHODS",
    "OptimisationResult",
    "optimise_weights",
    "oos_backtest",
    "performance_metrics",
]
