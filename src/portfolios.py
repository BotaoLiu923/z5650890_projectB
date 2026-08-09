"""Station 3 portfolio construction and walk-forward backtesting.

The functions here are intentionally reusable across equity, crypto, and
combined return panels. Optimisers use annualised inputs for numerical scaling,
while the backtest uses monthly-first-available rebalancing by default, supports
a fixed-observation schedule through ``rebalance_step``, and lets weights drift
between rebalances.
"""
from __future__ import annotations

from dataclasses import dataclass
from numbers import Integral
from typing import Callable, Iterable, Literal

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
MaxWeightSetting = float | int | None | Literal["auto"]


@dataclass(frozen=True)
class OptimisationResult:
    weights: pd.Series
    diagnostics: dict


@dataclass(frozen=True)
class ConstraintConfig:
    requested_max_weight: MaxWeightSetting
    max_weight: float
    crypto_tickers: tuple[str, ...]
    max_crypto_weight: float | None
    crypto_cap_applied: bool
    crypto_assets: tuple[str, ...]


@dataclass(frozen=True)
class RobustInputs:
    returns: pd.DataFrame
    mu: np.ndarray
    cov: np.ndarray
    diagnostics: dict


def auto_max_weight(n_assets: int) -> float:
    """Return the project's dynamic long-only single-asset cap."""
    if n_assets <= 0:
        raise ValueError("n_assets must be positive")
    if n_assets <= 12:
        return 0.30
    if n_assets <= 30:
        return 0.18
    return 0.10


def _format_setting(value: object) -> object:
    return value if value is None or value == "auto" else float(value)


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


def _validate_weight_vector(
    weights: pd.Series,
    assets: pd.Index,
    tol: float = 1e-6,
    max_weight: float = 1.0,
    crypto_assets: Iterable[str] | None = None,
    max_crypto_weight: float | None = None,
) -> None:
    values = weights.reindex(assets).fillna(0.0).to_numpy(dtype=float)
    if not np.isfinite(values).all():
        raise ValueError("portfolio weights contain non-finite values")
    if values.min(initial=0.0) < -tol:
        raise ValueError("portfolio weights violate long-only bounds")
    if values.max(initial=0.0) > max_weight + tol:
        raise ValueError(f"portfolio weights exceed max_weight={max_weight:.6g}")
    if not np.isclose(values.sum(), 1.0, atol=tol):
        raise ValueError("portfolio weights do not sum to one")
    if max_crypto_weight is not None and crypto_assets is not None:
        crypto_weight = float(weights.reindex(list(crypto_assets)).fillna(0.0).sum())
        if crypto_weight > max_crypto_weight + tol:
            raise ValueError(f"portfolio weights exceed max_crypto_weight={max_crypto_weight:.6g}")


def _resolve_max_weight(max_weight: MaxWeightSetting, n_assets: int) -> float:
    if max_weight == "auto":
        return auto_max_weight(n_assets)
    if max_weight is None:
        return 1.0
    cap = float(max_weight)
    if not np.isfinite(cap) or cap <= 0.0 or cap > 1.0:
        raise ValueError("max_weight must be 'auto', None, or a number greater than 0 and at most 1")
    return cap


def _constraint_config(
    assets: pd.Index,
    max_weight: MaxWeightSetting = None,
    crypto_tickers: Iterable[str] | None = None,
    max_crypto_weight: float | None = None,
) -> ConstraintConfig:
    n_assets = len(assets)
    if n_assets == 0:
        raise ValueError("at least one asset is required")

    cap = _resolve_max_weight(max_weight, n_assets)
    min_feasible_cap = 1.0 / n_assets
    if cap + 1e-12 < min_feasible_cap:
        raise ValueError(
            f"max_weight={cap:.6g} is infeasible for {n_assets} assets; "
            f"must be at least {min_feasible_cap:.6g}"
        )

    tickers = tuple(dict.fromkeys(str(ticker) for ticker in (crypto_tickers or ())))
    unknown = sorted(set(tickers).difference(map(str, assets)))
    if unknown:
        missing = ", ".join(unknown)
        raise ValueError(f"crypto_tickers contains assets not in returns: {missing}")
    if max_crypto_weight is not None and not tickers:
        raise ValueError("crypto_tickers must be provided when max_crypto_weight is set")

    crypto_cap = None if max_crypto_weight is None else float(max_crypto_weight)
    if crypto_cap is not None and (not np.isfinite(crypto_cap) or crypto_cap < 0.0 or crypto_cap > 1.0):
        raise ValueError("max_crypto_weight must be between 0 and 1")

    crypto_assets = tuple(ticker for ticker in tickers if ticker in assets)
    crypto_cap_applied = crypto_cap is not None and 0 < len(crypto_assets) < n_assets
    if crypto_cap_applied:
        non_crypto_count = n_assets - len(crypto_assets)
        total_capacity = non_crypto_count * cap + min(len(crypto_assets) * cap, crypto_cap)
        if total_capacity + 1e-12 < 1.0:
            raise ValueError(
                "max_crypto_weight and max_weight are infeasible together; "
                "available constrained capacity is below 1"
            )

    return ConstraintConfig(
        requested_max_weight=max_weight,
        max_weight=cap,
        crypto_tickers=tickers,
        max_crypto_weight=crypto_cap,
        crypto_cap_applied=crypto_cap_applied,
        crypto_assets=crypto_assets,
    )

def _constraints_for_slsqp(assets: pd.Index, config: ConstraintConfig) -> list[dict]:
    constraints = [{"type": "eq", "fun": lambda w: float(np.sum(w) - 1.0)}]
    if config.crypto_cap_applied:
        crypto_positions = np.array([asset in config.crypto_assets for asset in assets], dtype=bool)
        constraints.append({
            "type": "ineq",
            "fun": lambda w, mask=crypto_positions, cap=config.max_crypto_weight: float(cap - np.sum(w[mask])),
        })
    return constraints


def _constrain_preferred_weights(preferred: pd.Series, assets: pd.Index, config: ConstraintConfig) -> pd.Series:
    preferred = preferred.reindex(assets).astype(float).replace([np.inf, -np.inf], np.nan).fillna(0.0)
    preferred = preferred.clip(lower=0.0)
    if float(preferred.sum()) <= 0.0:
        preferred = pd.Series(1.0, index=assets, dtype=float)

    weights = pd.Series(0.0, index=assets, dtype=float)
    remaining = 1.0
    crypto_set = set(config.crypto_assets)

    for _ in range(len(assets) * 4 + 4):
        if remaining <= 1e-12:
            break
        individual_room = config.max_weight - weights
        eligible = individual_room[individual_room > 1e-12].index.tolist()
        if config.crypto_cap_applied:
            crypto_weight = float(weights.reindex(config.crypto_assets).fillna(0.0).sum())
            crypto_room = max(0.0, float(config.max_crypto_weight) - crypto_weight)
            eligible = [asset for asset in eligible if asset not in crypto_set or crypto_room > 1e-12]
        if not eligible:
            raise ValueError("unable to construct fallback weights that satisfy constraints")

        prefs = preferred.loc[eligible]
        if float(prefs.sum()) <= 0.0:
            prefs = pd.Series(1.0, index=eligible, dtype=float)
        desired = remaining * prefs / float(prefs.sum())
        clipped = np.minimum(desired, individual_room.loc[eligible])

        if config.crypto_cap_applied:
            crypto_names = [asset for asset in eligible if asset in crypto_set]
            if crypto_names:
                crypto_weight = float(weights.reindex(config.crypto_assets).fillna(0.0).sum())
                crypto_room = max(0.0, float(config.max_crypto_weight) - crypto_weight)
                crypto_add = float(clipped.loc[crypto_names].sum())
                if crypto_add > crypto_room + 1e-12:
                    scale = crypto_room / crypto_add if crypto_add > 0.0 else 0.0
                    clipped.loc[crypto_names] = clipped.loc[crypto_names] * scale

        added = float(clipped.sum())
        if added <= 1e-12:
            raise ValueError("unable to construct fallback weights that satisfy constraints")
        weights.loc[eligible] += clipped
        remaining = 1.0 - float(weights.sum())

    if abs(1.0 - float(weights.sum())) > 1e-8:
        raise ValueError("unable to construct fallback weights that satisfy constraints")
    weights = weights / weights.sum()
    active_crypto_assets = config.crypto_assets if config.crypto_cap_applied else None
    active_crypto_cap = config.max_crypto_weight if config.crypto_cap_applied else None
    _validate_weight_vector(
        weights,
        assets,
        max_weight=config.max_weight,
        crypto_assets=active_crypto_assets,
        max_crypto_weight=active_crypto_cap,
    )
    return weights


def _fallback_weights(assets: pd.Index, config: ConstraintConfig) -> pd.Series:
    return _constrain_preferred_weights(_equal_weights(assets), assets, config)


def _validate_robust_parameters(
    winsorise_lower_quantile: float,
    winsorise_upper_quantile: float,
    covariance_shrinkage: float,
    covariance_epsilon: float,
    mean_shrinkage: float,
) -> None:
    if not 0.0 <= winsorise_lower_quantile < winsorise_upper_quantile <= 1.0:
        raise ValueError("winsorise quantiles must satisfy 0 <= lower < upper <= 1")
    if not 0.0 <= covariance_shrinkage <= 1.0:
        raise ValueError("covariance_shrinkage must be between 0 and 1")
    if not np.isfinite(covariance_epsilon) or covariance_epsilon < 0.0:
        raise ValueError("covariance_epsilon must be a non-negative finite number")
    if not 0.0 <= mean_shrinkage <= 1.0:
        raise ValueError("mean_shrinkage must be between 0 and 1")


def _robust_estimation_inputs(
    estimation_returns: pd.DataFrame,
    periods_per_year: int,
    method: str,
    winsorise_lower_quantile: float = 0.01,
    winsorise_upper_quantile: float = 0.99,
    covariance_shrinkage: float = 0.10,
    covariance_epsilon: float = 1e-10,
    mean_shrinkage: float = 0.50,
) -> RobustInputs:
    _validate_robust_parameters(
        winsorise_lower_quantile,
        winsorise_upper_quantile,
        covariance_shrinkage,
        covariance_epsilon,
        mean_shrinkage,
    )
    lower = estimation_returns.quantile(winsorise_lower_quantile, axis=0)
    upper = estimation_returns.quantile(winsorise_upper_quantile, axis=0)
    robust = estimation_returns.clip(lower=lower, upper=upper, axis=1)

    daily_mu = robust.mean().to_numpy(dtype=float)
    if method == "maximum_sharpe":
        cross_sectional_mean = float(np.nanmean(daily_mu))
        daily_mu = (1.0 - mean_shrinkage) * daily_mu + mean_shrinkage * cross_sectional_mean
    mu = daily_mu * periods_per_year

    sample_cov = robust.cov().to_numpy(dtype=float)
    sample_cov = np.nan_to_num(sample_cov, nan=0.0, posinf=0.0, neginf=0.0)
    sample_cov = (sample_cov + sample_cov.T) / 2.0
    diagonal_cov = np.diag(np.diag(sample_cov))
    cov = ((1.0 - covariance_shrinkage) * sample_cov + covariance_shrinkage * diagonal_cov) * periods_per_year
    cov = cov + np.eye(cov.shape[0]) * covariance_epsilon

    diagnostics = {
        "winsorise_lower_quantile": float(winsorise_lower_quantile),
        "winsorise_upper_quantile": float(winsorise_upper_quantile),
        "covariance_shrinkage": float(covariance_shrinkage),
        "covariance_epsilon": float(covariance_epsilon),
        "mean_shrinkage": float(mean_shrinkage),
        "robust_estimation_applied": True,
    }
    return RobustInputs(returns=robust, mu=mu, cov=cov, diagnostics=diagnostics)


def _inverse_volatility_weights(estimation_returns: pd.DataFrame, config: ConstraintConfig) -> pd.Series:
    vol = estimation_returns.std(ddof=1).astype(float).replace([np.inf, -np.inf], np.nan)
    inverse = 1.0 / vol
    inverse = inverse.replace([np.inf, -np.inf], np.nan).fillna(0.0)
    if float(inverse.sum()) <= 0.0:
        inverse = pd.Series(1.0, index=estimation_returns.columns, dtype=float)
    return _constrain_preferred_weights(inverse, estimation_returns.columns, config)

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
    config: ConstraintConfig,
    fallback_weights: pd.Series,
    extra_diagnostics: dict | None = None,
) -> OptimisationResult:
    initial = fallback_weights.reindex(assets).to_numpy(dtype=float)
    result = minimize(
        objective,
        initial,
        method="SLSQP",
        bounds=[(0.0, config.max_weight)] * len(assets),
        constraints=_constraints_for_slsqp(assets, config),
        options={"maxiter": 1000, "ftol": 1e-12, "disp": False},
    )

    fallback_used = False
    fallback_method = None
    raw_weights = np.asarray(result.x if result.x is not None else initial, dtype=float)
    weights = pd.Series(raw_weights, index=assets, dtype=float)
    try:
        clipped = weights.clip(lower=0.0, upper=config.max_weight)
        if clipped.sum() <= 0 or not np.isfinite(clipped.to_numpy()).all():
            raise ValueError("optimiser returned invalid weights")
        weights = clipped / clipped.sum()
        active_crypto_assets = config.crypto_assets if config.crypto_cap_applied else None
        active_crypto_cap = config.max_crypto_weight if config.crypto_cap_applied else None
        _validate_weight_vector(
            weights,
            assets,
            max_weight=config.max_weight,
            crypto_assets=active_crypto_assets,
            max_crypto_weight=active_crypto_cap,
        )
        if not bool(result.success):
            raise ValueError("optimiser did not report success")
    except ValueError:
        fallback_used = True
        fallback_method = "inverse_volatility"
        weights = fallback_weights.copy()

    diagnostics = {
        "solver_success": bool(result.success) and not fallback_used,
        "solver_status": int(result.status),
        "solver_message": str(result.message),
        "objective_value": float(result.fun) if np.isfinite(result.fun) else np.nan,
        "fallback_used": fallback_used,
        "fallback_method": fallback_method,
        "requested_max_weight": _format_setting(config.requested_max_weight),
        "resolved_max_weight": config.max_weight,
        "max_weight": config.max_weight,
        "max_crypto_weight": config.max_crypto_weight,
        "crypto_cap_applied": config.crypto_cap_applied,
        "crypto_sleeve_weight": float(weights.reindex(config.crypto_assets).fillna(0.0).sum()),
    }
    if extra_diagnostics:
        diagnostics.update(extra_diagnostics)
    return OptimisationResult(weights=weights, diagnostics=diagnostics)

def optimise_weights(
    estimation_returns: pd.DataFrame,
    method: str = "minimum_variance",
    periods_per_year: int = 252,
    max_weight: MaxWeightSetting = None,
    crypto_tickers: Iterable[str] | None = None,
    max_crypto_weight: float | None = None,
    winsorise_lower_quantile: float = 0.01,
    winsorise_upper_quantile: float = 0.99,
    covariance_shrinkage: float = 0.10,
    covariance_epsilon: float = 1e-10,
    mean_shrinkage: float = 0.50,
) -> OptimisationResult:
    """Estimate long-only portfolio weights from one historical window."""
    method = _canonical_method(method)
    clean = estimation_returns.dropna(axis=0, how="any")
    clean = clean.loc[:, clean.notna().all(axis=0)]
    if clean.empty or clean.shape[1] == 0:
        raise ValueError("estimation window has no complete asset return history")
    if periods_per_year <= 0:
        raise ValueError("periods_per_year must be positive")

    assets = clean.columns
    config = _constraint_config(
        assets,
        max_weight=max_weight,
        crypto_tickers=crypto_tickers,
        max_crypto_weight=max_crypto_weight,
    )
    if method == "equal_weight":
        _validate_robust_parameters(
            winsorise_lower_quantile,
            winsorise_upper_quantile,
            covariance_shrinkage,
            covariance_epsilon,
            mean_shrinkage,
        )
        weights = _fallback_weights(assets, config)
        diagnostics = {
            "solver_success": True,
            "solver_status": 0,
            "solver_message": "equal weights; no numerical optimiser used",
            "objective_value": np.nan,
            "fallback_used": False,
            "fallback_method": None,
            "requested_max_weight": _format_setting(config.requested_max_weight),
            "resolved_max_weight": config.max_weight,
            "max_weight": config.max_weight,
            "max_crypto_weight": config.max_crypto_weight,
            "crypto_cap_applied": config.crypto_cap_applied,
            "crypto_sleeve_weight": float(weights.reindex(config.crypto_assets).fillna(0.0).sum()),
            "winsorise_lower_quantile": float(winsorise_lower_quantile),
            "winsorise_upper_quantile": float(winsorise_upper_quantile),
            "covariance_shrinkage": float(covariance_shrinkage),
            "covariance_epsilon": float(covariance_epsilon),
            "mean_shrinkage": float(mean_shrinkage),
            "robust_estimation_applied": False,
        }
        return OptimisationResult(weights=weights, diagnostics=diagnostics)

    robust = _robust_estimation_inputs(
        clean,
        periods_per_year=periods_per_year,
        method=method,
        winsorise_lower_quantile=winsorise_lower_quantile,
        winsorise_upper_quantile=winsorise_upper_quantile,
        covariance_shrinkage=covariance_shrinkage,
        covariance_epsilon=covariance_epsilon,
        mean_shrinkage=mean_shrinkage,
    )
    mu, cov = robust.mu, robust.cov
    fallback_weights = _inverse_volatility_weights(robust.returns, config)

    if method == "minimum_variance":
        def objective(w: np.ndarray) -> float:
            return float(w @ cov @ w)

        return _run_slsqp(objective, assets, method, config, fallback_weights, robust.diagnostics)

    if method == "maximum_sharpe":
        def objective(w: np.ndarray) -> float:
            variance = float(w @ cov @ w)
            if variance <= 1e-16 or not np.isfinite(variance):
                return 1e6
            expected = float(w @ mu)
            return -expected / np.sqrt(variance)

        return _run_slsqp(objective, assets, method, config, fallback_weights, robust.diagnostics)

    target = np.full(len(assets), 1.0 / len(assets))

    def objective(w: np.ndarray) -> float:
        contributions = _risk_contributions(w, cov)
        if not np.isfinite(contributions).all():
            return 1e6
        return float(np.sum((contributions - target) ** 2))

    rp = _run_slsqp(objective, assets, method, config, fallback_weights, robust.diagnostics)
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


def _rebalance_dates(
    index: pd.DatetimeIndex,
    start_pos: int,
    rebalance_step: int | None,
) -> list[pd.Timestamp]:
    if rebalance_step is None:
        return _monthly_rebalance_dates(index, start_pos)
    return index[range(start_pos, len(index), rebalance_step)].tolist()


def _drawdown_from_growth(growth: pd.Series) -> pd.Series:
    running_max = growth.cummax().clip(lower=1.0)
    return growth / running_max - 1.0


def performance_metrics(daily_returns: pd.Series, periods_per_year: int = 252) -> dict:
    """Calculate performance and downside-risk metrics from daily net returns."""
    returns = pd.Series(daily_returns, dtype=float).dropna()
    if returns.empty:
        return {
            "annualised_return": np.nan,
            "annualised_volatility": np.nan,
            "sharpe_ratio": np.nan,
            "max_drawdown": np.nan,
            "annualised_downside_deviation": np.nan,
            "sortino_ratio": np.nan,
            "daily_var_95": np.nan,
            "daily_cvar_95": np.nan,
            "positive_day_rate": np.nan,
        }
    growth = (1.0 + returns).cumprod()
    total_growth = float(growth.iloc[-1])
    annualised_return = total_growth ** (periods_per_year / len(returns)) - 1.0
    daily_std = float(returns.std(ddof=1)) if len(returns) > 1 else 0.0
    annualised_volatility = float(daily_std * np.sqrt(periods_per_year)) if len(returns) > 1 else 0.0
    sharpe = float(returns.mean() / daily_std * np.sqrt(periods_per_year)) if daily_std > 1e-16 else np.nan
    max_drawdown = float(_drawdown_from_growth(growth).min())
    downside_daily = returns.clip(upper=0.0)
    daily_downside_deviation = float(np.sqrt(np.mean(np.square(downside_daily))))
    annualised_downside_deviation = float(daily_downside_deviation * np.sqrt(periods_per_year))
    sortino = (
        float(returns.mean() / daily_downside_deviation * np.sqrt(periods_per_year))
        if daily_downside_deviation > 1e-16
        else np.nan
    )
    q05 = float(returns.quantile(0.05))
    tail = returns.loc[returns <= q05]
    daily_var_95 = float(max(0.0, -q05))
    daily_cvar_95 = float(max(0.0, -float(tail.mean()))) if not tail.empty else np.nan
    positive_day_rate = float((returns > 0.0).mean())
    return {
        "annualised_return": float(annualised_return),
        "annualised_volatility": float(annualised_volatility),
        "sharpe_ratio": float(sharpe) if np.isfinite(sharpe) else np.nan,
        "max_drawdown": max_drawdown,
        "annualised_downside_deviation": annualised_downside_deviation,
        "sortino_ratio": float(sortino) if np.isfinite(sortino) else np.nan,
        "daily_var_95": daily_var_95,
        "daily_cvar_95": daily_cvar_95,
        "positive_day_rate": positive_day_rate,
    }


def oos_backtest(
    returns: pd.DataFrame,
    method: str = "minimum_variance",
    estimation_window: int = 252,
    periods_per_year: int = 252,
    max_weight: MaxWeightSetting = None,
    crypto_tickers: Iterable[str] | None = None,
    max_crypto_weight: float | None = None,
    transaction_cost_bps: float = 0.0,
    winsorise_lower_quantile: float = 0.01,
    winsorise_upper_quantile: float = 0.99,
    covariance_shrinkage: float = 0.10,
    covariance_epsilon: float = 1e-10,
    mean_shrinkage: float = 0.50,
    rebalance_step: int | None = None,
) -> dict:
    """Run a strict walk-forward out-of-sample portfolio backtest.

    A rebalance on date t estimates weights from the complete window ending at
    t-1, applies those target weights to the date-t return, and then lets the
    realised weights drift until the next rebalance. By default, rebalancing is
    monthly on the first available observation; ``rebalance_step`` selects a
    fixed-observation schedule instead.
    """
    method = _canonical_method(method)
    if estimation_window <= 0:
        raise ValueError("estimation_window must be positive")
    if periods_per_year <= 0:
        raise ValueError("periods_per_year must be positive")
    if rebalance_step is not None:
        if isinstance(rebalance_step, (bool, np.bool_)) or not isinstance(rebalance_step, Integral):
            raise TypeError("rebalance_step must be None or a positive integer")
        if rebalance_step <= 0:
            raise ValueError("rebalance_step must be a positive integer")
        rebalance_step = int(rebalance_step)
    transaction_cost_bps = float(transaction_cost_bps)
    if not np.isfinite(transaction_cost_bps) or transaction_cost_bps < 0.0:
        raise ValueError("transaction_cost_bps must be a non-negative finite number")
    _validate_robust_parameters(
        winsorise_lower_quantile,
        winsorise_upper_quantile,
        covariance_shrinkage,
        covariance_epsilon,
        mean_shrinkage,
    )

    panel = _prepare_returns(returns).dropna(axis=0, how="any")
    if panel.empty:
        raise ValueError("returns has no complete rows after dropping missing values")
    if len(panel) <= estimation_window:
        raise ValueError("returns length must exceed the estimation window")

    start_pos = estimation_window
    scheduled_rebalance_dates = _rebalance_dates(panel.index, start_pos, rebalance_step)
    rebalance_dates = set(scheduled_rebalance_dates)
    if not scheduled_rebalance_dates:
        raise ValueError("no live rebalance dates are available after the estimation window")
    holding_ends = {
        date: panel.index[panel.index.get_loc(next_date) - 1]
        for date, next_date in zip(scheduled_rebalance_dates, scheduled_rebalance_dates[1:])
    }
    holding_ends[scheduled_rebalance_dates[-1]] = panel.index[-1]

    assets = panel.columns
    full_config = _constraint_config(
        assets,
        max_weight=max_weight,
        crypto_tickers=crypto_tickers,
        max_crypto_weight=max_crypto_weight,
    )
    current_weights: pd.Series | None = None
    gross_daily_returns = []
    transaction_costs = []
    net_daily_returns = []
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
            result = optimise_weights(
                window,
                method=method,
                periods_per_year=periods_per_year,
                max_weight=max_weight,
                crypto_tickers=crypto_tickers,
                max_crypto_weight=max_crypto_weight,
                winsorise_lower_quantile=winsorise_lower_quantile,
                winsorise_upper_quantile=winsorise_upper_quantile,
                covariance_shrinkage=covariance_shrinkage,
                covariance_epsilon=covariance_epsilon,
                mean_shrinkage=mean_shrinkage,
            )
            new_target = pd.Series(0.0, index=assets, dtype=float)
            new_target.loc[result.weights.index] = result.weights
            active_crypto_assets = full_config.crypto_assets if full_config.crypto_cap_applied else None
            active_crypto_cap = full_config.max_crypto_weight if full_config.crypto_cap_applied else None
            _validate_weight_vector(
                new_target,
                assets,
                max_weight=full_config.max_weight,
                crypto_assets=active_crypto_assets,
                max_crypto_weight=active_crypto_cap,
            )

            is_initial_rebalance = current_weights is None
            pre_trade = current_weights.reindex(assets).fillna(0.0) if current_weights is not None else pd.Series(0.0, index=assets)
            turnover = 1.0 if is_initial_rebalance else 0.5 * float((new_target - pre_trade).abs().sum())
            current_cost = turnover * transaction_cost_bps / 10000.0
            current_weights = new_target

            target_weights.append((date, new_target.copy()))
            turnovers.append((date, turnover))
            diag = {
                "method": method,
                "rebalance_date": date,
                "training_start": window.index[0],
                "training_end": window.index[-1],
                "holding_end": holding_ends[date],
                "n_training_observations": int(len(window)),
                "estimation_start": window.index[0],
                "estimation_end": window.index[-1],
                "estimation_observations": int(len(window)),
                "weight_sum": float(new_target.sum()),
                "minimum_target_weight": float(new_target.min()),
                "maximum_target_weight": float(new_target.max()),
                "min_weight": float(new_target.min()),
                "max_weight": float(new_target.max()),
                "requested_max_weight": _format_setting(full_config.requested_max_weight),
                "configured_max_weight": float(full_config.max_weight),
                "resolved_max_weight": float(full_config.max_weight),
                "configured_crypto_sleeve_weight": full_config.max_crypto_weight,
                "configured_max_crypto_weight": full_config.max_crypto_weight,
                "crypto_cap_applied": full_config.crypto_cap_applied,
                "actual_crypto_sleeve_weight": float(new_target.reindex(full_config.crypto_assets).fillna(0.0).sum()),
                "crypto_sleeve_weight": float(new_target.reindex(full_config.crypto_assets).fillna(0.0).sum()),
                "pre_trade_weight_sum": float(pre_trade.sum()),
                "turnover": float(turnover),
                "transaction_cost_bps": float(transaction_cost_bps),
                "transaction_cost": float(current_cost),
                "turnover_convention": "initial_cash_to_invested_equals_1; later_rebalances_half_sum_abs_drifted_weights",
                **result.diagnostics,
            }
            diag["max_weight"] = float(new_target.max())
            diagnostics.append(diag)
        else:
            current_cost = 0.0

        pre_return_weights = current_weights.reindex(assets).fillna(0.0)
        actual_weights.append((date, pre_return_weights.copy()))
        realised_returns = day_returns.reindex(assets).fillna(0.0)
        portfolio_return = float((pre_return_weights * realised_returns).sum())
        gross_daily_returns.append((date, portfolio_return))
        transaction_costs.append((date, current_cost))
        net_daily_returns.append((date, portfolio_return - current_cost))

        post_values = pre_return_weights * (1.0 + realised_returns)
        post_total = float(post_values.sum())
        if post_total > 0 and np.isfinite(post_total):
            current_weights = post_values / post_total
        else:
            current_weights = pre_return_weights

    gross_returns = pd.Series(dict(gross_daily_returns), name="gross_portfolio_return", dtype=float).sort_index()
    costs = pd.Series(dict(transaction_costs), name="transaction_cost", dtype=float).sort_index()
    oos_returns = pd.Series(dict(net_daily_returns), name="portfolio_return", dtype=float).sort_index()
    growth = (1.0 + oos_returns).cumprod().rename("growth_of_one_dollar")
    drawdown = _drawdown_from_growth(growth).rename("drawdown")
    target = pd.DataFrame({date: weights for date, weights in target_weights}).T if target_weights else pd.DataFrame(columns=assets)
    target.index.name = "date"
    actual = pd.DataFrame({date: weights for date, weights in actual_weights}).T if actual_weights else pd.DataFrame(columns=assets)
    actual.index.name = "date"
    turnover = pd.Series(dict(turnovers), name="turnover", dtype=float).sort_index()
    diagnostics_frame = pd.DataFrame(diagnostics)
    metrics = performance_metrics(oos_returns, periods_per_year=periods_per_year)
    metrics["average_rebalance_turnover"] = float(turnover.mean()) if not turnover.empty else np.nan
    schedule_convention = "monthly_first_available" if rebalance_step is None else "fixed_observation"

    return {
        "daily_returns": oos_returns,
        "gross_daily_returns": gross_returns,
        "transaction_costs": costs,
        "growth": growth,
        "drawdown": drawdown,
        "target_weights": target,
        "actual_weights": actual,
        "turnover": turnover,
        "metrics": metrics,
        "diagnostics": diagnostics_frame,
        "first_live_date": oos_returns.index[0] if not oos_returns.empty else pd.NaT,
        "settings": {
            "method": method,
            "estimation_window": int(estimation_window),
            "periods_per_year": int(periods_per_year),
            "rebalance_step": rebalance_step,
            "rebalance_schedule": schedule_convention,
            "rebalance_frequency": schedule_convention,
            "risk_free_rate_annual": 0.0,
            "transaction_cost": float(transaction_cost_bps / 10000.0),
            "transaction_cost_bps": float(transaction_cost_bps),
            "requested_max_weight": _format_setting(full_config.requested_max_weight),
            "max_weight": float(full_config.max_weight),
            "resolved_max_weight": float(full_config.max_weight),
            "max_crypto_weight": full_config.max_crypto_weight,
            "crypto_tickers": list(full_config.crypto_tickers),
            "crypto_cap_applied": full_config.crypto_cap_applied,
            "winsorise_lower_quantile": float(winsorise_lower_quantile),
            "winsorise_upper_quantile": float(winsorise_upper_quantile),
            "covariance_shrinkage": float(covariance_shrinkage),
            "covariance_epsilon": float(covariance_epsilon),
            "mean_shrinkage": float(mean_shrinkage),
            "turnover_convention": "initial_cash_to_invested_equals_1; later_rebalances_half_sum_abs_drifted_weights",
            "average_rebalance_turnover_convention": "mean_of_rebalance_turnover_including_initial_cash_to_invested_turnover_of_1",
        },
    }


__all__ = [
    "METHODS",
    "OptimisationResult",
    "auto_max_weight",
    "optimise_weights",
    "oos_backtest",
    "performance_metrics",
]
