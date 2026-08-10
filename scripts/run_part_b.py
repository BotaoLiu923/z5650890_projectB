"""Rebuild the complete precomputed Part B data product from any working directory."""
from __future__ import annotations

from collections.abc import Mapping
import pathlib
import sys
import time

import numpy as np
import pandas as pd

PROJECT_ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src import etl, features, fusion, portfolios, sentiment  # noqa: E402

METHODS = ("equal_weight", "minimum_variance", "maximum_sharpe", "risk_parity")
METHOD_LABELS = {
    "equal_weight": "Equal Weight", "minimum_variance": "Minimum Variance",
    "maximum_sharpe": "Maximum Sharpe", "risk_parity": "Risk Parity",
}
FAMILY_SETTINGS = {
    "Equity": {"panel": "equity_returns", "estimation_window": 252, "rebalance_step": 21, "periods_per_year": 252},
    "Crypto": {"panel": "crypto_returns_full_calendar", "estimation_window": 365, "rebalance_step": 30, "periods_per_year": 365},
    "Combined": {"panel": "combined_returns", "estimation_window": 252, "rebalance_step": 21, "periods_per_year": 252},
}
TRANSACTION_COST_BPS = 10.0
MAX_CRYPTO_WEIGHT = 0.25
SENTIMENT_ALPHA = 0.35
SENTIMENT_MINIMUM_HISTORY = 60
SENTIMENT_SIGNAL_SCALE = 2.5
ARTIFACT_PATHS = {
    "fund_returns": PROJECT_ROOT / "results/data/fund_returns.csv",
    "fund_weights": PROJECT_ROOT / "results/data/fund_weights.csv",
    "sector_sentiment_index": PROJECT_ROOT / "results/data/sector_sentiment_index.csv",
    "performance_metrics": PROJECT_ROOT / "results/tables/performance_metrics.csv",
    "fusion_comparison": PROJECT_ROOT / "results/tables/fusion_comparison.csv",
    "current_holdings": PROJECT_ROOT / "results/tables/current_holdings.csv",
    "rebalance_audit": PROJECT_ROOT / "results/tables/rebalance_audit.csv",
    "fund_settings": PROJECT_ROOT / "results/tables/fund_settings.csv",
}
RETURN_COLUMNS = ["date", "fund", "asset_family", "method", "daily_return", "gross_daily_return", "transaction_cost", "growth_of_one", "drawdown"]
WEIGHT_COLUMNS = [
    "rebalance_date", "fund", "asset_family", "method", "ticker", "asset_type",
    "sector", "weight", "base_weight", "lagged_sentiment_signal", "signal_available",
    "tilt_multiplier", "weight_change_from_sentiment", "alpha",
]
METRIC_COLUMNS = [
    "fund", "asset_family", "method", "annualised_return", "annualised_volatility",
    "sharpe_ratio", "maximum_drawdown", "downside_deviation", "sortino_ratio",
    "var_95", "cvar_95", "positive_day_rate", "average_rebalance_turnover",
    "periods_per_year", "estimation_window", "rebalance_step", "transaction_cost_bps",
    "first_live_date", "last_live_date", "current_holdings_count",
]
EXPECTED_FUNDS = tuple(
    f"{family} {METHOD_LABELS[method]}" for family in FAMILY_SETTINGS for method in METHODS
) + ("Equity Minimum Variance + Sentiment", "Combined Minimum Variance + Sentiment")


def _fund_name(family: str, method: str) -> str:
    return f"{family} {METHOD_LABELS[method]}"


def _returns_frame(result, fund, family, method):
    daily = pd.Series(result["daily_returns"], dtype=float)
    gross = pd.Series(result["gross_daily_returns"], dtype=float).reindex(daily.index)
    costs = pd.Series(result["transaction_costs"], dtype=float).reindex(daily.index)
    growth = (1.0 + daily).cumprod()
    drawdown = portfolios._drawdown_from_growth(growth)
    return pd.DataFrame({
        "date": daily.index, "fund": fund, "asset_family": family, "method": method,
        "daily_return": daily.to_numpy(), "gross_daily_return": gross.to_numpy(),
        "transaction_cost": costs.to_numpy(), "growth_of_one": growth.to_numpy(),
        "drawdown": drawdown.to_numpy(),
    })[RETURN_COLUMNS]


def _baseline_weights_frame(result, fund, family, method, ticker_sectors, crypto_tickers):
    wide = pd.DataFrame(result["target_weights"]).copy()
    wide.index.name, wide.columns.name = "rebalance_date", "ticker"
    out = wide.stack().rename("weight").reset_index()
    out["fund"], out["asset_family"], out["method"] = fund, family, method
    out["ticker"] = out["ticker"].astype(str)
    out["asset_type"] = np.where(out["ticker"].isin(crypto_tickers), "Crypto", "Equity")
    out["sector"] = out["ticker"].map(ticker_sectors)
    out["base_weight"], out["lagged_sentiment_signal"] = out["weight"], np.nan
    out["signal_available"], out["tilt_multiplier"] = False, 1.0
    out["weight_change_from_sentiment"], out["alpha"] = 0.0, np.nan
    return out[WEIGHT_COLUMNS]


def _enhanced_weights_frame(audit, fund, family, method, crypto_tickers):
    out = audit.copy()
    out["fund"], out["asset_family"], out["method"] = fund, family, method
    out["asset_type"] = np.where(out["ticker"].isin(crypto_tickers), "Crypto", "Equity")
    out.loc[out["asset_type"].eq("Crypto"), "sector"] = pd.NA
    return out[WEIGHT_COLUMNS]


def _metric_row(result, fund, family, method, settings):
    daily = pd.Series(result["daily_returns"], dtype=float)
    calculated = portfolios.performance_metrics(daily, int(settings["periods_per_year"]))
    latest = pd.DataFrame(result["target_weights"]).iloc[-1]
    return {
        "fund": fund, "asset_family": family, "method": method,
        "annualised_return": calculated["annualised_return"],
        "annualised_volatility": calculated["annualised_volatility"],
        "sharpe_ratio": calculated["sharpe_ratio"],
        "maximum_drawdown": calculated["max_drawdown"],
        "downside_deviation": calculated["annualised_downside_deviation"],
        "sortino_ratio": calculated["sortino_ratio"],
        "var_95": calculated["daily_var_95"], "cvar_95": calculated["daily_cvar_95"],
        "positive_day_rate": calculated["positive_day_rate"],
        "average_rebalance_turnover": float(pd.Series(result["turnover"], dtype=float).mean()),
        "periods_per_year": int(settings["periods_per_year"]),
        "estimation_window": int(settings["estimation_window"]),
        "rebalance_step": int(settings["rebalance_step"]),
        "transaction_cost_bps": float(settings["transaction_cost_bps"]),
        "first_live_date": daily.index.min(), "last_live_date": daily.index.max(),
        "current_holdings_count": int(latest.gt(1e-12).sum()),
    }


def _settings_row(result, fund, family, method, enhanced):
    settings = dict(result["settings"])
    return {
        "fund": fund, "asset_family": family, "method": method,
        "periods_per_year": settings["periods_per_year"],
        "estimation_window": settings.get("estimation_window", FAMILY_SETTINGS[family]["estimation_window"]),
        "rebalance_step": settings.get("rebalance_step", FAMILY_SETTINGS[family]["rebalance_step"]),
        "transaction_cost_bps": settings["transaction_cost_bps"],
        "requested_max_weight": settings.get("requested_max_weight", "auto"),
        "resolved_max_weight": settings.get("resolved_max_weight", portfolios.auto_max_weight(len(result["target_weights"].columns))),
        "max_crypto_weight": settings.get("max_crypto_weight"),
        "alpha": SENTIMENT_ALPHA if enhanced else np.nan,
        "sentiment_minimum_history": SENTIMENT_MINIMUM_HISTORY if enhanced else np.nan,
        "sentiment_signal_scale": SENTIMENT_SIGNAL_SCALE if enhanced else np.nan,
        "enhanced": bool(enhanced),
    }


def _with_baseline_settings(enhanced, baseline):
    result = dict(enhanced)
    result["settings"] = dict(baseline["settings"])
    return result


def build_artifacts():
    """Build all eight public Part B artifacts entirely in memory."""
    print("[1/5] Loading and cleaning course data through src.data_access ...")
    equities = etl.load_clean_equities()
    crypto = etl.load_clean_crypto()
    news = etl.load_clean_news()
    print("[2/5] Building calendar-correct return panels and sentiment index ...")
    panels = features.build_return_panels(equities, crypto)
    equity_calendar = panels["equity_returns"].index
    headline_panel = features.assemble_headline_panel(news, equity_calendar)
    headline_scores = sentiment.score_headlines(headline_panel)
    sector_index = sentiment.sector_sentiment_index(
        headline_scores, equity_calendar, minimum_history=SENTIMENT_MINIMUM_HISTORY,
        signal_scale=SENTIMENT_SIGNAL_SCALE,
    )
    ticker_sectors = (
        equities[["ticker", "sector"]].drop_duplicates()
        .set_index("ticker")["sector"].astype(str).to_dict()
    )
    crypto_tickers = set(map(str, panels["crypto_returns_full_calendar"].columns))
    print("[3/5] Running 12 robust walk-forward baseline funds ...")
    baselines, returns_parts, weights_parts = {}, [], []
    metric_rows, settings_rows, audit_parts = [], [], []
    for family, config in FAMILY_SETTINGS.items():
        panel = panels[config["panel"]]
        for method in METHODS:
            fund = _fund_name(family, method)
            kwargs = {
                "method": method, "estimation_window": config["estimation_window"],
                "rebalance_step": config["rebalance_step"],
                "periods_per_year": config["periods_per_year"],
                "transaction_cost_bps": TRANSACTION_COST_BPS, "max_weight": "auto",
            }
            if family == "Combined":
                kwargs.update(crypto_tickers=sorted(crypto_tickers), max_crypto_weight=MAX_CRYPTO_WEIGHT)
            result = portfolios.oos_backtest(panel, **kwargs)
            baselines[(family, method)] = result
            returns_parts.append(_returns_frame(result, fund, family, method))
            weights_parts.append(_baseline_weights_frame(
                result, fund, family, method, ticker_sectors, crypto_tickers
            ))
            metric_rows.append(_metric_row(result, fund, family, method, result["settings"]))
            settings_rows.append(_settings_row(result, fund, family, method, False))
            audit = result["diagnostics"].copy()
            audit.insert(0, "fund", fund)
            audit.insert(1, "asset_family", family)
            audit.insert(2, "model_stage", "baseline_optimisation")
            audit_parts.append(audit)

    print("[4/5] Applying look-ahead-safe sentiment fusion to two baselines ...")
    comparison_parts = []
    for family in ("Equity", "Combined"):
        baseline = baselines[(family, "minimum_variance")]
        enhanced_fund = f"{family} Minimum Variance + Sentiment"
        fused = fusion.evaluate_sentiment_fusion(
            panels[FAMILY_SETTINGS[family]["panel"]], baseline, sector_index,
            ticker_sectors=ticker_sectors,
            crypto_tickers=sorted(crypto_tickers) if family == "Combined" else (),
            alpha=SENTIMENT_ALPHA, max_weight="auto",
            transaction_cost_bps=TRANSACTION_COST_BPS, fund=enhanced_fund,
            method="minimum_variance_sentiment",
        )
        enhanced = _with_baseline_settings(fused["enhanced"], baseline)
        enhanced_method = "minimum_variance_sentiment"
        returns_parts.append(_returns_frame(enhanced, enhanced_fund, family, enhanced_method))
        weights_parts.append(_enhanced_weights_frame(
            fused["audit_weights"], enhanced_fund, family, enhanced_method, crypto_tickers
        ))
        metric_rows.append(_metric_row(
            enhanced, enhanced_fund, family, enhanced_method, enhanced["settings"]
        ))
        settings_rows.append(_settings_row(
            enhanced, enhanced_fund, family, enhanced_method, True
        ))
        comparison = fused["comparison"].rename_axis("comparison_type").reset_index()
        comparison.insert(0, "asset_family", family)
        comparison.insert(1, "baseline_fund", _fund_name(family, "minimum_variance"))
        comparison.insert(2, "enhanced_fund", enhanced_fund)
        comparison_parts.append(comparison)

        enhanced_audit = baseline["diagnostics"].copy()
        enhanced_audit.insert(0, "fund", enhanced_fund)
        enhanced_audit.insert(1, "asset_family", family)
        enhanced_audit.insert(2, "model_stage", "sentiment_tilt_from_baseline")
        enhanced_audit["turnover"] = enhanced["turnover"].reindex(
            enhanced_audit["rebalance_date"]
        ).to_numpy()
        enhanced_audit["transaction_cost"] = enhanced_audit["turnover"] * TRANSACTION_COST_BPS / 10000.0
        grouped_audit = fused["audit_weights"].groupby("rebalance_date")["weight"]
        enhanced_audit["weight_sum"] = grouped_audit.sum().to_numpy()
        enhanced_audit["minimum_target_weight"] = grouped_audit.min().to_numpy()
        enhanced_audit["maximum_target_weight"] = grouped_audit.max().to_numpy()
        audit_parts.append(enhanced_audit)

    fund_returns = pd.concat(returns_parts, ignore_index=True).sort_values(
        ["fund", "date"], kind="mergesort"
    ).reset_index(drop=True)
    fund_weights = pd.concat(weights_parts, ignore_index=True).sort_values(
        ["fund", "rebalance_date", "ticker"], kind="mergesort"
    ).reset_index(drop=True)
    performance_metrics = pd.DataFrame(metric_rows)[METRIC_COLUMNS].sort_values(
        "fund", kind="mergesort"
    ).reset_index(drop=True)
    fund_settings = pd.DataFrame(settings_rows).sort_values(
        "fund", kind="mergesort"
    ).reset_index(drop=True)
    current_dates = fund_weights.groupby("fund")["rebalance_date"].transform("max")
    current_holdings = fund_weights.loc[
        fund_weights["rebalance_date"].eq(current_dates) & fund_weights["weight"].gt(1e-12)
    ].reset_index(drop=True)
    artifacts = {
        "fund_returns": fund_returns,
        "fund_weights": fund_weights,
        "sector_sentiment_index": sector_index.sort_values(
            ["trading_date", "sector"], kind="mergesort"
        ).reset_index(drop=True),
        "performance_metrics": performance_metrics,
        "fusion_comparison": pd.concat(comparison_parts, ignore_index=True).sort_values(
            ["asset_family", "comparison_type"], kind="mergesort"
        ).reset_index(drop=True),
        "current_holdings": current_holdings,
        "rebalance_audit": pd.concat(audit_parts, ignore_index=True, sort=False).sort_values(
            ["fund", "rebalance_date"], kind="mergesort"
        ).reset_index(drop=True),
        "fund_settings": fund_settings,
    }
    print("[5/5] Validating all DataFrames before writing ...")
    validate_artifacts(artifacts)
    return artifacts


def _require_columns(frame, required, name):
    missing = set(required).difference(frame.columns)
    if missing:
        raise ValueError(f"{name} is missing required columns: {sorted(missing)}")


def _assert_finite(frame, columns, name):
    values = frame[columns].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=float)
    if not np.isfinite(values).all():
        raise ValueError(f"{name} contains missing or non-finite required numeric values")


def validate_artifacts(artifacts: Mapping[str, pd.DataFrame]):
    """Validate complete in-memory or reloaded pipeline artifacts."""
    missing = set(ARTIFACT_PATHS).difference(artifacts)
    if missing:
        raise ValueError(f"missing pipeline artifacts: {sorted(missing)}")
    for name, frame in artifacts.items():
        if not isinstance(frame, pd.DataFrame) or frame.empty:
            raise ValueError(f"{name} must be a non-empty DataFrame")
    returns = artifacts["fund_returns"].copy()
    weights = artifacts["fund_weights"].copy()
    sectors = artifacts["sector_sentiment_index"].copy()
    metrics = artifacts["performance_metrics"].copy()
    settings = artifacts["fund_settings"].copy()
    _require_columns(returns, RETURN_COLUMNS, "fund_returns")
    _require_columns(weights, WEIGHT_COLUMNS, "fund_weights")
    _require_columns(sectors, sentiment.SECTOR_INDEX_COLUMNS, "sector_sentiment_index")
    _require_columns(metrics, METRIC_COLUMNS, "performance_metrics")
    for name, frame in (("fund_returns", returns), ("fund_weights", weights),
                        ("performance_metrics", metrics), ("fund_settings", settings)):
        if set(frame["fund"]) != set(EXPECTED_FUNDS):
            raise ValueError(f"{name} fund universe does not match the 14 expected funds")
    if returns.duplicated(["fund", "date"]).any():
        raise ValueError("fund_returns contains duplicate fund-date keys")
    if weights.duplicated(["fund", "rebalance_date", "ticker"]).any():
        raise ValueError("fund_weights contains duplicate primary keys")
    if sectors.duplicated(["trading_date", "sector"]).any():
        raise ValueError("sector_sentiment_index contains duplicate primary keys")
    if metrics["fund"].duplicated().any() or settings["fund"].duplicated().any():
        raise ValueError("metrics and settings require one row per fund")
    _assert_finite(returns, ["daily_return", "gross_daily_return", "transaction_cost", "growth_of_one", "drawdown"], "fund_returns")
    _assert_finite(weights, ["weight", "base_weight", "tilt_multiplier", "weight_change_from_sentiment"], "fund_weights")
    metric_numeric = [
        "annualised_return", "annualised_volatility", "sharpe_ratio",
        "maximum_drawdown", "downside_deviation", "sortino_ratio", "var_95",
        "cvar_95", "positive_day_rate", "average_rebalance_turnover",
        "periods_per_year", "estimation_window", "rebalance_step",
        "transaction_cost_bps", "current_holdings_count",
    ]
    _assert_finite(metrics, metric_numeric, "performance_metrics")
    if (weights["weight"] < -1e-10).any():
        raise ValueError("fund_weights contains short positions")
    weight_sums = weights.groupby(["fund", "rebalance_date"])["weight"].sum()
    if not np.allclose(weight_sums, 1.0, atol=1e-8):
        raise ValueError("target weights do not sum to one")
    caps = settings.set_index("fund")["resolved_max_weight"].astype(float)
    if (weights["weight"] > weights["fund"].map(caps) + 1e-8).any():
        raise ValueError("saved target weights exceed single-asset caps")

    combined_crypto = weights.loc[
        weights["asset_family"].eq("Combined") & weights["asset_type"].eq("Crypto")
    ].groupby(["fund", "rebalance_date"])["weight"].sum()
    if combined_crypto.empty or combined_crypto.max() > MAX_CRYPTO_WEIGHT + 1e-8:
        raise ValueError("Combined crypto sleeve exceeds 0.25")
    crypto = weights.loc[weights["asset_type"].eq("Crypto")]
    baseline_crypto = crypto.loc[
        crypto["fund"].eq("Combined Minimum Variance"),
        ["rebalance_date", "ticker", "weight"],
    ]
    enhanced_crypto = crypto.loc[
        crypto["fund"].eq("Combined Minimum Variance + Sentiment"),
        ["rebalance_date", "ticker", "weight"],
    ]
    matched = baseline_crypto.merge(
        enhanced_crypto, on=["rebalance_date", "ticker"],
        suffixes=("_baseline", "_enhanced"), validate="one_to_one",
    )
    if len(matched) != len(baseline_crypto) or not np.array_equal(
        matched["weight_baseline"].to_numpy(), matched["weight_enhanced"].to_numpy()
    ):
        raise ValueError("enhanced Combined crypto targets do not exactly match baseline")

    metric_lookup = metrics.set_index("fund")
    metric_map = {
        "annualised_return": "annualised_return",
        "annualised_volatility": "annualised_volatility",
        "sharpe_ratio": "sharpe_ratio", "maximum_drawdown": "max_drawdown",
        "downside_deviation": "annualised_downside_deviation",
        "sortino_ratio": "sortino_ratio", "var_95": "daily_var_95",
        "cvar_95": "daily_cvar_95", "positive_day_rate": "positive_day_rate",
    }
    for fund, group in returns.groupby("fund", sort=False):
        ordered = group.sort_values("date", kind="mergesort")
        growth = (1.0 + ordered["daily_return"]).cumprod()
        running_peak = growth.cummax().clip(lower=1.0)
        drawdown = growth / running_peak - 1.0
        if not np.allclose(ordered["growth_of_one"], growth, rtol=1e-10, atol=1e-12):
            raise ValueError(f"saved growth does not recompute for {fund}")
        if not np.allclose(ordered["drawdown"], drawdown, rtol=1e-10, atol=1e-12):
            raise ValueError(f"saved drawdown does not recompute for {fund}")
        if not np.allclose(ordered["daily_return"], ordered["gross_daily_return"] - ordered["transaction_cost"], rtol=1e-10, atol=1e-12):
            raise ValueError(f"net returns do not equal gross less costs for {fund}")
        row = metric_lookup.loc[fund]
        calculated = portfolios.performance_metrics(ordered["daily_return"], int(row["periods_per_year"]))
        for saved_column, source_key in metric_map.items():
            if not np.isclose(row[saved_column], calculated[source_key], rtol=1e-9, atol=1e-11):
                raise ValueError(f"metric {saved_column} does not recompute for {fund}")

    expected_periods = {"Equity": 252, "Combined": 252, "Crypto": 365}
    expected_steps = {"Equity": 21, "Combined": 21, "Crypto": 30}
    if not metrics.apply(lambda row: row["periods_per_year"] == expected_periods[row["asset_family"]], axis=1).all():
        raise ValueError("incorrect periods_per_year by asset family")
    if not metrics.apply(lambda row: row["rebalance_step"] == expected_steps[row["asset_family"]], axis=1).all():
        raise ValueError("incorrect rebalance_step by asset family")
    if not np.allclose(metrics["transaction_cost_bps"], TRANSACTION_COST_BPS, atol=0):
        raise ValueError("all funds must use exactly 10 bps transaction costs")
    if sectors["sector"].nunique() != 10:
        raise ValueError("sector sentiment must contain exactly ten sectors")
    expected_sort = sectors.sort_values(["trading_date", "sector"], kind="mergesort").reset_index(drop=True)
    if not expected_sort.equals(sectors.reset_index(drop=True)):
        raise ValueError("sector sentiment is not deterministically sorted")
    if not sectors["signal_available"].astype(bool).equals(sectors["lagged_sentiment_signal"].notna()):
        raise ValueError("sentiment availability disagrees with lagged signal")
    forbidden = {"title", "headline_date", "open", "high", "low", "close", "adjClose", "volume", "url", "publisher"}
    for name, frame in artifacts.items():
        leaked = forbidden.intersection(frame.columns)
        if leaked:
            raise ValueError(f"{name} contains prohibited raw columns: {sorted(leaked)}")
    return {
        "fund_count": len(set(returns["fund"])),
        "weight_sum_max_error": float((weight_sums - 1.0).abs().max()),
        "maximum_saved_weight": float(weights["weight"].max()),
        "combined_crypto_sleeve_max": float(combined_crypto.max()),
        "first_oos_date": returns["date"].min(), "last_oos_date": returns["date"].max(),
    }


def load_saved_artifacts(project_root: pathlib.Path = PROJECT_ROOT):
    """Load the eight named CSVs and parse all public date columns."""
    root, frames = pathlib.Path(project_root), {}
    date_columns = (
        "date", "rebalance_date", "trading_date", "first_live_date", "last_live_date",
        "training_start", "training_end", "holding_end", "estimation_start", "estimation_end",
    )
    for name, default_path in ARTIFACT_PATHS.items():
        path = root / default_path.relative_to(PROJECT_ROOT)
        if not path.is_file() or path.stat().st_size == 0:
            raise ValueError(f"missing or empty pipeline artifact: {path}")
        frame = pd.read_csv(path)
        for column in date_columns:
            if column in frame:
                frame[column] = pd.to_datetime(frame[column], errors="raise")
        frames[name] = frame
    return frames


def _write_artifacts(artifacts):
    for path in ARTIFACT_PATHS.values():
        path.parent.mkdir(parents=True, exist_ok=True)
    for name, path in ARTIFACT_PATHS.items():
        artifacts[name].to_csv(path, index=False, date_format="%Y-%m-%d", lineterminator="\n")


def main():
    started = time.perf_counter()
    artifacts = build_artifacts()
    diagnostics = validate_artifacts(artifacts)
    _write_artifacts(artifacts)
    from scripts import generate_figures

    figure_paths = generate_figures.generate_all_figures(PROJECT_ROOT)
    elapsed = time.perf_counter() - started
    print("Build complete.")
    print(f"Runtime: {elapsed:.3f} seconds")
    print(f"Funds: {diagnostics['fund_count']}")
    print(f"OOS dates: {diagnostics['first_oos_date']:%Y-%m-%d} to {diagnostics['last_oos_date']:%Y-%m-%d}")
    for name, path in ARTIFACT_PATHS.items():
        print(f"{path.relative_to(PROJECT_ROOT)}: {len(artifacts[name]):,} rows")
    for path in figure_paths:
        print(f"{path.relative_to(PROJECT_ROOT)}: generated")


if __name__ == "__main__":
    main()
