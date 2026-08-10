"""Generate the seven report-ready Part B figures from validated CSV artifacts only."""
from __future__ import annotations

from collections.abc import Mapping
import pathlib

import matplotlib

matplotlib.use("Agg")

import matplotlib.dates as mdates  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402
from matplotlib.ticker import PercentFormatter  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402


PROJECT_ROOT = pathlib.Path(__file__).resolve().parent.parent
INPUT_PATHS = {
    "fund_returns": pathlib.Path("results/data/fund_returns.csv"),
    "fund_weights": pathlib.Path("results/data/fund_weights.csv"),
    "sector_sentiment_index": pathlib.Path("results/data/sector_sentiment_index.csv"),
    "performance_metrics": pathlib.Path("results/tables/performance_metrics.csv"),
    "fusion_comparison": pathlib.Path("results/tables/fusion_comparison.csv"),
    "current_holdings": pathlib.Path("results/tables/current_holdings.csv"),
    "fund_settings": pathlib.Path("results/tables/fund_settings.csv"),
}
OUTPUT_FILENAMES = (
    "growth_of_one_comparison.png",
    "drawdown_comparison.png",
    "portfolio_weights_over_time.png",
    "sharpe_by_fund.png",
    "sector_sentiment_timeseries.png",
    "fusion_before_after.png",
    "risk_return_map.png",
)

COLORS = {
    "Equity": "#173F5F", "Crypto": "#F4A261", "Combined": "#2A9D8F",
    "Sentiment": "#E76F51", "Neutral": "#64748B", "Grid": "#D7DEE7",
}
METHOD_LABELS = {
    "equal_weight": "Equal Weight",
    "minimum_variance": "Minimum Variance",
    "maximum_sharpe": "Maximum Sharpe",
    "risk_parity": "Risk Parity",
    "minimum_variance_sentiment": "Minimum Variance + Sentiment",
}
BASELINE_METHODS = tuple(k for k in METHOD_LABELS if k != "minimum_variance_sentiment")
METHOD_LINESTYLES = {
    "equal_weight": "-", "minimum_variance": "--",
    "maximum_sharpe": "-.", "risk_parity": ":",
}
METHOD_MARKERS = {
    "equal_weight": "o", "minimum_variance": "s", "maximum_sharpe": "^",
    "risk_parity": "D", "minimum_variance_sentiment": "P",
}
SHARPE_AXIS_LABEL = "Sharpe ratio (annualised arithmetic mean / annualised volatility; rf = 0%)"
RISK_RETURN_MARKER_SIZE = 120.0
RISK_RETURN_SOURCE_NOTE = (
    "Source: performance_metrics.csv. Results are measured OOS outcomes, not forecasts. "
    "Crypto uses 365-observation annualisation; Equity and Combined use 252-observation annualisation. "
    "Sentiment arrows show movement from the corresponding Minimum Variance baseline."
)
REQUIRED_COLUMNS = {
    "fund_returns": {"date", "fund", "asset_family", "method", "growth_of_one", "drawdown"},
    "fund_weights": {"rebalance_date", "fund", "asset_family", "method", "ticker", "asset_type", "weight"},
    "sector_sentiment_index": {
        "trading_date", "sector", "sentiment_score", "ticker_count",
        "covered_ticker_count", "headline_count", "coverage_ratio",
    },
    "performance_metrics": {
        "fund", "asset_family", "method", "annualised_return",
        "annualised_volatility", "sharpe_ratio", "maximum_drawdown",
        "first_live_date", "last_live_date",
    },
    "fusion_comparison": {
        "asset_family", "baseline_fund", "enhanced_fund", "comparison_type",
        "annualised_return", "annualised_volatility", "sharpe_ratio", "maximum_drawdown",
    },
    "current_holdings": {"rebalance_date", "fund", "ticker", "weight"},
    "fund_settings": {
        "fund", "asset_family", "method", "transaction_cost_bps", "alpha",
        "sentiment_minimum_history", "enhanced",
    },
}


def _set_style() -> None:
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 10,
        "axes.titlesize": 12, "axes.titleweight": "bold", "axes.labelsize": 10,
        "axes.edgecolor": COLORS["Neutral"], "axes.linewidth": 0.8,
        "axes.facecolor": "white", "figure.facecolor": "white",
        "grid.color": COLORS["Grid"], "grid.linewidth": 0.65, "grid.alpha": 0.65,
        "legend.frameon": False, "savefig.facecolor": "white",
    })


def load_figure_data(project_root: pathlib.Path = PROJECT_ROOT) -> dict[str, pd.DataFrame]:
    """Read only the seven validated, precomputed public CSV inputs."""
    root = pathlib.Path(project_root)
    frames: dict[str, pd.DataFrame] = {}
    for name, relative_path in INPUT_PATHS.items():
        path = root / relative_path
        if not path.is_file() or path.stat().st_size == 0:
            raise ValueError(f"missing or empty precomputed figure input: {path}")
        frames[name] = pd.read_csv(path)
    date_columns = {
        "fund_returns": ("date",), "fund_weights": ("rebalance_date",),
        "sector_sentiment_index": ("trading_date",),
        "performance_metrics": ("first_live_date", "last_live_date"),
        "current_holdings": ("rebalance_date",),
    }
    for name, columns in date_columns.items():
        for column in columns:
            if column in frames[name]:
                frames[name][column] = pd.to_datetime(frames[name][column], errors="raise")
    validate_figure_data(frames)
    return frames


def _require_columns(frame: pd.DataFrame, required: set[str], name: str) -> None:
    missing = sorted(required.difference(frame.columns))
    if missing:
        raise ValueError(f"{name} is missing required columns: {missing}")


def _require_finite(frame: pd.DataFrame, columns: list[str], name: str) -> None:
    values = frame[columns].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=float)
    if not np.isfinite(values).all():
        raise ValueError(f"{name} contains missing or non-finite plotted values in {columns}")


def fusion_date_pairs(frames: Mapping[str, pd.DataFrame]) -> dict[str, pd.DataFrame]:
    """Return aligned baseline/enhanced observations, rejecting unequal date sets."""
    returns, comparisons = frames["fund_returns"], frames["fusion_comparison"]
    output: dict[str, pd.DataFrame] = {}
    for family in ("Equity", "Combined"):
        row = comparisons.loc[
            comparisons["asset_family"].eq(family)
            & comparisons["comparison_type"].eq("baseline")
        ]
        if len(row) != 1:
            raise ValueError(f"fusion_comparison requires one baseline row for {family}")
        baseline_fund, enhanced_fund = row.iloc[0][["baseline_fund", "enhanced_fund"]]
        columns = ["date", "growth_of_one", "drawdown"]
        baseline = returns.loc[returns["fund"].eq(baseline_fund), columns].sort_values("date")
        enhanced = returns.loc[returns["fund"].eq(enhanced_fund), columns].sort_values("date")
        if not baseline["date"].reset_index(drop=True).equals(enhanced["date"].reset_index(drop=True)):
            raise ValueError(f"Fusion baseline and enhanced funds must use identical dates for {family}")
        output[family] = baseline.merge(
            enhanced, on="date", how="inner", validate="one_to_one",
            suffixes=("_baseline", "_enhanced"),
        )
    return output


def derive_crypto_sleeve(weights: pd.DataFrame) -> pd.DataFrame:
    """Sum observed Crypto target weights for each Combined baseline rebalance."""
    _require_columns(weights, REQUIRED_COLUMNS["fund_weights"], "fund_weights")
    selected = weights.loc[
        weights["asset_family"].eq("Combined")
        & weights["method"].isin(BASELINE_METHODS)
        & weights["asset_type"].eq("Crypto")
    ]
    sleeve = (
        selected.groupby(["rebalance_date", "fund", "method"], as_index=False, sort=True)["weight"]
        .sum().rename(columns={"weight": "crypto_sleeve_weight"})
    )
    _require_finite(sleeve, ["crypto_sleeve_weight"], "derived crypto sleeve")
    if sleeve.empty or sleeve["fund"].nunique() != 4:
        raise ValueError("crypto sleeve derivation requires four Combined baseline funds")
    return sleeve


def risk_return_coordinates(metrics: pd.DataFrame) -> pd.DataFrame:
    """Return exact measured coordinates and the absolute drawdown size driver."""
    _require_columns(metrics, REQUIRED_COLUMNS["performance_metrics"], "performance_metrics")
    result = metrics[[
        "fund", "asset_family", "method", "annualised_volatility",
        "annualised_return", "maximum_drawdown", "sharpe_ratio",
    ]].copy()
    result["volatility_pct"] = result["annualised_volatility"] * 100.0
    result["return_pct"] = result["annualised_return"] * 100.0
    result["drawdown_magnitude"] = result["maximum_drawdown"].abs()
    _require_finite(result, ["volatility_pct", "return_pct", "drawdown_magnitude"], "risk-return map")
    return result


def sharpe_ranking(metrics: pd.DataFrame) -> pd.DataFrame:
    """Return all metric rows ordered by the reported Sharpe ratio without recalculation."""
    _require_columns(metrics, REQUIRED_COLUMNS["performance_metrics"], "performance_metrics")
    _require_finite(metrics, ["sharpe_ratio"], "performance_metrics")
    return metrics.sort_values("sharpe_ratio", ascending=True, kind="mergesort").reset_index(drop=True)


def sentiment_comparison_pairs(metrics: pd.DataFrame) -> pd.DataFrame:
    """Derive the two valid Minimum Variance baseline-to-sentiment map pairs."""
    coordinates = risk_return_coordinates(metrics)
    families = ("Equity", "Combined")
    pair_columns = [
        "asset_family", "fund", "method", "volatility_pct", "return_pct",
        "drawdown_magnitude", "sharpe_ratio",
    ]
    baseline = coordinates.loc[
        coordinates["asset_family"].isin(families)
        & coordinates["method"].eq("minimum_variance"),
        pair_columns,
    ].copy()
    enhanced = coordinates.loc[
        coordinates["asset_family"].isin(families)
        & coordinates["method"].eq("minimum_variance_sentiment"),
        pair_columns,
    ].copy()
    if len(baseline) != 2 or len(enhanced) != 2:
        raise ValueError("risk-return detail requires exactly two baseline and two enhanced sentiment funds")
    pairs = baseline.merge(
        enhanced, on="asset_family", how="inner", validate="one_to_one",
        suffixes=("_baseline", "_enhanced"),
    )
    if set(pairs["asset_family"]) != set(families) or len(pairs) != 2:
        raise ValueError("risk-return detail requires exactly the Equity and Combined sentiment pairs")
    order = pd.Categorical(pairs["asset_family"], categories=families, ordered=True)
    return pairs.assign(_family_order=order).sort_values("_family_order").drop(columns="_family_order").reset_index(drop=True)


def risk_return_panel_data(metrics: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Partition the 14 measured risk-return rows into their three family panels."""
    coordinates = risk_return_coordinates(metrics)
    if len(coordinates) != 14 or coordinates["fund"].duplicated().any():
        raise ValueError("risk-return panels require exactly 14 unique funds")
    expected_methods = {
        "Equity": {*BASELINE_METHODS, "minimum_variance_sentiment"},
        "Crypto": set(BASELINE_METHODS),
        "Combined": {*BASELINE_METHODS, "minimum_variance_sentiment"},
    }
    panels: dict[str, pd.DataFrame] = {}
    for family in ("Equity", "Crypto", "Combined"):
        panel = coordinates.loc[coordinates["asset_family"].eq(family)].copy()
        if set(panel["method"]) != expected_methods[family] or panel["method"].duplicated().any():
            raise ValueError(f"risk-return {family} panel has an incorrect method universe")
        panels[family] = panel.sort_values("method", kind="mergesort").reset_index(drop=True)
    if sum(len(panel) for panel in panels.values()) != 14:
        raise ValueError("risk-return panel partition does not contain exactly 14 rows")
    return panels


def validate_figure_data(frames: Mapping[str, pd.DataFrame]) -> dict[str, int]:
    missing_inputs = sorted(set(INPUT_PATHS).difference(frames))
    if missing_inputs:
        raise ValueError(f"missing precomputed figure inputs: {missing_inputs}")
    for name, required in REQUIRED_COLUMNS.items():
        frame = frames[name]
        if not isinstance(frame, pd.DataFrame) or frame.empty:
            raise ValueError(f"{name} must be a non-empty DataFrame")
        _require_columns(frame, required, name)
    returns, weights = frames["fund_returns"], frames["fund_weights"]
    sectors, metrics = frames["sector_sentiment_index"], frames["performance_metrics"]
    settings, holdings = frames["fund_settings"], frames["current_holdings"]
    fusion = frames["fusion_comparison"]
    duplicate_specs = (
        (returns, ["fund", "date"], "fund_returns contains duplicate fund-date keys"),
        (weights, ["fund", "rebalance_date", "ticker"], "fund_weights contains duplicate fund-rebalance-ticker keys"),
        (sectors, ["trading_date", "sector"], "sector_sentiment_index contains duplicate sector-date keys"),
        (metrics, ["fund"], "performance_metrics contains duplicate fund metric keys"),
        (settings, ["fund"], "fund_settings contains duplicate fund keys"),
        (holdings, ["fund", "rebalance_date", "ticker"], "current_holdings contains duplicate fund-rebalance-ticker keys"),
        (fusion, ["asset_family", "comparison_type"], "fusion_comparison contains duplicate family-comparison keys"),
    )
    for frame, keys, message in duplicate_specs:
        if frame.duplicated(keys).any():
            raise ValueError(message)
    fund_sets = [set(frame["fund"]) for frame in (returns, weights, metrics, settings, holdings)]
    if any(len(funds) != 14 for funds in fund_sets) or any(funds != fund_sets[0] for funds in fund_sets[1:]):
        raise ValueError("figure inputs must contain the same exactly 14 funds")
    if sectors["sector"].nunique() != 10:
        raise ValueError("sector_sentiment_index must contain exactly ten sectors")
    if set(metrics["asset_family"]) != {"Equity", "Crypto", "Combined"}:
        raise ValueError("performance_metrics must contain Equity, Crypto and Combined funds")
    _require_finite(returns, ["growth_of_one", "drawdown"], "fund_returns")
    _require_finite(weights, ["weight"], "fund_weights")
    _require_finite(sectors, ["sentiment_score", "ticker_count", "covered_ticker_count", "headline_count", "coverage_ratio"], "sector_sentiment_index")
    _require_finite(metrics, ["annualised_return", "annualised_volatility", "sharpe_ratio", "maximum_drawdown"], "performance_metrics")
    _require_finite(fusion, ["annualised_return", "annualised_volatility", "sharpe_ratio", "maximum_drawdown"], "fusion_comparison")
    _require_finite(holdings, ["weight"], "current_holdings")
    _require_finite(settings, ["transaction_cost_bps"], "fund_settings")
    derive_crypto_sleeve(weights)
    risk_return_coordinates(metrics)
    sentiment_comparison_pairs(metrics)
    risk_return_panel_data(metrics)
    fusion_date_pairs(frames)
    return {"fund_count": 14, "sector_count": 10}


def _decorate_axis(ax: plt.Axes, *, grid_axis: str = "y") -> None:
    ax.grid(True, axis=grid_axis)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)


def _header(fig: plt.Figure, title: str, subtitle: str) -> None:
    fig.suptitle(title, x=0.07, y=0.985, ha="left", fontsize=18, fontweight="bold", color=COLORS["Equity"])
    fig.text(0.07, 0.953, subtitle, ha="left", va="top", fontsize=10.5, color=COLORS["Neutral"])


def _source_note(fig: plt.Figure, text: str) -> None:
    fig.text(0.07, 0.018, text, ha="left", va="bottom", fontsize=8.5, color=COLORS["Neutral"])


def _save(fig: plt.Figure, path: pathlib.Path) -> None:
    fig.savefig(path, dpi=200, bbox_inches="tight", facecolor="white", metadata={"Software": "Matplotlib"})
    plt.close(fig)


def plot_growth_of_one(frames: Mapping[str, pd.DataFrame], output_path: pathlib.Path) -> None:
    data = frames["fund_returns"]
    fig, axes = plt.subplots(1, 3, figsize=(16, 7))
    _header(fig, "How $1 grew across systematic fund designs", "Four baseline methods compared within each asset family; panel scales preserve readable family-level variation.")
    for ax, family in zip(axes, ("Equity", "Crypto", "Combined")):
        family_data = data.loc[data["asset_family"].eq(family) & data["method"].isin(BASELINE_METHODS)]
        for method in BASELINE_METHODS:
            group = family_data.loc[family_data["method"].eq(method)].sort_values("date")
            ax.plot(group["date"], group["growth_of_one"], color=COLORS[family], linewidth=1.9,
                    linestyle=METHOD_LINESTYLES[method], label=METHOD_LABELS[method])
        first, last = family_data["date"].min(), family_data["date"].max()
        ax.set_title(f"{family}\nOOS {first:%Y-%m-%d} to {last:%Y-%m-%d}", color=COLORS[family])
        ax.set_xlabel("Date")
        ax.set_ylabel("Growth of $1")
        ax.axhline(1.0, color=COLORS["Neutral"], linewidth=0.8, alpha=0.65)
        ax.xaxis.set_major_locator(mdates.YearLocator())
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
        _decorate_axis(ax)
    axes[-1].legend(loc="best", fontsize=9)
    _source_note(fig, "Source: fund_returns.csv. Net OOS returns after 10 bps transaction costs at each rebalance; sentiment-enhanced funds excluded.")
    fig.tight_layout(rect=(0.05, 0.07, 0.98, 0.90), w_pad=2.1)
    _save(fig, output_path)


def plot_drawdown(frames: Mapping[str, pd.DataFrame], output_path: pathlib.Path) -> None:
    data = frames["fund_returns"]
    selected = data.loc[data["asset_family"].eq("Combined") & data["method"].isin((*BASELINE_METHODS, "minimum_variance_sentiment"))]
    fig, ax = plt.subplots(figsize=(14, 7.5))
    _header(fig, "Combined funds: depth and timing of losses", "Measured OOS drawdown from the initial $1 wealth peak, 2021-01-04 to 2023-12-29.")
    for method in BASELINE_METHODS:
        group = selected.loc[selected["method"].eq(method)].sort_values("date")
        ax.plot(group["date"], group["drawdown"] * 100, color=COLORS["Combined"], linewidth=1.9,
                linestyle=METHOD_LINESTYLES[method], label=METHOD_LABELS[method])
    enhanced = selected.loc[selected["method"].eq("minimum_variance_sentiment")].sort_values("date")
    ax.plot(enhanced["date"], enhanced["drawdown"] * 100, color=COLORS["Sentiment"], linewidth=2.3,
            label="Minimum Variance + Sentiment")
    worst = selected.loc[selected["drawdown"].idxmin()]
    ax.scatter(worst["date"], worst["drawdown"] * 100, color=COLORS["Combined"], s=42, zorder=5)
    ax.annotate(f"Worst observed: {worst['drawdown']:.1%}\n{worst['fund']}",
                xy=(worst["date"], worst["drawdown"] * 100), xytext=(18, 38), textcoords="offset points",
                arrowprops={"arrowstyle": "-", "color": COLORS["Neutral"]},
                bbox={"boxstyle": "round,pad=0.3", "facecolor": "white", "edgecolor": COLORS["Grid"], "alpha": 0.92},
                fontsize=9, color=COLORS["Neutral"], va="bottom")
    ax.axhline(0, color=COLORS["Neutral"], linewidth=1.0)
    ax.set_xlabel("Date")
    ax.set_ylabel("Drawdown (%)")
    ax.xaxis.set_major_locator(mdates.MonthLocator(interval=6))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b\n%Y"))
    ax.legend(loc="lower left", ncol=2, fontsize=9)
    _decorate_axis(ax)
    _source_note(fig, "Source: fund_returns.csv. Saved corrected drawdown paths are used directly; values are net of 10 bps rebalance transaction costs.")
    fig.tight_layout(rect=(0.05, 0.07, 0.98, 0.90))
    _save(fig, output_path)


def plot_portfolio_weights(frames: Mapping[str, pd.DataFrame], output_path: pathlib.Path) -> None:
    sleeve = derive_crypto_sleeve(frames["fund_weights"])
    fig, ax = plt.subplots(figsize=(14, 7.5))
    _header(fig, "Combined funds: target crypto sleeve through time", "Observed target allocations reveal how each baseline construction uses crypto; the balance is allocated to equities.")
    for method in BASELINE_METHODS:
        group = sleeve.loc[sleeve["method"].eq(method)].sort_values("rebalance_date")
        ax.plot(group["rebalance_date"], group["crypto_sleeve_weight"] * 100,
                color=COLORS["Combined"], linewidth=2,
                linestyle=METHOD_LINESTYLES[method], label=METHOD_LABELS[method])
    ax.axhline(25, color=COLORS["Neutral"], linewidth=1.5, linestyle=(0, (5, 4)), label="25% permitted sleeve cap")
    ax.set_xlabel("Rebalance date")
    ax.set_ylabel("Target crypto sleeve weight (%)")
    ax.set_ylim(bottom=0)
    ax.yaxis.set_major_formatter(PercentFormatter(xmax=100, decimals=0))
    ax.xaxis.set_major_locator(mdates.MonthLocator(interval=6))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b\n%Y"))
    ax.legend(loc="best", ncol=2, fontsize=9)
    _decorate_axis(ax)
    _source_note(fig, "Source: fund_weights.csv. Crypto sleeve = sum of Crypto target weights at each rebalance; dashed cap is a constraint, not an observed allocation.")
    fig.tight_layout(rect=(0.05, 0.07, 0.98, 0.90))
    _save(fig, output_path)


def plot_sharpe(frames: Mapping[str, pd.DataFrame], output_path: pathlib.Path) -> None:
    data = sharpe_ranking(frames["performance_metrics"])
    fig, ax = plt.subplots(figsize=(15, 9))
    _header(fig, "Risk-adjusted performance across all 14 investable funds", "OOS Sharpe ratios use a zero risk-free rate; coral hatching identifies the two sentiment-enhanced funds.")
    y = np.arange(len(data))
    bars = ax.barh(y, data["sharpe_ratio"], color=data["asset_family"].map(COLORS), edgecolor="white", linewidth=0.8)
    span = max(data["sharpe_ratio"].max() - min(0, data["sharpe_ratio"].min()), 0.2)
    for bar, row in zip(bars, data.itertuples(index=False)):
        if row.method == "minimum_variance_sentiment":
            bar.set_edgecolor(COLORS["Sentiment"])
            bar.set_linewidth(2.0)
            bar.set_hatch("///")
        value = row.sharpe_ratio
        ax.text(value + (0.015 * span if value >= 0 else -0.015 * span), bar.get_y() + bar.get_height() / 2,
                f"{value:.2f}", va="center", ha="left" if value >= 0 else "right", fontsize=9)
    ax.set_yticks(y, data["fund"])
    ax.axvline(0, color=COLORS["Neutral"], linewidth=1.0)
    ax.set_xlabel(SHARPE_AXIS_LABEL)
    ax.set_ylabel("Fund")
    handles = [Patch(facecolor=COLORS[f], label=f) for f in ("Equity", "Crypto", "Combined")]
    handles.append(Patch(facecolor="white", edgecolor=COLORS["Sentiment"], hatch="///", label="Sentiment enhanced"))
    ax.legend(handles=handles, loc="lower right", fontsize=9)
    ax.margins(x=0.10)
    _decorate_axis(ax, grid_axis="x")
    _source_note(fig, "Source: performance_metrics.csv. Measured OOS results after 10 bps rebalance transaction costs; risk-free rate assumed to be 0%.")
    fig.tight_layout(rect=(0.05, 0.06, 0.98, 0.91))
    _save(fig, output_path)


def plot_sentiment(frames: Mapping[str, pd.DataFrame], output_path: pathlib.Path) -> None:
    data = frames["sector_sentiment_index"].sort_values(["sector", "trading_date"])
    sectors = sorted(data["sector"].unique())
    fig, axes = plt.subplots(5, 2, figsize=(16, 15), sharex=True, sharey=True)
    _header(fig, "Daily headline sentiment across ten equity sectors", "Raw standalone index with a 21-equity-observation rolling mean; neutral sentiment is zero.")
    coverage_parts = []
    for ax, sector in zip(axes.flat, sectors):
        group = data.loc[data["sector"].eq(sector)].copy()
        rolling = group["sentiment_score"].rolling(21, min_periods=21).mean()
        ax.plot(group["trading_date"], group["sentiment_score"], color=COLORS["Neutral"], alpha=0.28, linewidth=0.65, label="Raw daily sentiment")
        ax.plot(group["trading_date"], rolling, color=COLORS["Sentiment"], linewidth=1.8, label="21-observation mean")
        ax.axhline(0, color=COLORS["Neutral"], linewidth=0.8, linestyle="--")
        ax.set_title(sector, loc="left", color=COLORS["Equity"])
        ax.set_ylabel("Sentiment score")
        _decorate_axis(ax)
        coverage_parts.append(group["coverage_ratio"].mean())
    for ax in axes[-1]:
        ax.set_xlabel("Date")
        ax.xaxis.set_major_locator(mdates.YearLocator())
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    axes[0, 1].legend(loc="upper right", fontsize=8)
    coverage = np.asarray(coverage_parts, dtype=float)
    _source_note(fig, f"Source: sector_sentiment_index.csv. Sample 2020-01-02 to 2023-12-29. Mean daily ticker coverage by sector: {coverage.min():.0%}-{coverage.max():.0%}. No-news ticker-days enter the index as neutral; the 21-observation mean is descriptive, while fusion uses the separately lagged historical-standardised signal.")
    fig.tight_layout(rect=(0.05, 0.055, 0.98, 0.92), h_pad=1.1, w_pad=1.2)
    _save(fig, output_path)


def _fusion_methodology(settings: pd.DataFrame) -> str:
    enhanced = settings.loc[settings["method"].eq("minimum_variance_sentiment")]
    alpha = enhanced["alpha"].dropna().unique()
    history = enhanced["sentiment_minimum_history"].dropna().unique()
    costs = enhanced["transaction_cost_bps"].dropna().unique()
    if len(alpha) != 1 or len(history) != 1 or len(costs) != 1:
        raise ValueError("enhanced fund settings must share one alpha, history and transaction cost")
    return f"alpha={alpha[0]:.2f}; {int(history[0])}-observation historical benchmark; one-equity-observation lag; {costs[0]:g} bps transaction costs"


def _fusion_outcome(comparison: pd.DataFrame) -> str:
    differences = comparison.loc[
        comparison["comparison_type"].eq("difference"),
        ["asset_family", "sharpe_ratio"],
    ].set_index("asset_family")["sharpe_ratio"]
    if set(differences.index) != {"Equity", "Combined"}:
        raise ValueError("fusion_comparison requires one difference row for Equity and Combined")
    return (
        "Measured OOS Sharpe change from sentiment: "
        f"Equity {differences['Equity']:+.3f}; Combined {differences['Combined']:+.3f}."
    )


def plot_fusion(frames: Mapping[str, pd.DataFrame], output_path: pathlib.Path) -> None:
    pairs = fusion_date_pairs(frames)
    methodology = _fusion_methodology(frames["fund_settings"])
    outcome = _fusion_outcome(frames["fusion_comparison"])
    fig, axes = plt.subplots(2, 2, figsize=(16, 10), sharex="col")
    _header(fig, "Sentiment fusion: a transparent before-and-after test", f"Minimum Variance baseline versus + Sentiment. {outcome}")
    for col, family in enumerate(("Equity", "Combined")):
        pair, family_color = pairs[family], COLORS[family]
        top, bottom = axes[0, col], axes[1, col]
        top.plot(pair["date"], pair["growth_of_one_baseline"], color=family_color, linewidth=2, label="Minimum Variance")
        top.plot(pair["date"], pair["growth_of_one_enhanced"], color=COLORS["Sentiment"], linewidth=2, label="+ Sentiment")
        top.set_title(f"{family}: Growth of $1")
        top.set_ylabel("Growth of $1")
        bottom.plot(pair["date"], pair["drawdown_baseline"] * 100, color=family_color, linewidth=2, label="Minimum Variance")
        bottom.plot(pair["date"], pair["drawdown_enhanced"] * 100, color=COLORS["Sentiment"], linewidth=2, label="+ Sentiment")
        bottom.axhline(0, color=COLORS["Neutral"], linewidth=0.8)
        bottom.set_title(f"{family}: Drawdown")
        bottom.set_ylabel("Drawdown (%)")
        bottom.set_xlabel("Date")
        bottom.xaxis.set_major_locator(mdates.YearLocator())
        bottom.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
        for ax in (top, bottom):
            _decorate_axis(ax)
        top.legend(loc="best", fontsize=9)
    _source_note(fig, f"Sources: fund_returns.csv, fusion_comparison.csv and fund_settings.csv. {methodology}. Baseline and enhanced funds use identical dates and share the same axis within each before/after panel.")
    fig.tight_layout(rect=(0.05, 0.07, 0.98, 0.91), h_pad=2.0, w_pad=2.0)
    _save(fig, output_path)


def plot_risk_return_map(frames: Mapping[str, pd.DataFrame], output_path: pathlib.Path) -> None:
    panels = risk_return_panel_data(frames["performance_metrics"])
    pairs = sentiment_comparison_pairs(frames["performance_metrics"])
    fig, axes = plt.subplots(1, 3, figsize=(17, 8.5))
    _header(
        fig, "Risk-return positioning across fund families",
        "Measured OOS outcomes; Equity and Combined share axes, while Crypto uses a separate scale.",
    )
    method_short_labels = {
        "equal_weight": "Equal Weight", "minimum_variance": "Minimum Variance",
        "maximum_sharpe": "Maximum Sharpe", "risk_parity": "Risk Parity",
        "minimum_variance_sentiment": "+ Sentiment",
    }
    label_offsets = {
        "Equity": {
            "equal_weight": (10, 14), "minimum_variance": (12, 18),
            "maximum_sharpe": (8, 18), "risk_parity": (10, 14),
            "minimum_variance_sentiment": (12, -21),
        },
        "Crypto": {
            "equal_weight": (-10, -21), "minimum_variance": (10, -19),
            "maximum_sharpe": (10, 17), "risk_parity": (-10, 18),
        },
        "Combined": {
            "equal_weight": (-10, 15), "minimum_variance": (12, 18),
            "maximum_sharpe": (10, -20), "risk_parity": (10, 14),
            "minimum_variance_sentiment": (12, -21),
        },
    }

    shared = pd.concat([panels["Equity"], panels["Combined"]], ignore_index=True)
    shared_x_span = float(shared["volatility_pct"].max() - shared["volatility_pct"].min())
    shared_y_span = float(shared["return_pct"].max() - shared["return_pct"].min())
    shared_xlim = (
        float(shared["volatility_pct"].min()) - max(shared_x_span * 0.11, 0.5),
        float(shared["volatility_pct"].max()) + max(shared_x_span * 0.11, 0.5),
    )
    shared_ylim = (
        float(shared["return_pct"].min()) - max(shared_y_span * 0.13, 0.6),
        float(shared["return_pct"].max()) + max(shared_y_span * 0.13, 0.6),
    )

    axis_by_family = dict(zip(("Equity", "Crypto", "Combined"), axes))
    for family, ax in axis_by_family.items():
        panel = panels[family]
        for row in panel.itertuples(index=False):
            enhanced = row.method == "minimum_variance_sentiment"
            ax.scatter(
                row.volatility_pct, row.return_pct, s=RISK_RETURN_MARKER_SIZE,
                marker=METHOD_MARKERS[row.method], color=COLORS[family], alpha=0.88,
                edgecolor=COLORS["Sentiment"] if enhanced else "white",
                linewidth=2.5 if enhanced else 1.0, zorder=3,
            )
            offset = label_offsets[family][row.method]
            ax.annotate(
                method_short_labels[row.method], (row.volatility_pct, row.return_pct),
                xytext=offset, textcoords="offset points", fontsize=8.2,
                ha="left" if offset[0] >= 0 else "right",
                va="bottom" if offset[1] >= 0 else "top",
                color=COLORS["Equity"],
                arrowprops={"arrowstyle": "-", "color": COLORS["Neutral"], "linewidth": 0.7, "alpha": 0.7},
                bbox={"boxstyle": "round,pad=0.16", "facecolor": "white", "edgecolor": "none", "alpha": 0.88},
                zorder=4,
            )
        ax.set_title(family, color=COLORS[family], fontsize=13)
        ax.set_xlabel("Annualised volatility (%)")
        ax.set_ylabel("Geometric annualised return (CAGR, %)")
        _decorate_axis(ax)

    axes[0].set_xlim(shared_xlim)
    axes[0].set_ylim(shared_ylim)
    axes[2].set_xlim(shared_xlim)
    axes[2].set_ylim(shared_ylim)
    crypto = panels["Crypto"]
    crypto_x_span = float(crypto["volatility_pct"].max() - crypto["volatility_pct"].min())
    crypto_y_span = float(crypto["return_pct"].max() - crypto["return_pct"].min())
    axes[1].set_xlim(
        float(crypto["volatility_pct"].min()) - max(crypto_x_span * 0.20, 0.5),
        float(crypto["volatility_pct"].max()) + max(crypto_x_span * 0.20, 0.5),
    )
    axes[1].set_ylim(
        float(crypto["return_pct"].min()) - max(crypto_y_span * 0.13, 1.0),
        float(crypto["return_pct"].max()) + max(crypto_y_span * 0.13, 1.0),
    )

    for pair in pairs.itertuples(index=False):
        axis_by_family[pair.asset_family].annotate(
            "", xy=(pair.volatility_pct_enhanced, pair.return_pct_enhanced),
            xytext=(pair.volatility_pct_baseline, pair.return_pct_baseline),
            arrowprops={
                "arrowstyle": "-|>", "color": COLORS["Sentiment"], "linewidth": 1.7,
                "mutation_scale": 13, "shrinkA": 5, "shrinkB": 6,
            }, zorder=5,
        )

    legend_handles = []
    for method in ("equal_weight", "minimum_variance", "maximum_sharpe", "risk_parity", "minimum_variance_sentiment"):
        enhanced = method == "minimum_variance_sentiment"
        legend_handles.append(Line2D(
            [0], [0], marker=METHOD_MARKERS[method], linestyle="", markersize=8,
            markerfacecolor="white", markeredgecolor=COLORS["Sentiment"] if enhanced else COLORS["Neutral"],
            markeredgewidth=2.0 if enhanced else 1.1, label=method_short_labels[method],
        ))
    fig.legend(
        handles=legend_handles, title="Portfolio method", loc="lower center",
        bbox_to_anchor=(0.5, 0.075), ncol=5, frameon=False,
        columnspacing=1.8, handletextpad=0.6, fontsize=9,
    )
    fig.subplots_adjust(left=0.065, right=0.985, bottom=0.21, top=0.87, wspace=0.27)
    _source_note(fig, RISK_RETURN_SOURCE_NOTE)
    _save(fig, output_path)


PLOTTERS = {
    "growth_of_one_comparison.png": plot_growth_of_one,
    "drawdown_comparison.png": plot_drawdown,
    "portfolio_weights_over_time.png": plot_portfolio_weights,
    "sharpe_by_fund.png": plot_sharpe,
    "sector_sentiment_timeseries.png": plot_sentiment,
    "fusion_before_after.png": plot_fusion,
    "risk_return_map.png": plot_risk_return_map,
}


def generate_all_figures(project_root: pathlib.Path = PROJECT_ROOT) -> tuple[pathlib.Path, ...]:
    """Validate inputs and overwrite exactly the seven named figure files."""
    root = pathlib.Path(project_root)
    frames = load_figure_data(root)
    output_dir = root / "results/figures"
    output_dir.mkdir(parents=True, exist_ok=True)
    outputs = tuple(output_dir / name for name in OUTPUT_FILENAMES)
    _set_style()
    for path in outputs:
        PLOTTERS[path.name](frames, path)
    for path in outputs:
        if not path.is_file() or path.stat().st_size == 0:
            raise RuntimeError(f"figure was not generated: {path}")
    return outputs


def main() -> None:
    outputs = generate_all_figures(PROJECT_ROOT)
    print("Figure generation complete.")
    for path in outputs:
        print(path.relative_to(PROJECT_ROOT))


if __name__ == "__main__":
    main()
