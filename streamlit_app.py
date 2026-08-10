"""FundScope investor app; reads only saved results."""
from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Mapping
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import numpy as np
import pandas as pd
import streamlit as st

APP_NAME = "FundScope"
TAGLINE = "Transparent systematic funds, measured out of sample."
BASE_DIR = Path(__file__).resolve().parent
COLOURS = {"Equity":"#17365D","Crypto":"#D18B17","Combined":"#167C75",
           "Sentiment":"#E76F51","Ink":"#17212B","Muted":"#667085","Grid":"#DDE3EA"}

class ArtifactError(ValueError):
    """A saved app artifact is missing or malformed."""

@dataclass(frozen=True)
class ArtifactSpec:
    relative_path: str
    required_columns: tuple[str, ...]
    date_columns: tuple[str, ...] = ()

REQUIRED_ARTIFACTS = {
 "fund_returns": ArtifactSpec("results/data/fund_returns.csv",
  ("date","fund","asset_family","method","daily_return","growth_of_one","drawdown"),("date",)),
 "fund_weights": ArtifactSpec("results/data/fund_weights.csv",
  ("rebalance_date","fund","asset_family","method","ticker","asset_type","sector","weight"),("rebalance_date",)),
 "sector_sentiment": ArtifactSpec("results/data/sector_sentiment_index.csv",
  ("trading_date","sector","sentiment_score","lagged_sentiment_signal","ticker_count","covered_ticker_count","headline_count","coverage_ratio","signal_available"),("trading_date",)),
 "performance_metrics": ArtifactSpec("results/tables/performance_metrics.csv",
  ("fund","asset_family","method","annualised_return","annualised_volatility","sharpe_ratio","maximum_drawdown","sortino_ratio","average_rebalance_turnover","periods_per_year","first_live_date","last_live_date"),("first_live_date","last_live_date")),
 "current_holdings": ArtifactSpec("results/tables/current_holdings.csv",
  ("rebalance_date","fund","asset_family","method","ticker","asset_type","sector","weight"),("rebalance_date",)),
 "fund_settings": ArtifactSpec("results/tables/fund_settings.csv",
  ("fund","asset_family","method","periods_per_year","estimation_window","rebalance_step","transaction_cost_bps","resolved_max_weight","max_crypto_weight","enhanced")),
 "fusion_comparison": ArtifactSpec("results/tables/fusion_comparison.csv",
  ("asset_family","baseline_fund","enhanced_fund","comparison_type","annualised_return","annualised_volatility","sharpe_ratio","maximum_drawdown","sortino_ratio","average_rebalance_turnover")),
}

METHODS = {
 "equal_weight":"Spreads capital evenly across eligible assets as a simple diversified reference portfolio.",
 "maximum_sharpe":"Uses trailing data to seek the strongest historical return per unit of volatility, subject to portfolio caps.",
 "minimum_variance":"Uses trailing risk and co-movement estimates to seek the lowest-variance portfolio allowed by the constraints.",
 "minimum_variance_sentiment":"Starts from minimum variance and applies a modest equity-sector tilt from a lagged, historically standardised headline signal.",
 "risk_parity":"Balances estimated risk contributions so no single holding is intended to dominate total portfolio risk.",
}
LINE_STYLES={"equal_weight":"-","maximum_sharpe":"--","minimum_variance":"-.","minimum_variance_sentiment":"-","risk_parity":":"}

LAGGED_SIGNAL_LABEL = 'Lagged scaled signal (-1 to 1)'
LAGGED_SIGNAL_EXPLANATION = ('The signal uses historical observations only, is lagged by one equity observation, '
 'then divided by the configured scale and clipped to [-1, 1].')

def validate_required_columns(frame: pd.DataFrame, required_columns: Iterable[str], artifact_name: str) -> pd.DataFrame:
    missing = sorted(set(required_columns).difference(frame.columns))
    if missing:
        raise ArtifactError(f"The saved {artifact_name} artifact is malformed; missing columns: {', '.join(missing)}.")
    if frame.empty:
        raise ArtifactError(f"The saved {artifact_name} artifact contains no rows.")
    return frame

def parse_date_columns(frame: pd.DataFrame, date_columns: Iterable[str], artifact_name: str) -> pd.DataFrame:
    parsed = frame.copy()
    for column in date_columns:
        try:
            parsed[column] = pd.to_datetime(parsed[column], errors="raise")
        except (TypeError, ValueError) as exc:
            raise ArtifactError(f"The saved {artifact_name} artifact has invalid values in its {column} date column.") from exc
        if parsed[column].isna().any():
            raise ArtifactError(f"The saved {artifact_name} artifact has missing values in its {column} date column.")
    return parsed

@st.cache_data(show_spinner=False)
def load_artifact(spec: ArtifactSpec, base_dir: Path = BASE_DIR) -> pd.DataFrame:
    path = base_dir / spec.relative_path
    label = Path(spec.relative_path).stem.replace("_", " ")
    if not path.is_file():
        raise ArtifactError(f"Required saved artifact '{label}' is unavailable. Rebuild the Project B results before launching the app.")
    try:
        frame = pd.read_csv(path)
    except (OSError, pd.errors.ParserError, UnicodeError) as exc:
        raise ArtifactError(f"Required saved artifact '{label}' could not be read as a CSV.") from exc
    validate_required_columns(frame, spec.required_columns, label)
    return parse_date_columns(frame, spec.date_columns, label)

def load_all_artifacts(base_dir: Path = BASE_DIR) -> dict[str, pd.DataFrame]:
    return {name: load_artifact(spec, base_dir) for name, spec in REQUIRED_ARTIFACTS.items()}

def format_percent(value: object, decimals: int = 1) -> str:
    return "--" if pd.isna(value) else f"{float(value):.{decimals}%}"

def format_ratio(value: object, decimals: int = 2) -> str:
    return "--" if pd.isna(value) else f"{float(value):.{decimals}f}"

def fund_display_label(fund: str) -> str:
    replacements = (('Maximum Sharpe','Max Sharpe'),
                    ('Minimum Variance + Sentiment','Min Var + Sentiment'),
                    ('Minimum Variance','Min Variance'))
    label = fund
    for original, concise in replacements:
        label = label.replace(original, concise)
    family, method = label.split(' ', 1)
    return f'{family} - {method}'

def display_sector(value: object) -> str:
    return 'N/A' if pd.isna(value) or str(value).strip().lower() in {'', 'none', 'n/a', 'nan'} else str(value)

def allocation_total(allocations: Mapping[str, float]) -> float:
    return float(sum(float(value) for value in allocations.values()))

def calculate_allocation_dollars(investment_amount: float, allocations: Mapping[str, float]) -> dict[str, float]:
    if float(investment_amount) < 0:
        raise ValueError("Investment amount cannot be negative.")
    if any(float(value) < 0 or float(value) > 100 for value in allocations.values()):
        raise ValueError("Each allocation must be between 0% and 100%.")
    total = allocation_total(allocations)
    if not np.isclose(total, 100.0, rtol=0.0, atol=1e-8):
        raise ValueError(f"Allocations must total exactly 100%; current total is {total:.2f}%.")
    return {fund: float(investment_amount) * float(percent) / 100 for fund, percent in allocations.items()}

def allocation_display_table(funds: list[str], allocations: Mapping[str, float], dollars: Mapping[str, float]) -> pd.DataFrame:
    return pd.DataFrame({'Fund':funds,
        'Allocation':[format_percent(allocations[fund]/100) for fund in funds],
        'Dollar amount':[f'${dollars[fund]:,.2f}' for fund in funds]})

def _equal_defaults(funds: list[str]) -> dict[str, float]:
    if not funds:
        return {}
    base = round(100 / len(funds), 2)
    result = {fund: base for fund in funds}
    result[funds[-1]] = round(100 - base * (len(funds) - 1), 2)
    return result

def _polish(axis: plt.Axes, title: str, ylabel: str) -> None:
    axis.set_title(title, loc="left", fontsize=12, fontweight="bold", color=COLOURS["Ink"])
    axis.set_ylabel(ylabel)
    axis.grid(axis="y", color=COLOURS["Grid"], linewidth=.7)
    axis.spines[["top", "right"]].set_visible(False)
    axis.tick_params(colors=COLOURS["Muted"], labelsize=9)
    axis.title.set_fontsize(14)
    axis.yaxis.label.set_fontsize(11)
    axis.tick_params(labelsize=10)

def _raw_sentiment_figure(sentiment: pd.DataFrame, selected: list[str]) -> plt.Figure:
    """Build raw-sector facets without opaque axes backgrounds or data changes."""
    figure = plt.figure(figsize=(10.5, max(3.2, 2.5 * len(selected))), facecolor="white")
    grid = figure.add_gridspec(len(selected), 1, hspace=.46)
    palette = [COLOURS["Equity"], COLOURS["Combined"], COLOURS["Sentiment"], COLOURS["Crypto"]]
    axes: list[plt.Axes] = []
    for index, sector in enumerate(selected):
        axis = figure.add_subplot(grid[index, 0], sharex=axes[0] if axes else None)
        rows = sentiment.loc[sentiment["sector"].eq(sector)].sort_values("trading_date")
        axis.plot(rows["trading_date"], rows["sentiment_score"],
                  color=palette[index % len(palette)], linewidth=1.45)
        axis.axhline(0, color=COLOURS["Muted"], linewidth=.8)
        _polish(axis, sector, "Index value")
        # The figure background supplies the white canvas. Prevent a facet's
        # axes rectangle from being painted over another facet by the browser.
        axis.patch.set_visible(False)
        axis.tick_params(axis="x", labelbottom=index == len(selected) - 1)
        axes.append(axis)
    axes[-1].set_xlabel("Date")
    figure.suptitle("Raw sector sentiment index", fontsize=15, fontweight="bold",
                    color=COLOURS["Ink"], y=.985)
    figure.subplots_adjust(left=.10, right=.985, top=.925, bottom=.10)
    return figure

def _series_chart(returns: pd.DataFrame, funds: list[str], column: str, title: str, ylabel: str) -> plt.Figure:
    figure, axis = plt.subplots(figsize=(10.5, 4.5))
    figure.set_size_inches(10.5, 5.4)
    for fund in funds:
        rows = returns.loc[returns["fund"].eq(fund)].sort_values("date")
        if rows.empty:
            continue
        row, enhanced = rows.iloc[0], "Sentiment" in fund
        axis.plot(rows["date"], rows[column], label=fund,
                  color=COLOURS["Sentiment"] if enhanced else COLOURS[str(row["asset_family"])],
                  linestyle=LINE_STYLES.get(str(row["method"]), "-"), linewidth=2.4 if enhanced else 1.9)
    if column == "drawdown":
        axis.axhline(0, color=COLOURS["Muted"], linewidth=.8)
    _polish(axis, title, ylabel)
    axis.legend(frameon=False, fontsize=9.5, ncol=min(3, max(1, len(funds))))
    figure.tight_layout()
    return figure

def _metrics_table(frame: pd.DataFrame) -> pd.DataFrame:
    columns = ["fund","annualised_return","annualised_volatility","sharpe_ratio",
               "maximum_drawdown","sortino_ratio","average_rebalance_turnover"]
    result = frame[columns].copy()
    for column in ("annualised_return","annualised_volatility","maximum_drawdown","average_rebalance_turnover"):
        result[column] = result[column].map(format_percent)
    for column in ("sharpe_ratio","sortino_ratio"):
        result[column] = result[column].map(format_ratio)
    return result.rename(columns={"fund":"Fund","annualised_return":"Annualised return",
        "annualised_volatility":"Annualised volatility","sharpe_ratio":"Sharpe ratio",
        "maximum_drawdown":"Maximum drawdown","sortino_ratio":"Sortino ratio",
        "average_rebalance_turnover":"Avg turnover"})

def _selected_fund_identities(funds: list[str]) -> None:
    if funds:
        st.caption("Selected funds (full names): " + " | ".join(funds))

def _header() -> None:
    st.markdown("""<style>
    .stApp{background:#F7F9FC;color:#17212B}.block-container{max-width:1240px;padding-top:2rem}
    .evidence{background:#EAF4F2;border:1px solid #C6E1DD;border-radius:.6rem;padding:.7rem 1rem;color:#174F4A}
    div[data-testid="stMetric"]{background:white;border:1px solid #E1E6ED;border-radius:.7rem;padding:.8rem}
    </style>""", unsafe_allow_html=True)
    st.title(APP_NAME)
    st.caption(TAGLINE)
    st.markdown('<div class="evidence"><strong>Evidence basis:</strong> all results shown are historical, walk-forward out-of-sample results after transaction costs. They are not forecasts.</div>', unsafe_allow_html=True)

def _compare(data: dict[str, pd.DataFrame]) -> None:
    metrics, returns = data["performance_metrics"], data["fund_returns"]
    st.subheader("Compare funds")
    families = sorted(metrics["asset_family"].unique())
    selected_families = st.multiselect("Asset family", families, default=families, key="compare_families")
    eligible = metrics.loc[metrics["asset_family"].isin(selected_families), "fund"].tolist()
    defaults = [fund for fund in eligible if fund.startswith("Combined")]
    funds = st.multiselect("Funds", eligible, default=defaults or eligible[:4], key="compare_funds",
                           format_func=fund_display_label)
    if not funds:
        st.info("Select at least one asset family and fund to begin the comparison.")
        return
    _selected_fund_identities(funds)
    chosen = metrics.loc[metrics["fund"].isin(funds)]
    st.dataframe(_metrics_table(chosen), hide_index=True, width="stretch")
    ranges = [{"Fund":row.fund,"OOS period":f"{row.first_live_date:%d %b %Y} - {row.last_live_date:%d %b %Y}",
               "Annualisation":f"{int(row.periods_per_year)} observations/year"} for row in chosen.itertuples()]
    st.dataframe(pd.DataFrame(ranges), hide_index=True, width="stretch")
    st.caption("Equity and Combined funds use 252 observations/year; Crypto funds use 365. Ratios use a zero risk-free rate.")
    for box, field, title, label in zip(st.columns(2), ("growth_of_one","drawdown"), ("Growth of $1","Drawdown"), ("Portfolio value ($)","Drawdown")):
        with box:
            figure = _series_chart(returns, funds, field, title, label)
            st.pyplot(figure, width="stretch")
            plt.close(figure)

def _fact_sheet(data: dict[str, pd.DataFrame]) -> None:
    metrics, returns = data["performance_metrics"], data["fund_returns"]
    holdings, settings = data["current_holdings"], data["fund_settings"]
    st.subheader("Fund fact sheet")
    fund = st.selectbox("Choose one of 14 offered funds", metrics["fund"].tolist())
    metric = metrics.loc[metrics["fund"].eq(fund)].iloc[0]
    current = holdings.loc[holdings["fund"].eq(fund)].copy()
    setting = settings.loc[settings["fund"].eq(fund)].iloc[0]
    st.markdown(f"### {fund}")
    st.write(METHODS[str(metric["method"])])
    cards = [("Annualised return",format_percent(metric["annualised_return"])),
             ("Annualised volatility",format_percent(metric["annualised_volatility"])),
             ("Sharpe ratio",format_ratio(metric["sharpe_ratio"])),
             ("Maximum drawdown",format_percent(metric["maximum_drawdown"])),
             ("Sortino ratio",format_ratio(metric["sortino_ratio"]))]
    for column, card in zip(st.columns(5), cards):
        column.metric(*card)
    for box, field, title, label in zip(st.columns(2), ("growth_of_one","drawdown"), ("Growth of $1","Drawdown"), ("Portfolio value ($)","Drawdown")):
        with box:
            figure = _series_chart(returns, [fund], field, title, label)
            st.pyplot(figure, width="stretch")
            plt.close(figure)
    latest = current["rebalance_date"].max()
    st.markdown(f"#### Current holdings - target weights at {latest:%d %b %Y}")
    top = current.nlargest(10, "weight").sort_values("weight")
    figure, axis = plt.subplots(figsize=(8.5, 5.2))
    axis.barh(top["ticker"], top["weight"], color=COLOURS[str(metric["asset_family"])])
    _polish(axis, "Top holdings", "")
    axis.set_xlabel("Target weight (%)", fontsize=11)
    axis.xaxis.set_major_formatter(PercentFormatter(xmax=1.0, decimals=1))
    figure.tight_layout()
    st.pyplot(figure, width="stretch")
    plt.close(figure)
    complete = current[["ticker","asset_type","sector","weight"]].copy()
    complete["sector"] = complete["sector"].map(display_sector)
    complete["weight"] = complete["weight"].map(format_percent)
    st.dataframe(complete.rename(columns={"ticker":"Ticker","asset_type":"Asset type","sector":"Sector","weight":"Weight"}), hide_index=True, width="stretch")

    family = str(metric["asset_family"])
    columns = st.columns(2 if family == "Combined" else 1)
    if family in {"Equity","Combined"}:
        sectors = current.loc[current["asset_type"].eq("Equity")].groupby("sector")["weight"].sum().sort_values(ascending=False)
        with columns[0]:
            st.markdown("#### Equity sector allocation")
            fig, ax = plt.subplots(figsize=(7.2, 5.0))
            ax.barh(sectors.index[::-1], sectors.values[::-1], color=COLOURS["Equity"])
            _polish(ax, "Equity sector allocation", "")
            ax.set_xlabel("Portfolio weight (%)", fontsize=11)
            ax.xaxis.set_major_formatter(PercentFormatter(xmax=1.0, decimals=1))
            fig.tight_layout()
            st.pyplot(fig, width="stretch")
            plt.close(fig)
    if family == "Combined":
        assets = current.groupby("asset_type")["weight"].sum()
        with columns[1]:
            st.markdown("#### Equity versus Crypto")
            fig, ax = plt.subplots(figsize=(5,3.4))
            ax.bar(assets.index, assets.values, color=[COLOURS[str(value)] for value in assets.index])
            ax.yaxis.set_major_formatter(lambda value, _: f"{value:.0%}")
            _polish(ax, "Asset-family allocation", "Portfolio weight")
            fig.tight_layout()
            st.pyplot(fig, width="stretch")
            plt.close(fig)
    rows = [("Estimation window",f"{int(setting['estimation_window'])} observations"),
            ("Rebalance step",f"Every {int(setting['rebalance_step'])} observations"),
            ("Transaction cost",f"{float(setting['transaction_cost_bps']):.1f} bps per unit of turnover"),
            ("Resolved single-asset cap",format_percent(setting["resolved_max_weight"]))]
    if family == "Combined":
        rows.append(("Crypto-sleeve cap",format_percent(setting["max_crypto_weight"])))
    st.markdown("#### Fund settings")
    st.dataframe(pd.DataFrame(rows,columns=["Setting","Value"]),hide_index=True,width="stretch")
    st.caption(f"Historical OOS period: {metric['first_live_date']:%d %b %Y} - {metric['last_live_date']:%d %b %Y}; annualised using {int(metric['periods_per_year'])} observations/year.")

def _allocation(data: dict[str,pd.DataFrame]) -> None:
    metrics = data["performance_metrics"]
    all_funds = metrics["fund"].tolist()
    st.subheader("Allocation builder")
    st.write("Illustrate a split across offered funds without blending incompatible return calendars or estimating performance.")
    defaults = ["Equity Equal Weight","Crypto Equal Weight","Combined Risk Parity"]
    funds = st.multiselect("Funds to include",all_funds,default=[value for value in defaults if value in all_funds],
                           format_func=fund_display_label)
    amount = st.number_input("Investment amount ($)",min_value=0.,value=100_000.,step=1_000.,format="%.2f")
    if not funds:
        st.info("Select at least one offered fund to create an allocation illustration.")
        return
    _selected_fund_identities(funds)
    columns = st.columns(min(3,len(funds)))
    allocations, default_values = {}, _equal_defaults(funds)
    for index,fund in enumerate(funds):
        with columns[index % len(columns)]:
            allocations[fund] = st.number_input(f"{fund_display_label(fund)} (%)",min_value=0.,max_value=100.,
                value=default_values[fund],step=1.,format="%.2f",key=f"allocation_{fund}")
    total = allocation_total(allocations)
    st.metric("Allocation total",f"{total:.2f}%")
    try:
        dollars = calculate_allocation_dollars(amount,allocations)
    except ValueError as exc:
        st.error(str(exc))
        return
    table = allocation_display_table(funds, allocations, dollars)
    left,right = st.columns([1,1.4])
    with left:
        indexed = metrics.set_index("fund")
        colours = [COLOURS["Sentiment"] if "Sentiment" in value else COLOURS[str(indexed.loc[value,"asset_family"])] for value in funds]
        figure,axis = plt.subplots(figsize=(5.3,5.0))
        axis.pie(list(allocations.values()),colors=colours,startangle=90,wedgeprops={"width":.42,"edgecolor":"white"})
        axis.text(0,0,"$"+f"{amount:,.0f}",ha="center",va="center",fontweight="bold")
        axis.legend([fund_display_label(fund) for fund in funds],loc="lower center",bbox_to_anchor=(.5,-.28),
                    frameon=False,fontsize=9,ncol=2)
        axis.set_title("Illustrated allocation",loc="left",fontweight="bold")
        figure.tight_layout()
        st.pyplot(figure,width="stretch")
        plt.close(figure)
    with right:
        st.dataframe(table,hide_index=True,width="stretch")
    st.markdown("#### Individual fund risk metrics")
    st.dataframe(_metrics_table(metrics.loc[metrics["fund"].isin(funds)]),hide_index=True,width="stretch")
    st.info("Allocation illustration only - not an execution facility, recommendation, or forecast. Individual fund statistics are shown without manufacturing a mixed-calendar projection.")

def _sentiment(data: dict[str,pd.DataFrame]) -> None:
    sentiment = data["sector_sentiment"]
    fusion = data["fusion_comparison"]
    returns = data["fund_returns"]
    st.subheader("Sentiment analytics")
    sectors = sorted(sentiment["sector"].dropna().unique())
    selected = st.multiselect("Equity sectors",sectors,default=sectors[:3])
    view = st.radio("Signal view",["Raw sector sentiment index","Lagged historical-standardised signal"],horizontal=True)
    if not selected:
        st.info("Select at least one equity sector to view sentiment analytics.")
    else:
        subset = sentiment.loc[sentiment["sector"].isin(selected)].sort_values("trading_date")
        if view.startswith("Raw"):
            figure = _raw_sentiment_figure(subset, selected)
        else:
            figure,axes = plt.subplots(len(selected),1,figsize=(10.5,max(3.2,2.5*len(selected))),sharex=True,squeeze=False)
            palette = [COLOURS["Equity"], COLOURS["Combined"], COLOURS["Sentiment"], COLOURS["Crypto"]]
            for index,sector in enumerate(selected):
                rows = subset.loc[subset["sector"].eq(sector)]
                axis = axes[index,0]
                axis.plot(rows["trading_date"],rows["lagged_sentiment_signal"],
                          color=palette[index % len(palette)],linewidth=1.45)
                axis.axhline(0,color=COLOURS["Muted"],linewidth=.8)
                _polish(axis,sector,LAGGED_SIGNAL_LABEL)
                axis.set_ylim(-1.05,1.05)
            figure.suptitle(view,fontsize=15,fontweight="bold",color=COLOURS["Ink"],y=1.0)
            figure.tight_layout()
        st.pyplot(figure,width="stretch")
        plt.close(figure)
        diagnostics = subset.groupby("trading_date",as_index=False).agg(
            headline_count=("headline_count","sum"),coverage_ratio=("coverage_ratio","mean"))
        fig,axes = plt.subplots(2,1,figsize=(10.5,6.2),sharex=True)
        axes[0].plot(diagnostics["trading_date"],diagnostics["headline_count"],color=COLOURS["Sentiment"])
        _polish(axes[0],"Headline count","Headlines")
        axes[1].plot(diagnostics["trading_date"],diagnostics["coverage_ratio"],color=COLOURS["Equity"])
        axes[1].set_ylim(0,1.05)
        axes[1].yaxis.set_major_formatter(lambda value,_:f"{value:.0%}")
        _polish(axes[1],"Mean ticker coverage","Coverage")
        fig.tight_layout()
        st.pyplot(fig,width="stretch")
        plt.close(fig)
    st.caption("No-news ticker-days were treated as neutral. " + LAGGED_SIGNAL_EXPLANATION +
               " Headline sentiment is a noisy proxy, not a prediction.")

    st.markdown("#### Minimum Variance: before versus after sentiment")
    comparison = fusion.loc[fusion["comparison_type"].isin(["baseline","enhanced"])].copy()
    comparison["fund"] = np.where(comparison["comparison_type"].eq("baseline"),
                                  comparison["baseline_fund"],comparison["enhanced_fund"])
    table = _metrics_table(comparison)
    table.insert(0,"Asset family",comparison["asset_family"].values)
    st.dataframe(table,hide_index=True,width="stretch")
    figure = _series_chart(returns,comparison["fund"].tolist(),"growth_of_one",
                           "Growth of $1: base and sentiment-enhanced","Portfolio value ($)")
    st.pyplot(figure,width="stretch")
    plt.close(figure)
    differences = fusion.loc[fusion["comparison_type"].eq("difference")]
    reductions = ", ".join(f"{row.asset_family} {abs(row.sharpe_ratio):.03f}"
                           for row in differences.itertuples() if row.sharpe_ratio < 0)
    st.warning(f"The sentiment tilt reduced Sharpe in this sample ({reductions}). "
               "This is an unsuccessful alpha result here, not successful alpha generation.")

def main() -> None:
    st.set_page_config(page_title=f"{APP_NAME} | Systematic funds",page_icon="FS",layout="wide")
    _header()
    try:
        data = load_all_artifacts()
    except ArtifactError as exc:
        st.error(str(exc))
        st.info("The app uses only seven precomputed CSV artifacts under results/. No network fallback is attempted.")
        return
    tabs = st.tabs(["Compare Funds","Fund Fact Sheet","Allocation Builder","Sentiment Analytics"])
    with tabs[0]:
        _compare(data)
    with tabs[1]:
        _fact_sheet(data)
    with tabs[2]:
        _allocation(data)
    with tabs[3]:
        _sentiment(data)
    st.divider()
    st.caption("Educational prototype only. This is not financial advice, an offer, or a recommendation. "
               "Historical out-of-sample performance after transaction costs does not guarantee future results; capital is at risk.")

if __name__ == "__main__":
    main()
