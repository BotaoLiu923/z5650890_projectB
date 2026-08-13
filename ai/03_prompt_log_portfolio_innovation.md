# Prompt log - Portfolio robustness innovation

## What I wanted
I wanted to reduce unrealistic portfolio concentration and make the out-of-sample funds more robust and realistic.

## Prompt(s)
“Add single-asset and crypto-sleeve limits, transaction costs, training-window winsorisation, covariance and mean shrinkage, and an inverse-volatility fallback.”
“Add fixed-observation rebalancing, a complete rebalance audit, and independently verified Sortino, VaR and CVaR metrics.”

## What the assistant produced
Codex extended the baseline portfolio engine with several robustness and implementation controls:
- single-asset caps of 30%, 18% and 10%, together with a Combined crypto-sleeve limit;
- 10-basis-point transaction-cost support;
- training-window winsorisation, covariance shrinkage and mean shrinkage;
- an inverse-volatility fallback if optimisation failed;
- fixed-observation rebalancing and a complete rebalance audit; and
- additional downside-risk measures including Sortino ratio, VaR and CVaR.

These additions turned the original unconstrained backtest into a more controlled framework that could be checked not only for performance, but also for concentration, feasibility, trading cost and downside risk.

## What was risky
The earlier portfolio results showed two main risks:
- Concentration risk: unconstrained optimisation could allocate up to 100% of a cryptocurrency portfolio to a single asset, producing portfolios that were mathematically feasible but economically unrealistic.
- Look-ahead risk: robustness transformations such as winsorisation or shrinkage would invalidate the out-of-sample design if they used information from realised future returns rather than only the historical estimation window.

## What I checked and why
I checked the new implementation rather than accepting the additional controls only because the code ran successfully.
I confirmed that winsorisation was calculated only from historical training observations and that realised out-of-sample returns were left unchanged.
I verified that the constrained portfolio weights remained feasible, including through additional random tests.
I checked the rebalance schedule using an irregular business-day calendar to confirm that the fixed-observation rule behaved as intended.
I independently recalculated the transaction-cost identity and the Sortino, VaR and CVaR formulas before accepting the reported metrics.
Thirty portfolio tests passed, and the manual formula checks produced zero error.
