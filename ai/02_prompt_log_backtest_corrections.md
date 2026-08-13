# Prompt log - Backtest corrections

## What I wanted
I wanted to build and validate walk-forward out-of-sample funds across equity, 
crypto and combined assets without look-ahead bias, 
while keeping the backtest economically realistic and testable.

## Prompt(s)
“Implement equal-weight, minimum-variance, maximum-Sharpe and risk-parity funds with monthly out-of-sample rebalancing, drifting weights, turnover and validation tests.”
“Correct the Sharpe ratio and initial-turnover definitions, and add tests proving that date-t weights are applied to date-t returns.”

## What the assistant produced
Codex implemented 12 baseline funds across three asset families and four portfolio-construction methods.

The implementation included:
- walk-forward out-of-sample estimation with monthly rebalancing;
- weights formed from historical data only;
- portfolio weights that drift between rebalances with realised returns;
- turnover calculations and solver diagnostics; and
- 13 tests covering the main backtest mechanics and timing logic.

This provided a strong baseline because the same backtesting framework could be used consistently across Equity, Crypto and Combined funds.

## What was wrong or risky
Several important issues:
- Sharpe ratio: Codex initially calculated Sharpe using CAGR divided by annualised volatility. This mixes a geometric return measure with volatility and was inconsistent with the intended arithmetic-mean Sharpe definition.
- Initial turnover: the first investment from cash was recorded as 0.5 rather than 1.0, understating the initial trading required to establish the portfolio.
- Portfolio concentration: full-data validation identified 74 rebalance cases in which a single asset received more than 50% of portfolio weight. Although this was not a coding failure, it showed that unconstrained optimisation could produce economically unrealistic portfolios.

## What I changed and why
I made three main corrections:
- I changed the Sharpe ratio to use annualised arithmetic mean returns divided by annualised volatility so that the numerator and denominator were defined consistently.
- I changed initial turnover to 1.0 to represent the full transition from cash into the initial portfolio.
- I added independent tests to verify the corrected definitions and confirm that date-t portfolio weights are applied to date-t returns without look-ahead.

All revised tests passed.

I did not treat the concentration result as a simple coding error. Instead, I used it as evidence that the baseline optimiser required stronger economic constraints and robustness controls, which motivated the portfolio-innovation stage that followed.
