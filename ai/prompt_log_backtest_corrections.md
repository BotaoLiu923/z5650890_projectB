# Prompt log - Backtest corrections

## What I wanted
I wanted to build and validate walk-forward out-of-sample funds across equity, crypto and combined assets without look-ahead bias.

## Prompt(s)
“Implement equal-weight, minimum-variance, maximum-Sharpe and risk-parity funds with monthly out-of-sample rebalancing, drifting weights, turnover and validation tests.”
“Correct the Sharpe ratio and initial-turnover definitions, and add tests proving that date-t weights are applied to date-t returns.”

## What the assistant produced
Codex implemented 12 funds across three asset families and four methods, with monthly backtesting, drifted weights, turnover, solver diagnostics and 13 tests.

## What was wrong or risky
Codex initially used CAGR divided by volatility for Sharpe and recorded initial turnover as 0.5. Full-data validation also found 74 cases where one asset exceeded 50% of a portfolio.

## What I changed and why
I corrected Sharpe to use arithmetic mean returns, set initial turnover to 1.0 and added independent tests. All tests passed. The concentration evidence motivates robust constraints in the next stage.

---
