# Prompt log - Portfolio robustness innovation

## What I wanted
I wanted to reduce unrealistic portfolio concentration and make the out-of-sample funds more robust and realistic.

## Prompt(s)
“Add single-asset and crypto-sleeve limits, transaction costs, training-window winsorisation, covariance and mean shrinkage, and an inverse-volatility fallback.”
“Add fixed-observation rebalancing, a complete rebalance audit, and independently verified Sortino, VaR and CVaR metrics.”

## What the assistant produced
Codex added automatic 30%, 18% and 10% asset caps, a Combined crypto limit, 10-basis-point transaction-cost support, robust training estimates and an inverse-volatility fallback.
Codex also added fixed-observation rebalancing, a complete rebalance audit, and additional downside-risk metrics including Sortino ratio, VaR and CVaR.

## What was risky
The earlier unconstrained optimisers could allocate up to 100% to one cryptocurrency. Robust transformations could also create look-ahead bias if they were applied to realised out-of-sample returns.

## What I checked and why
I confirmed that winsorisation only uses historical training data and that realised returns remain unchanged. Thirty portfolio tests passed. Manual formula checks had zero error, and additional random tests confirmed that all constrained weights remained feasible.
I verified the schedule using an irregular business-day calendar and independently recalculated the transaction-cost identity and risk metrics before accepting the implementation.
