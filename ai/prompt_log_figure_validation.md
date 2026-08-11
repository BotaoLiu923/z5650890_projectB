# Prompt log - Figure validation and risk-return redesign

## What I wanted
I wanted seven reproducible figures that clearly present the fund, sentiment and fusion results. I also wanted an additional risk-return map that compared all 14 funds without distorting the underlying results.

## Prompt(s)
“Generate the required figures from the validated CSV artifacts and add a custom risk-return map.”
“Redesign the risk-return map into separate Equity, Crypto and Combined panels, while preserving the exact CSV coordinates and showing the sentiment effect transparently.”

## What the assistant produced
Codex generated seven figures and tests. The final risk-return map displays all 14 funds once, uses volatility and geometric annualised return as coordinates, and connects each Minimum Variance baseline to its sentiment-enhanced version.

## What was wrong or risky
The initial map included mathematically inconsistent Sharpe reference rays because the y-axis used geometric return while Sharpe used arithmetic mean return. A later version was still difficult to interpret because it combined too many colours, markers, bubble sizes, legends and inset panels.

## What I changed and why
I rejected the unclear versions and simplified the map into three asset-family panels. Equity and Combined share axes, while Crypto uses a separate scale. I removed the Sharpe rays, drawdown bubble encoding and additional inset, and retained only method markers and two sentiment arrows. This created a clearer custom visual without changing any CSV values. All 18 figure tests passed, and the other six figure hashes remained unchanged.
I also separated the broad fund comparison from the sentiment experiment. The cross-family Growth of $1 exhibit compares only the four baseline methods using readable family-specific scales, while a dedicated before-and-after exhibit isolates the Minimum Variance sentiment tilt using identical dates, transaction costs and axes. AssetPulse then allows users to recreate focused comparisons interactively. This layered design avoids crypto-scale distortion and prevents the unsuccessful sentiment result from being hidden in a crowded chart.
