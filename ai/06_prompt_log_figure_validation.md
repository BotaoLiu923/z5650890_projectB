# Prompt log - Figure validation and risk-return redesign

## What I wanted
I wanted seven reproducible figures that clearly present the fund, sentiment and fusion results. I also wanted an additional risk-return map that compared all 14 funds without distorting the underlying results.

## Prompt(s)
“Generate the required figures from the validated CSV artifacts and add a custom risk-return map.”
“Redesign the risk-return map into separate Equity, Crypto and Combined panels, while preserving the exact CSV coordinates and showing the sentiment effect transparently.”

## What the assistant produced
Codex generated the seven required figures and supporting figure tests.
It also produced a custom risk-return map that:
- displayed all 14 funds once;
- used volatility and geometric annualised return as the plotted coordinates; and
- connected each Minimum Variance baseline to its sentiment-enhanced version so that the sentiment effect could be seen directly.
This gave me a complete figure set built from the validated CSV artifacts rather than manually adjusted chart values.

## What was wrong or risky
The first versions of the custom risk-return map created two main problems:
- Metric inconsistency: the initial map included Sharpe reference rays even though the y-axis used geometric annualised return, while Sharpe is based on arithmetic mean return.  This made the visual reference lines mathematically inconsistent with the plotted coordinates.
- Visual overload: a later version included too many visual elements at once, including multiple colours, marker types, bubble sizes, legends and inset panels.  Although it contained more information, it was harder to interpret and reduced the clarity of the comparison.

## What I changed and why
I rejected the unclear versions and simplified the custom risk-return map into three asset-family panels.
- Equity and Combined share the same scale so they can be compared directly.
- Crypto uses a separate scale because its risk-return range is much larger.
- I removed the Sharpe rays, drawdown bubble encoding and additional inset panel.
- I kept only the method markers and the two sentiment arrows linking each Minimum Variance baseline to its sentiment-enhanced version.

This produced a clearer figure without changing any of the underlying CSV coordinates.

I also reorganised the broader figure system so that different figures answered different questions:
- the cross-family Growth of $1 figure compares only the four baseline methods using readable family-specific scales;
- the dedicated fusion before-and-after figure isolates the Minimum Variance sentiment tilt under identical dates, transaction costs and axes;  and
- the Streamlit app then allows users to recreate more focused comparisons interactively.

All 18 figure tests passed after these changes, and the other six figure hashes remained unchanged.
