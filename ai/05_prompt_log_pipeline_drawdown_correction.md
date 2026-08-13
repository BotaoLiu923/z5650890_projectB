# Prompt log - Pipeline drawdown correction

## What I wanted
I wanted one reproducible pipeline that generated validated, app-ready results for all Project B funds.

## Prompt(s)
“Build 12 baseline funds and two sentiment-enhanced funds, save the required CSV artifacts, and independently validate their schemas, weights, metrics and reproducibility.”
“Correct drawdown so its running peak includes the investor’s initial wealth of $1, add a regression test, and regenerate all artifacts.”

## What the assistant produced
Codex built one reproducible pipeline covering all 14 Project B funds:
- 12 baseline funds across the three asset families and four portfolio-construction methods;
- two sentiment-enhanced Minimum Variance funds;
- eight deterministic CSV artifacts for the portfolio, sentiment and app outputs; and
- validation of the generated schemas, portfolio weights and performance metrics. 

The complete pipeline ran in approximately 35 seconds, and all 90 unit tests at this stage passed.

## What was wrong or risky
The original maximum-drawdown calculation contained an important edge-case error.
It treated the first observed portfolio value as the initial running peak. If the portfolio lost money on its first live day, that already-reduced wealth level became the peak, causing the first-day drawdown to be incorrectly reported as zero.
This understated the investor’s actual loss because the backtest represents an investor starting with $1 before the first realised return.

## What I changed and why
I required the drawdown calculation to include the investor’s initial wealth of $1 when constructing the running peak.

I then checked the correction with a simple synthetic return path:
- a first-day return of -10% reduces wealth from $1.00 to $0.90, so drawdown must be -10%;
- a subsequent return of +5% raises wealth to $0.945, which is still 5.5% below the original $1 peak, so drawdown must be -5.5%.

A regression test was added for this case, and the corrected pipeline regenerated all output artifacts.
I also ran the artifact generation twice and confirmed that the resulting files had identical hashes. This provided evidence that the pipeline was deterministic and that the final app-ready outputs could be reproduced consistently.
