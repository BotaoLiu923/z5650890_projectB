# Prompt log - Pipeline drawdown correction

## What I wanted
I wanted one reproducible pipeline that generated validated, app-ready results for all Project B funds.

## Prompt(s)
“Build 12 baseline funds and two sentiment-enhanced funds, save the required CSV artifacts, and independently validate their schemas, weights, metrics and reproducibility.”
“Correct drawdown so its running peak includes the investor’s initial wealth of $1, add a regression test, and regenerate all artifacts.”

## What the assistant produced
Codex built 14 funds and eight deterministic CSV artifacts. The complete pipeline runs in approximately 35 seconds and all 90 unit tests passed.

## What was wrong or risky
The original drawdown formula treated the first observed portfolio value as the initial peak. Therefore, funds with a negative first-day return incorrectly reported first-day drawdown as zero.

## What I changed and why
I required the running peak to include the initial value of $1. A synthetic test using returns of -10% and +5% now produces drawdowns of -10% and -5.5%. The corrected artifacts were generated twice with identical hashes.
