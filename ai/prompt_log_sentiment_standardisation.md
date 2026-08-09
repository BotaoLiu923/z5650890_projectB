# Prompt log - Historical sentiment standardisation

## What I wanted
I wanted sector sentiment signals to be comparable over time and usable without look-ahead bias.

## Prompt(s)
“Standardise each sector’s sentiment using only observations available before the current date. Require 60 prior observations, lag the standardised score by one equity trading observation, scale and clip it to [-1, 1], and add independent leakage tests.”

## What the assistant produced
Codex added historical means, sample standard deviations, standardised scores, lagged signals and availability flags. All 18 sentiment tests passed, and 9,450 full-data signals were available.

## What was wrong or risky
Raw VADER scores may not be comparable across sectors or market periods. Using full-sample statistics or the current observation would introduce look-ahead bias.

## What I changed and why
I required historical-only statistics, a 60-observation warm-up and a one-trading-observation lag. Unavailable signals remain NaN with an explicit flag so they can be handled transparently during fusion.
