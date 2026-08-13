# Prompt log - Historical sentiment standardisation

## What I wanted
I wanted sector sentiment signals to be more comparable across sectors and over time, while ensuring that the signal used for portfolio decisions contained no information that would have been unavailable at the time.

## Prompt(s)
“Standardise each sector’s sentiment using only observations available before the current date. Require 60 prior observations, lag the standardised score by one equity trading observation, scale and clip it to [-1, 1], and add independent leakage tests.”

## What the assistant produced
Codex extended the sector sentiment output with:
- historical means and sample standard deviations;
- historically standardised sector sentiment scores;
- a 60-observation availability requirement;
- one-equity-observation lagged signals;
- scaled and clipped signals bounded within [-1, 1]; and explicit availability flags for observations that could not yet form a valid signal.

All 18 sentiment tests passed, and the full dataset contained 9,450 non-missing lagged signals.

## What was wrong or risky
Raw VADER scores may not be comparable across sectors or market periods. Using full-sample statistics or the current observation would introduce look-ahead bias.

## What I changed and why
I required each standardised score to use only observations available before the current date, with at least 60 prior observations before a valid historical benchmark could be formed.
I also required the resulting signal to be lagged by one equity trading observation before it could affect portfolio weights.  This separated the date on which sentiment was observed from the date on which it became investable information.
Unavailable signals were kept as NaN with an explicit availability flag rather than being backfilled.  This made the treatment of insufficient history transparent and avoided introducing future information.
The final sentiment tests passed after these controls were applied, providing evidence that the standardisation and lagging procedure preserved the intended out-of-sample timing.
