# Prompt log - Data foundation validation

## What I wanted
I wanted to reuse my Part A data-processing functions for Project B and create reliable Equity, Crypto and headline inputs for the Station 3 models.  I also wanted validation tests that could detect incorrect return calculations, calendar alignment and headline mapping.

## Prompt(s)
“Adapt my Part A ETL and feature functions for Project B. Calculate equity and crypto returns separately, align precomputed crypto returns to the equity calendar, map headlines to trading days, and add validation tests.”
“Strengthen the tests so they can distinguish adjusted close from raw close, verify the Monday crypto return, and explain the six unmapped headlines.”

## What the assistant produced
Codex completed `src/etl.py` and `src/features.py` and created `tests/test_foundation.py`.
The implementation produced:
- Equity returns calculated on the equity trading calendar;
- Crypto returns calculated first on the full seven-day crypto calendar;
- a Combined panel created by aligning the precomputed crypto returns to equity trading dates;
- a headline panel that maps news to the same or next available equity trading day;  and
- validation tests covering returns, calendar treatment and headline mapping.

The cleaned datasets contained 50,300 equity rows, 14,610 crypto rows and 146,836 news rows.

## What was wrong or risky
- Adjusted-close test: The original synthetic raw close was only a fixed multiple of adjusted close, so both price series produced identical percentage returns. The test could therefore pass even if the wrong price column was used.
- Crypto calendar test: The original test only examined Friday returns, and this test did not test for weekend calendar mismatches and therefore did not prove that Crypto returns were calculated prior to alignment with the equity date.
- Headline mapping assumption: Codex initially assumed that every headline could be mapped to an equity trading day, but six headlines remained unmapped in the full dataset.

## What I changed and why
I strengthened the validation in three ways:
- I redesigned the synthetic price fixture so that adjusted close produced a return of 0.25 while raw close produced 0.50. This made the test capable of detecting use of the wrong price column.
- I added a Monday crypto test. The correct return from the full crypto calendar was 0.10, whereas aligning prices to the equity calendar before calculating returns would incorrectly produce 0.331.
- I investigated the six unmapped headlines and confirmed that all occurred after the final equity trading date of 29 December 2023. They therefore had no subsequent trading day available for mapping and were not evidence of a mapping failure.
