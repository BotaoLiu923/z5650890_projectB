# Prompt log - Streamlit interface validation

## What I wanted
I wanted to build and manually validate an investor-facing Streamlit app that reads only precomputed Project B artifacts.

## Prompt(s)
“Build the four required Streamlit workflows using only the saved results.”
“Correct the displayed dollar amounts and investigate why the sentiment charts are obscured.”

## What the assistant produced
Codex built the fund comparison, fact sheet, allocation builder and sentiment analytics pages, together with automated application tests.

## What was wrong or risky
Manual browser testing revealed two presentation problems that were not obvious from the underlying calculations:
- Allocation formatting: the allocation table displayed a formatting expression instead of evaluated dollar amounts, so the numerical result existed but was not presented correctly to the user.
- Sentiment-chart rendering: the stacked sentiment visualisation produced a white block that obscured the lower plots and date labels, making part of the analysis difficult to read.

These were interface rather than modelling errors, but they directly affected whether an investor could understand and use the app outputs.

## What I changed and why
I identified both issues through manual browser testing rather than relying only on the automated application tests.
- I corrected the currency formatting so that the Allocation Builder displayed the calculated dollar amounts rather than the formatting expression.
- I rebuilt the sentiment charts as separate, non-overlapping facets so that the plots and date labels remained visible.
- I then manually checked all four application pages and confirmed that the main controls, tables and charts worked correctly in the browser.
