# Prompt log - Streamlit interface validation

## What I wanted
I wanted to build and manually validate an investor-facing Streamlit app that reads only precomputed Project B artifacts.

## Prompt(s)
“Build the four required Streamlit workflows using only the saved results.”
“Correct the displayed dollar amounts and investigate why the sentiment charts are obscured.”

## What the assistant produced
Codex built the fund comparison, fact sheet, allocation builder and sentiment analytics pages, together with automated application tests.

## What was wrong or risky
The allocation table initially displayed a formatting expression instead of evaluated dollar amounts. The stacked sentiment chart also rendered with a white block that hid lower plots and date labels.

## What I changed and why
I identified both problems through manual browser testing. The currency formatting was corrected and the sentiment charts were rebuilt as separate, non-overlapping facets with visible dates. I then checked all four app pages and confirmed that the main controls, tables and charts worked correctly.
