# AGENTS.md - Project B Codex Instructions

These are the active project instructions for Codex in this Project B folder.
The project brief is `PROJECT_BRIEF.md`; the supplied project context is in
`context/`.

## Scope and Boundaries

- Inspect and modify only this Project B folder and my own
  `../z5650890_projectA` folder.
- Never inspect another student's folder.
- Preserve the `context/` folder unchanged.
- Do not create, complete, or modify AI prompt logs unless I explicitly ask.
- Record important prompts, AI mistakes, validation checks, student decisions,
  and corrections under `ai/` when I ask for log updates.
- Treat report analysis and economic interpretation as student-authored work
  that requires my review and rewriting.

## Data and Security

- Load raw data only through `src/data_access.py`.
- Never commit raw Parquet data, cached raw datasets, credentials, or secrets.
- Reuse Part A code only after checking and adapting it for Project B.

## Portfolio and Backtest Rules

- Compute crypto returns on the crypto calendar before aligning them to the
  equity calendar.
- Enforce walk-forward out-of-sample testing with no look-ahead bias.
- Use only information available before each rebalance date.
- Lag sentiment by at least one equity trading day before using it for an
  investment decision.

## Reproducibility and Runtime Rules

- Generate all required artifacts reproducibly through `scripts/run_part_b.py`.
- Make `streamlit_app.py` read precomputed results rather than running VADER,
  optimisation, or backtests at application runtime.
- Never invent results or claim that a test passed without actually running it.

## Validation Expectations

Add assertions and tests for:

- dates and calendar alignment
- portfolio weights
- annualisation
- missing data
- optimiser convergence
- required output files

Before reporting completion, state what was changed, what was not changed, and
which checks were actually run.
