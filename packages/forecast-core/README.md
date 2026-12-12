# @confluence/forecast-core

Deterministic forecasting primitives for the forecasting lab:
seeded synthetic series generation, naive/seasonal-naive/linear-trend
baselines with a single chronological holdout, train-only seasonal
residual anomaly detection, and expanding-window walk-forward
validation with leakage-free empirical prediction intervals and
measured coverage.

## Boundary

- **Owns**: `src/baselines.mjs` and `src/walkforward.mjs` — pure
  series math over plain arrays, no DOM/worker/storage dependencies.
- **Does not own**: the forecasting lab UI or its worker transport
  (`forecasting.worker.ts` validates and dispatches into these
  functions from the frontend), artifact saving, or persistence.

## Consumption (transition mechanism)

Same gradual pattern as the other extracted packages: this package is
the source of truth; `scripts/sync-forecast-core.cjs` copies sources
into `frontend/src/lib/forecast/` (wired into the frontend
`predev`/`prebuild`/`prestart` hooks alongside the validator,
evaluation-core, retrieval-core, and agent-core syncs). Parity is
enforced by tests in this package and in the frontend suite. When
the pnpm workspace migration lands, imports switch to package
specifiers and the sync copies are deleted.
