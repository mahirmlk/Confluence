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

## Consumption

This package is the source of truth and the only copy: the frontend
imports it via `@confluence/forecast-core` workspace specifiers (pnpm
Phase 3 retired the transitional sync-copy machinery — copies,
sync scripts, and parity tests — for this package).
