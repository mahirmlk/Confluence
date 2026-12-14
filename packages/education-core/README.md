# @confluence/education-core

Authored learning explanations: decision-boundary tips for the
nine catalogued classifiers (with a safe generic fallback) and
displayed-metric explanations for accuracy/precision/recall/F1/R²/
MSE/RMSE/MAE/log-loss/confusion-matrix. The copy is precise about
weighted-multiclass semantics, units, and baselines, and every
metric explanation states that it annotates the value already
shown — it does not refit a model or recompute the evaluation.

## Boundary

- **Owns**: `src/learning-explanations.mjs` — pure lookup/string
  functions, no imports.
- **Does not own**: lab/learn UI that renders explanations, the
  Learn lesson/challenges modules (`@confluence/learn-core`), or
  metric computation itself (evaluation/compute packages).

## Consumption

This package is the source of truth and the only copy: the frontend
imports it via `@confluence/education-core` workspace specifiers (pnpm
Phase 3 retired the transitional sync-copy machinery — copies,
sync scripts, and parity tests — for this package).
