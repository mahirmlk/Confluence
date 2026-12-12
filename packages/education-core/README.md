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

## Consumption (transition mechanism)

Same gradual pattern as the other extracted packages: this package
is the source of truth; `scripts/sync-education-core.cjs` copies
sources into `frontend/src/lib/education/` (wired into the frontend
`predev`/`prebuild`/`prestart` hooks). Parity is enforced by tests
in this package and in the frontend suite. When the pnpm workspace
migration lands, imports switch to package specifiers and the sync
copies are deleted.
