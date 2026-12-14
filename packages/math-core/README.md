# @confluence/math-core

Deterministic mathematics foundations kernels behind the
foundations labs: vectors/span, matrices and SVD, derivatives and
multivariable calculus, chain rule, binomial probability, Bayes,
sampling statistics, optimization contours, information theory,
and mutual information. Pure functions over plain arrays with
explicit bounds and honest degenerate-case reporting (singular
matrices, support mismatch, dependent sets).

## Boundary

- **Owns**: every module under `src/` (`*-core.mjs` + type
  declarations) — the numerical kernels only.
- **Does not own**: lab UI/workers that render these kernels, or
  the autodiff engine used by the neural lab's chain-rule lesson
  (frontend-side until its transport boundary is defined).

## Consumption

This package is the source of truth and the only copy: the frontend
imports it via `@confluence/math-core` workspace specifiers (pnpm
Phase 3 retired the transitional sync-copy machinery — copies,
sync scripts, and parity tests — for this package).
