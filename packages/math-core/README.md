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

## Consumption (transition mechanism)

Same gradual pattern as the other extracted packages: this package
is the source of truth; `scripts/sync-math-core.cjs` copies every
file in `src/` into `frontend/src/lib/math/` (wired into the
frontend `predev`/`prebuild`/`prestart` hooks). Parity is enforced
by tests in this package and in the frontend suite. When the pnpm
workspace migration lands, imports switch to package specifiers
and the sync copies are deleted.
