# @confluence/learn-core

Learning primitives for the Learn surface: the sigmoid/logistic
lesson (curve generation, threshold classification, graded challenge,
versioned local progress) and the six guided learning paths
(definitions, validation, step-completion storage, progress math).

## Boundary

- **Owns**: `src/sigmoid-lesson.mjs`, `src/learning-paths.mjs`
  (+ type declarations) — pure deterministic functions over plain
  data and injected storage objects.
- **Does not own**: the Learn page UI, the graded-challenges module
  (`challenges.mjs` stays frontend-side because it depends on the
  retrieval corpus/core — it moves when that coupling is extracted),
  or any server state. Progress is local-only by design.

## Consumption (transition mechanism)

Same gradual pattern as the other extracted packages: this package
is the source of truth; `scripts/sync-learn-core.cjs` copies
sources into `frontend/src/lib/learn/` (wired into the frontend
`predev`/`prebuild`/`prestart` hooks). Parity is enforced by tests
in this package and in the frontend suite. When the pnpm workspace
migration lands, imports switch to package specifiers and the sync
copies are deleted.
