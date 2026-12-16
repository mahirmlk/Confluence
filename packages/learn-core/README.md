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

## Consumption

This package is the source of truth and the only copy: the frontend
imports it via `@confluence/learn-core` workspace specifiers (pnpm
Phase 3 retired the transitional sync-copy machinery — copies,
sync scripts, and parity tests — for this package).
