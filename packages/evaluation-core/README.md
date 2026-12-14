# @confluence/evaluation-core

Versioned evaluation contracts: immutable classification suites, runs,
summary derivation, run comparison, and regression gates. This package is
the first extraction under UPDATE.md §8.2 (target layout:
`packages/evaluation-core/` — domain metrics and suite adapters).

## Boundary

- **Owns**: `src/evaluation-suite.ts` — the suite/run contract types,
  `createEvaluationSuite`, `createEvaluationRun`, `deriveEvaluationSummary`,
  `compareEvaluationRuns`, `evaluateRegressionGate`, and their limits.
- **Does not own**: domain adapters (e.g. Model Autopsy case-ledger
  adaptation stays in `frontend/src/lib/compute/model-autopsy-evaluation.ts`
  until its own extraction), UI, storage, or worker transport.

## Consumption

This package is the source of truth and the only copy: the frontend
imports it via `@confluence/evaluation-core` workspace specifiers (pnpm
Phase 3 retired the transitional sync-copy machinery — copies,
sync scripts, and parity tests — for this package).
