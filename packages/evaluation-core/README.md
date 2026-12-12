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

## Consumption (transition mechanism)

The monorepo/pnpm migration has not happened yet (deliberate per §8.2:
"introduce boundaries gradually"). Until it does, this package is the
source of truth and the frontend copy is a generated artifact, using the
same sync pattern as the classical-ml workspace validator:

```sh
node packages/evaluation-core/scripts/sync-evaluation-core.cjs
```

`frontend/package.json` runs this sync from its `predev`/`prebuild`/
`prestart` hooks alongside the validator sync. A parity test
(`tests/evaluation-core-sync.test.mjs` in this package, mirrored by the
frontend contract test) fails if source and copy drift.

When the pnpm workspace migration lands, imports will switch to
`@confluence/evaluation-core` and the sync copy will be deleted — the
contract surface does not change.
