# @confluence/compute-core

Browser-compute runtime primitives and local capability catalogs:
dedicated-worker event binding and transition validation, runtime
asset caching, the local runtime probe (Worker/WASM readiness
canary), the bounded exact-result cache, fairness/robustness
interval metrics (Wilson intervals, PSI-style drift summaries),
the local classifier/dataset capability + budget catalogs, and
pipeline holdout evaluation derivation.

## Boundary

- **Owns**: `src/dedicated-worker-events.ts` (imports the schemas
  package's worker-contract), `src/runtime-asset-cache.ts`,
  `src/local-runtime-probe.ts`, `src/local-result-cache.ts`,
  `src/fairness-metrics.ts`, `src/robustness-metrics.ts`,
  `src/local-classifier-capabilities.ts`,
  `src/local-dataset-capabilities.ts`, `src/pipeline-evaluation.ts`.
- **Does not own** (yet): run coordinators and the experiment engine
  (they bind worker transports and the lab registry), the local-ml
  client, `local-first-routing`, and `lab-route-capability`
  (type-coupled to the frontend lab registry), plus model-autopsy
  and notebook-export modules. Those extract after their registry
  couplings are resolved.

## Consumption (transition mechanism)

Same gradual pattern as the other extracted packages: this package
is the source of truth; `scripts/sync-compute-core.cjs` copies
sources into `frontend/src/lib/compute/` (wired into the frontend
`predev`/`prebuild`/`prestart` hooks), rewriting the one
worker-contract specifier per location. Parity is enforced by
tests in this package and in the frontend suite. When the pnpm
workspace migration lands, imports switch to package specifiers
and the sync copies are deleted.
