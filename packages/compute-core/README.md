# @confluence/compute-core

Browser-compute runtime primitives and local capability catalogs:
dedicated-worker event binding and transition validation, runtime
asset caching, the local runtime probe (Worker/WASM readiness
canary), the bounded exact-result cache, fairness/robustness
interval metrics (Wilson intervals, PSI-style drift summaries),
the local classifier/dataset capability + budget catalogs,
pipeline holdout evaluation derivation, and the guest lab
run-artifact contract (closed payload validation per lab module,
specialized-lab comparison, and model-autopsy evidence
validation/evaluation).

## Boundary

- **Owns**: `src/dedicated-worker-events.ts` (imports the schemas
  package's worker-contract), `src/runtime-asset-cache.ts`,
  `src/local-runtime-probe.ts`, `src/local-result-cache.ts`,
  `src/fairness-metrics.ts`, `src/robustness-metrics.ts`,
  `src/local-classifier-capabilities.ts`,
  `src/local-dataset-capabilities.ts`, `src/pipeline-evaluation.ts`,
  `src/lab-artifact-contract.ts`,
  `src/specialized-lab-comparison.ts`,
  `src/model-autopsy-artifact.ts`, `src/model-autopsy-evaluation.ts`.
  The lab-artifact cluster imports packaged lab cores directly in
  package source; the sync script rewrites those specifiers to
  frontend-relative ones on copy. `model-autopsy-artifact.ts` also
  carries a type-only import of the API client's autopsy response
  types (erased at runtime; rewritten per location like the rest).
- **Does not own** (yet): run coordinators and the experiment engine
  (they bind worker transports and the lab registry), the local-ml
  client, `local-first-routing`, `lab-route-capability`
  (type-coupled to the frontend lab registry), and the notebook
  export module. Those extract after their registry couplings are
  resolved.

## Consumption (transition mechanism)

Same gradual pattern as the other extracted packages: this package
is the source of truth; `scripts/sync-compute-core.cjs` copies
sources into `frontend/src/lib/compute/` (wired into the frontend
`predev`/`prebuild`/`prestart` hooks), rewriting the one
worker-contract specifier per location. Parity is enforced by
tests in this package and in the frontend suite. When the pnpm
workspace migration lands, imports switch to package specifiers
and the sync copies are deleted.
