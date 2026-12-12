# @confluence/compute-core

Browser-compute runtime primitives and local capability catalogs:
dedicated-worker event binding and transition validation, runtime
asset caching, the local runtime probe (Worker/WASM readiness
canary), the bounded exact-result cache, fairness/robustness
interval metrics (Wilson intervals, PSI-style drift summaries),
the local classifier/dataset capability + budget catalogs,
pipeline holdout evaluation derivation, the guest lab
run-artifact contract (closed payload validation per lab module,
specialized-lab comparison, and model-autopsy evidence
validation/evaluation), local-first routing decisions, lab route
readiness resolution, pipeline notebook export, the local ML
worker client, the catalog-driven experiment engine registry, and
the JavaScript/Pyodide/sandbox run coordinators.

## Boundary

- **Owns**: `src/dedicated-worker-events.ts` (imports the schemas
  package's worker-contract), `src/runtime-asset-cache.ts`,
  `src/local-runtime-probe.ts`, `src/local-result-cache.ts`,
  `src/fairness-metrics.ts`, `src/robustness-metrics.ts`,
  `src/local-classifier-capabilities.ts`,
  `src/local-dataset-capabilities.ts`, `src/pipeline-evaluation.ts`,
  `src/lab-artifact-contract.ts`,
  `src/specialized-lab-comparison.ts`,
  `src/model-autopsy-artifact.ts`, `src/model-autopsy-evaluation.ts`,
  `src/local-first-routing.ts`, `src/lab-route-capability.ts`,
  `src/pipeline-notebook-export.ts`, `src/local-ml.ts`,
  `src/experiment-engine.ts`, `src/javascript-run-coordinator.ts`,
  `src/pyodide-run-coordinator.ts`, `src/sandbox-run-coordinator.ts`.
  The lab-artifact cluster imports packaged lab cores directly in
  package source; the sync script rewrites those specifiers to
  frontend-relative ones on copy. `model-autopsy-artifact.ts` and
  `local-ml.ts` also carry type-only imports of the API client's
  response types (erased at runtime; rewritten per location like
  the rest), and `lab-route-capability.ts` type-imports the lab
  registry from `@confluence/module-registry`.
- **Does not own**: the `lab-registry.cjs` shim file (its content
  is owned by `@confluence/module-registry`; the shim only
  re-exports it for frontend-relative imports), worker entrypoint
  scripts under `frontend/public/workers/`, and lab pages that
  instantiate coordinators.

## Consumption (transition mechanism)

Same gradual pattern as the other extracted packages: this package
is the source of truth; `scripts/sync-compute-core.cjs` copies
sources into `frontend/src/lib/compute/` (wired into the frontend
`predev`/`prebuild`/`prestart` hooks), rewriting cross-package
specifiers per location. Parity is enforced by
tests in this package and in the frontend suite. When the pnpm
workspace migration lands, imports switch to package specifiers
and the sync copies are deleted.
