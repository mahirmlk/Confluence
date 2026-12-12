# @confluence/api-core

Legacy API client: the typed axios surface (`api` instance plus
per-endpoint functions and response interfaces for
classification/regression/clustering metrics, datasets v2,
explanations, model autopsy, hyperparameter comparison,
benchmarks, PCA/code/assistant). This is the remaining
server-backed client surface; local-first labs route around it
through compute-core.

## Boundary

- **Owns**: `src/client.ts`. Package source imports the app-core
  config package-relatively and the generated OpenAPI types
  type-only via the frontend path; the sync script rewrites both
  to frontend forms on copy.
- **Does not own**: generated type files (`api/types.ts`,
  `api/cloud-types.ts` — regenerated in place by
  openapi-typescript scripts, so they stay frontend artifacts),
  the backend itself, or cloud-sync (storage-core). The axios
  runtime import resolves from the frontend app until the pnpm
  workspace migration declares it here — package tests therefore
  enforce parity/metadata/content invariants while runtime
  behavior is covered by frontend suites against the synced copy.

## Consumption (transition mechanism)

Same gradual pattern as the other extracted packages: this package
is the source of truth; `scripts/sync-api-core.cjs` copies the
source into `frontend/src/lib/api/client.ts` (wired into the
frontend `predev`/`prebuild`/`prestart` hooks). Parity is enforced
by tests in this package and in the frontend suite. When the pnpm
workspace migration lands, imports switch to package specifiers
and the sync copies are deleted.
