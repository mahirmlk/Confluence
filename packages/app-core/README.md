# @confluence/app-core

App-shell primitives shared by every page: `audience-mode.mjs`
(learn/explore/research mode parsed, loaded, and saved over
injected storage with the explore default and fail-safe reads) and
`config.ts` (centralized backend URLs — `API_URL` derived solely
from `NEXT_PUBLIC_API_URL` with the localhost development default,
`WS_URL` derived by scheme swap; never hardcoded per call site).

## Boundary

- **Owns**: `src/audience-mode.mjs` (+ types), `src/config.ts` —
  pure functions/constants, no imports.
- **Does not own**: mode-switching UI, API transport (`api-core`),
  generated OpenAPI type files (regenerated in place by
  openapi-typescript scripts), or server configuration.

## Consumption (transition mechanism)

Same gradual pattern as the other extracted packages: this package
is the source of truth; `scripts/sync-app-core.cjs` copies sources
into `frontend/src/lib/` (wired into the frontend
`predev`/`prebuild`/`prestart` hooks). Parity is enforced by tests
in this package and in the frontend suite. When the pnpm workspace
migration lands, imports switch to package specifiers and the sync
copies are deleted.
