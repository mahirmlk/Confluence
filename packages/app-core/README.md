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

## Consumption

This package is the source of truth and the only copy: the frontend
imports it via `@confluence/app-core` workspace specifiers (pnpm
Phase 3 retired the transitional sync-copy machinery — copies,
sync scripts, and parity tests — for this package).
