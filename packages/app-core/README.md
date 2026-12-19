# @confluence/app-core

App-shell primitives shared by every page: `audience-mode.mjs`
(learn/explore/research mode parsed, loaded, and saved over
injected storage with the explore default and fail-safe reads).
The former `config.ts` backend URL module was retired with the
FastAPI HTTP layer; the product makes no backend calls.

## Boundary

- **Owns**: `src/audience-mode.mjs` (+ types) — pure functions, no imports.
- **Does not own**: mode-switching UI, transport (`api-core` now
  carries only local-first type contracts), or server configuration.

## Consumption

This package is the source of truth and the only copy: the frontend
imports it via `@confluence/app-core` workspace specifiers (pnpm
Phase 3 retired the transitional sync-copy machinery — copies,
sync scripts, and parity tests — for this package).
