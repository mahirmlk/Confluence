# @confluence/ui-core

Shared UI primitives: `store.ts` (the algorithm catalog —
`ALGORITHMS` with family/taxonomy/complexity metadata — plus the
zustand workspace selection store) and `useIsMobile.ts` (the
breakpoint hook with SSR-safe initial state and matchMedia
subscription).

## Boundary

- **Owns**: `src/store.ts`, `src/useIsMobile.ts`.
- **Does not own**: React components/pages, the design system
  (frontend styles/tokens), or lab-specific panels. Runtime
  imports (`zustand`, `react`) are identical in both locations and
  resolve from the frontend app until the pnpm workspace migration
  declares them here — which is why this package's tests enforce
  sync parity/metadata and content invariants while runtime
  behavior is covered by the frontend suites against the synced
  copies.

## Consumption (transition mechanism)

Same gradual pattern as the other extracted packages: this package
is the source of truth; `scripts/sync-ui-core.cjs` copies sources
into `frontend/src/lib/store/index.ts` and
`frontend/src/lib/hooks/useIsMobile.ts` (wired into the frontend
`predev`/`prebuild`/`prestart` hooks). Parity is enforced by tests
in this package and in the frontend suite. When the pnpm workspace
migration lands, imports switch to package specifiers and the sync
copies are deleted.
