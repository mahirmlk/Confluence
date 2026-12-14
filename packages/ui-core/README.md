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

## Consumption

This package is the source of truth and the only copy: the frontend
imports it via `@confluence/ui-core` workspace specifiers (pnpm
Phase 3 retired the transitional sync-copy machinery — copies,
sync scripts, and parity tests — for this package).
