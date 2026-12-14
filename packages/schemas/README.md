# @confluence/schemas

Shared contract schemas for local compute: the experiment event
protocol (`worker-contract.ts` — schema/protocol versions, runtime
provenance shapes) and the portable run-artifact envelope
(`run-artifact-envelope.ts` — versioned envelope creation/validation
used by every saved lab artifact).

## Boundary

- **Owns**: `src/worker-contract.ts`, `src/run-artifact-envelope.ts`
  — pure types and pure validation/serialization helpers, no imports.
- **Does not own**: `lab-artifact-contract.ts` (now owned by
  `@confluence/compute-core`, which imports this package's
  envelope), worker transports, coordinators, or UI. Zod-based
  cloud schemas live with the API package boundary when that
  extraction lands.

## Consumption

This package is the source of truth and the only copy: the frontend
imports it via `@confluence/schemas` workspace specifiers (pnpm
Phase 3 retired the transitional sync-copy machinery — copies,
sync scripts, and parity tests — for this package).
