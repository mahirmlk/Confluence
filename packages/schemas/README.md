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

## Consumption (transition mechanism)

Same gradual pattern as the other extracted packages: this package
is the source of truth; `scripts/sync-schemas.cjs` copies sources
into `frontend/src/lib/compute/` (wired into the frontend
`predev`/`prebuild`/`prestart` hooks). Parity is enforced by tests
in this package and in the frontend suite. When the pnpm workspace
migration lands, imports switch to package specifiers and the sync
copies are deleted.
