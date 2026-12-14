# @confluence/storage-core

Local workspace storage: `guest-runs.ts` owns guest projects,
experiments, run drafts, and snapshots (schema-versioned,
byte-budgeted, with lineage and CSV/notebook/Python export
rendering); `storage-errors.ts` translates browser quota/abort
failures into actionable guidance without ever evicting user data;
`guest-run-svg.ts` renders run evidence as SVG using the shared
visualization palettes; `grounded-copilot.mjs` answers questions
deterministically from a saved guest run (no model, no network —
provenance stated in its own output); and `cloud-sync.ts` is the
private cloud-sync client contract (fail-closed when no cloud base
URL is configured, typed request errors, manifest shapes).

## Boundary

- **Owns**: `src/guest-runs.ts`, `src/guest-run-svg.ts`,
  `src/grounded-copilot.mjs` (+ types), `src/cloud-sync.ts`,
  `src/storage-errors.ts`. Cross-package imports (compute-core
  catalogs + lab-artifact contract, schemas envelope, datasets
  handoff, visualization colors) are expressed package-relatively
  in source and rewritten to frontend-relative specifiers by the
  sync script; `cloud-sync`'s type-only import of generated cloud
  API types follows the same per-location rule.
- **Does not own**: workspace/run-library UI (frontend-side), the
  IndexedDB persistence layer itself (frontend guest-store),
  server-side cloud storage, or API client transport.

Note: `CloudRequestError` uses explicit fields rather than
TypeScript parameter properties so the module also loads under
Node's strip-types runtime (behavior identical).

## Consumption

This package is the source of truth and the only copy: the frontend
imports it via `@confluence/storage-core` workspace specifiers (pnpm
Phase 3 retired the transitional sync-copy machinery — copies,
sync scripts, and parity tests — for this package).
