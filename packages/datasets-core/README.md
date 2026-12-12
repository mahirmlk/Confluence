# @confluence/datasets-core

Local dataset ingestion primitives: `csv-studio.cjs` parses CSV,
TSV, generic text tables, and row-object JSON under explicit
bounds (rows/columns/cell length), profiles each column (inferred
type, missing/unique counts, numeric summaries or categories),
and detects exact target-copy columns; `csv-handoff.ts` moves a
user-picked file into a lab through a short-lived (15-minute),
same-origin IndexedDB record with strict file/target/feature
validation and one-time consumption — no server or provider is
contacted.

## Boundary

- **Owns**: `src/csv-studio.cjs` (+ types), `src/csv-handoff.ts`.
- **Does not own**: `catalog-cache.ts` (depends on API client
  types; moves with the API/database boundary), dataset catalog
  UI/upload flows, or server-side dataset storage.

## Consumption (transition mechanism)

Same gradual pattern as the other extracted packages: this package
is the source of truth; `scripts/sync-datasets-core.cjs` copies
sources into `frontend/src/lib/datasets/` (wired into the frontend
`predev`/`prebuild`/`prestart` hooks). Parity is enforced by tests
in this package and in the frontend suite. When the pnpm workspace
migration lands, imports switch to package specifiers and the sync
copies are deleted.
