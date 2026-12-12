# @confluence/tools-core

Local Python code export: `generateLocalPythonCode` renders a
runnable recreation script for a seeded local classification or
regression visualization against the shared `confluence_ml`
Python core (the same code the browser worker runs), filtering
hyperparameters to each algorithm's allowed set and declining —
with a named reason users can act on — any configuration outside
the shared seeded datasets or the local export limits. Generated
code carries the honest scope note that it reproduces the local
training/display pipeline, not held-out performance.

## Boundary

- **Owns**: `src/local-python-code.mjs` (+ types) — pure string
  generation, no imports.
- **Does not own**: tool UI panels (frontend-side components), the
  optional server-side code generation path, or execution of the
  generated code.

## Consumption (transition mechanism)

Same gradual pattern as the other extracted packages: this package
is the source of truth; `scripts/sync-tools-core.cjs` copies
sources into `frontend/src/lib/tools/` (wired into the frontend
`predev`/`prebuild`/`prestart` hooks). Parity is enforced by tests
in this package and in the frontend suite. When the pnpm workspace
migration lands, imports switch to package specifiers and the sync
copies are deleted.
