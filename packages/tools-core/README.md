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

## Consumption

This package is the source of truth and the only copy: the frontend
imports it via `@confluence/tools-core` workspace specifiers (pnpm
Phase 3 retired the transitional sync-copy machinery — copies,
sync scripts, and parity tests — for this package).
