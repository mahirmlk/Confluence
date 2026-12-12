# @confluence/visualization

Shared visualization data contracts: class-color palettes and the
regression colormap (`colors.ts`), the measured line-chart contract
(`line-chart-contract.mjs` — validates raw observations, computes
domains, projects to SVG coordinates, and summarizes provenance;
invalid values are rejected, never silently replaced with zero), and
API cache/mode provenance copy (`provenance-copy.mjs`).

## Boundary

- **Owns**: `src/colors.ts`, `src/line-chart-contract.mjs`,
  `src/provenance-copy.mjs` (+ type declarations) — pure data
  functions with no imports.
- **Does not own**: React/SVG chart components (the render layer
  stays frontend-side), lab-specific metric panels, or the global
  frontend design system/tokens.

## Consumption (transition mechanism)

Same gradual pattern as the other extracted packages: this package
is the source of truth; `scripts/sync-visualization.cjs` copies
sources into `frontend/src/lib/visualization/` (wired into the
frontend `predev`/`prebuild`/`prestart` hooks). Parity is enforced
by tests in this package and in the frontend suite. When the pnpm
workspace migration lands, imports switch to package specifiers
and the sync copies are deleted.
