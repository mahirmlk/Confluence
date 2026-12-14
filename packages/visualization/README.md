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

## Consumption

This package is the source of truth and the only copy: the frontend
imports it via `@confluence/visualization` workspace specifiers (pnpm
Phase 3 retired the transitional sync-copy machinery — copies,
sync scripts, and parity tests — for this package).
