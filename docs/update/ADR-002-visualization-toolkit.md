# ADR-002: Visualization toolkit — Canvas2D + SVG/HTML, no chart-library adoption yet

- **Status:** Accepted for the current shipped lab set; revisit triggers recorded below.
- **Date:** 2026-12-18
- **Requirements:** VIS-03, VIS-04, ARCH-01 (§8.1 visualization row).

## Context

UPDATE.md §4.4 requires a composable visualization toolkit and §8.1 names the stack as "Existing Canvas2D and Three.js/R3F; D3 or Plotly where necessary; React Flow graphs; KaTeX formulas". Every shipped lab currently renders with three mechanisms: Canvas2D (dense decision surfaces, grids, training curves), inline SVG/HTML (accessible diagrams, small charts, heatmaps, tables — also the exportable figure format), and Three.js/R3F (the optional 3D decision view in `/app`, now lazy-loaded). KaTeX is the shared math renderer. The validated line-series contract and `--data-*` theme tokens (with the shared `resolveCssVarsInSvg` export resolver) already unify color, dark-mode, and export behavior across labs.

## Decision

1. **Canvas2D stays the dense-plot renderer.** Decision surfaces, contour grids, and per-epoch curves need per-pixel control and are already exercised by parity/contract suites; a chart library would re-implement the same pixels behind another API.
2. **SVG/HTML stays the accessible-diagram and export renderer.** DOM/SVG charts inherit focus, screen-reader text, and keyboard interaction for free, and serialize directly to the downloadable figure formats the VIS-01 contract requires.
3. **Three.js remains view-only and lazy.** It loads only when the 3D view is opened (`next/dynamic`, `ssr: false`) and never on the homepage or initial `/app` bundle.
4. **No D3/Plotly/ECharts/React Flow adoption at this time.** None of the shipped modules needs general plotting grammar, remote data-bound dashboards, or a node-graph editor beyond the typed pipeline/agent builders already implemented with validated forms/graphs. Adding a library now would increase bundle size and duplicate accessibility work (tooltips, tables, reduced-motion) that the current primitives already provide.
5. **KaTeX is the single math renderer** for all labs (already the case after the VIS-01 sweep).

## Revisit triggers

Adopt a library only when a shipped requirement demonstrably exceeds the current primitives, measured rather than assumed:

- A graph surface needs free-form node dragging/connecting at a scale the typed builders cannot express (candidate: React Flow for a future visual DAG editor, ML-01 gap).
- A chart needs linked brushing, streaming updates, or data volumes where Canvas2D/SVG profiling shows frame-time or memory budgets (§10.3) being missed.
- The planned visual-regression gallery (VIS-04 gap) needs a shared chart harness that tabular DOM snapshots cannot provide.

## Consequences

- Bundle stays lean: homepage and `/app` initial loads exclude chart-library weight; the only heavyweight renderer (Three.js) is split behind an explicit user action.
- Every lab keeps one export story (SVG serialization with theme-variable resolution) and one accessibility story (DOM text/tables first, canvas as enhancement).
- The chart-library decision required by VIS-04 is now recorded with explicit revisit triggers instead of remaining an open question.
