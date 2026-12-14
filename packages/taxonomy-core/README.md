# @confluence/taxonomy-core

Algorithm boundary taxonomy: `BOUNDARY_TAXONOMY` maps the 13
boundary-family tags (linear, instance-based, tree-based,
margin-kernel, probabilistic, neural, boosting, centroid-based,
density-based, hierarchical, distribution-based, graph-based,
manifold) to label/color/description, with `TaxonomyTag` as the
key union type. Algorithm cards and tag filtering across labs
consume this single source so a family's color and wording cannot
drift between surfaces.

## Boundary

- **Owns**: `src/index.ts` — pure const data + derived type, no
  imports.
- **Does not own**: algorithm catalog entries themselves (lab
  registry), card/filter UI, or search indexing.

## Consumption

This package is the source of truth and the only copy: the frontend
imports it via `@confluence/taxonomy-core` workspace specifiers (pnpm
Phase 3 retired the transitional sync-copy machinery — copies,
sync scripts, and parity tests — for this package).
