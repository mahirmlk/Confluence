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

## Consumption (transition mechanism)

Same gradual pattern as the other extracted packages: this package
is the source of truth; `scripts/sync-taxonomy-core.cjs` copies
the source into `frontend/src/lib/taxonomy/index.ts` (wired into
the frontend `predev`/`prebuild`/`prestart` hooks). Parity is
enforced by tests in this package and in the frontend suite. When
the pnpm workspace migration lands, imports switch to package
specifiers and the sync copies are deleted.
