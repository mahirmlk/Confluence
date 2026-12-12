# @confluence/embeddings-core

Hand-authored teaching embeddings: 22 words described by 10
semantic features (living, mammal, bird, aquatic, flies, big,
wheeled, edible, sweet, dangerous), with vector validation,
cosine/dot/euclidean/pearson metrics, k-nearest neighbors under
each metric, and a PCA-style 2D projection with explained-variance
reporting.

Honesty boundary: these are **authored feature vectors, not a
pretrained model** — the model card (`EMBEDDING_MODEL_CARD`) says so
in the data itself. A future pretrained embedding path would sit
behind these same interfaces; nothing here claims learned
representations.

## Boundary

- **Owns**: `src/authored-embeddings.mjs` (+ types) — pure data and
  math, no imports.
- **Does not own**: the embedding explorer UI (frontend-side) or any
  pretrained-model loading path (tracked LLM work).

## Consumption (transition mechanism)

Same gradual pattern as the other extracted packages: this package
is the source of truth; `scripts/sync-embeddings-core.cjs` copies
sources into `frontend/src/lib/embeddings/` (wired into the frontend
`predev`/`prebuild`/`prestart` hooks). Parity is enforced by tests
in this package and in the frontend suite. When the pnpm workspace
migration lands, imports switch to package specifiers and the sync
copies are deleted.
