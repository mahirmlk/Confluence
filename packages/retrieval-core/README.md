# @confluence/retrieval-core

Local retrieval primitives for Confluence's RAG lab: deterministic
chunking with exact source offsets, BM25 with term contributions,
hashing-dense embeddings + hybrid reciprocal-rank fusion, the
user-document ingestion lifecycle (add/delete with index rebuild),
multi-query retrieval, extractive context assembly, curated-graph
traversal, a labeled deterministic lexical reranker, and extractive
cited answers with insufficient-evidence refusal.

## Boundary

- **Owns**: everything under `src/` — pure functions over plain data
  (documents, chunks, queries). No DOM, no workers, no storage.
- **Does not own**: UI panels, persistence (IndexedDB guest store),
  worker transport, or any model downloads. Embeddings here are the
  labeled hashing surrogate; a pinned neural embedding model remains
  tracked RAG work behind these same interfaces.

## Consumption (transition mechanism)

As with `@confluence/evaluation-core`, this package is the source of
truth and the frontend copies under `frontend/src/lib/retrieval/` are
generated artifacts synced by `scripts/sync-retrieval-core.cjs`
(wired into the frontend `predev`/`prebuild`/`prestart` hooks).
Parity is enforced by tests in this package and in the frontend
suite. When the deliberate pnpm-workspace migration lands, imports
switch to package specifiers and the sync copies are deleted — the
function surface does not change.
