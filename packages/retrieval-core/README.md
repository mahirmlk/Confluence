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

## Consumption

This package is the source of truth and the only copy: the frontend
imports it via `@confluence/retrieval-core` workspace specifiers (pnpm
Phase 3 retired the transitional sync-copy machinery — copies,
sync scripts, and parity tests — for this package).
