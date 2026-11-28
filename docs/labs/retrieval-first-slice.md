# Retrieval Lab — first vertical slice

Route: `/labs/retrieval`

Requirement IDs: RAG-01, RAG-02, RAG-04, COMPUTE-01, VIS-01/02/04, SEC-01, QA-01.

## What runs

The route builds a deterministic, in-memory index from five short original Confluence-authored teaching sections. It chunks each section with a whitespace-aware fixed character window, retains `[start, end)` offsets into the source string, tokenizes with Unicode-aware normalized lexical tokens, and ranks the best chunk per source section using BM25. Filters are applied before term document frequencies and average chunk length are computed. The UI exposes exact term-frequency, document-frequency, inverse-frequency and contribution values for every ranked source. Search and evaluation run in the browser and do not call the application API, load a model, upload a corpus or generate an answer.

The four authored guided questions have binary source-level relevance labels. Precision@k uses `k` as its denominator, recall@k uses the full labeled relevant-source set, MRR uses the first relevant source rank, and nDCG@k uses binary gain with logarithmic rank discount. The denominator remains fixed when a topic filter hides labeled evidence, so the lost recall is visible. Custom queries have no labels and show no evaluation metrics.

## Method and tests

BM25 is implemented in [`frontend/src/lib/retrieval/core.mjs`](../../frontend/src/lib/retrieval/core.mjs):

```text
idf(t) = ln(1 + (N - df(t) + 0.5) / (df(t) + 0.5))
score(q,d) = Σ idf(t) · tf(t,d)(k1 + 1)
                 / (tf(t,d) + k1(1 - b + b · |d| / avgdl))
```

`N` is the filtered chunk count; `df` is the number of filtered chunks containing the term; `|d|` and `avgdl` count normalized lexical tokens. The default is `k1=1.2`, `b=0.75`. Ties are deterministic by source ID and offset. Zero-score candidates are omitted. Search returns no more than one result per source section; the selected result is the best-scoring chunk in that source.

Run the pure numerical tests with:

```powershell
node --test frontend/tests/retrieval-core.test.mjs
```

The suite checks Unicode tokenization, deterministic offsets and overlaps, invalid bounds, a hand-calculated BM25/IDF example, filter scope, no-hit behavior, all four guided evaluation fixtures, and empty-label handling.

## Data, privacy, and limits

The included texts were written for this lab; no third-party corpus, embedding model, or licensed data asset is bundled. The query input is capped at 240 characters. This route currently offers only the authored corpus. It does not ingest uploads, produce embeddings, implement recursive/semantic splitting, rerank, construct a token-limited prompt, invoke a model, or claim generated-answer quality. A topic filter is a candidate selector, not an authorization boundary. Source offsets are UTF-16 code-unit positions into the included string version. The current content requires project-owner license review before broader redistribution.

This is a retrieval-only slice; answer generation is deliberately absent, not simulated. Further work remains for private local document ingestion, dense/hybrid retrieval, context-budget assembly, citation validation, deletion/cache invalidation, and real browser/accessibility evidence.
