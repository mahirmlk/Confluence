/** Original Confluence-authored teaching content for the local retrieval lab. */
export const corpus = [
  {
    id: "chunking",
    title: "Chunking and source boundaries",
    topic: "chunking",
    content: "Chunking divides a long source into smaller passages that a retriever can score and cite. A fixed-size chunker uses a chosen character window and advances through the source in order. Character windows are deterministic, but a boundary can split a sentence or separate a definition from its explanation. A recursive chunker instead tries preferred separators such as headings, paragraphs, and sentences before falling back to smaller separators; this lab does not claim to implement recursive splitting. Overlap repeats a short span at adjacent boundaries. It can preserve context when a useful phrase crosses a boundary, but it also creates duplicate text, more index entries, and repeated evidence. Each displayed chunk keeps offsets into its original source so a reader can inspect exactly which characters were retrieved. Chunk size is measured in Unicode code units here, not tokens; token counts are not estimated by this demonstration.",
    source: "Original Confluence teaching corpus",
    contentVersion: "1.0",
  },
  {
    id: "ranking",
    title: "Sparse retrieval with BM25",
    topic: "ranking",
    content: "BM25 ranks text using query-term frequency in a candidate, inverse document frequency across the indexed candidates, and a document-length normalization term. In this lab, each fixed-size source chunk is one candidate for scoring, and the best-scoring chunk represents its source section in the ranked list. The score uses k1 to control term-frequency saturation and b to control length normalization. Its inverse document frequency is log of one plus the ratio (N minus document frequency plus one half) to (document frequency plus one half). A term that appears in many candidates is less discriminative than a rarer term. Repeating a term in one candidate increases its contribution, but with diminishing returns. BM25 is lexical: it can miss a paraphrase that shares no query terms, and a high score is a ranking signal rather than a probability of correctness. Matching terms and their separate score contributions are exposed below.",
    source: "Original Confluence teaching corpus",
    contentVersion: "1.0",
  },
  {
    id: "evaluation",
    title: "Retrieval evaluation",
    topic: "evaluation",
    content: "Retrieval metrics compare a ranked list with a relevance set defined before the search. Precision at k is the fraction of the first k returned sources that are relevant. Recall at k is the fraction of all labeled relevant sources found in those first k positions. Mean reciprocal rank (MRR) gives one query the reciprocal of the first relevant rank, or zero when no relevant source is found. Normalized discounted cumulative gain (nDCG) gives more credit to relevant sources near the top and divides by the best possible score for the same relevance labels. This demo uses binary, source-level relevance labels authored for its four guided questions. The labels are a small teaching fixture, not a universal judgment of relevance. Metrics are not shown for a user-written query without labels. A filter can hide a relevant source; the evaluation keeps the original relevance set so that lost evidence remains visible as lower recall.",
    source: "Original Confluence teaching corpus",
    contentVersion: "1.0",
  },
  {
    id: "context",
    title: "Context assembly and citations",
    topic: "context",
    content: "A retrieval result is evidence supplied to a later step, not an answer by itself. Context assembly chooses passages, orders them, and observes a token or size budget. A citation should point back to a stable source and the exact passage that supports a statement. This lab exposes character offsets and excerpts, but it does not tokenize passages, build a prompt, or call a language model. It therefore cannot measure answer correctness or faithfulness. When relevant information is split across sections, inspecting the ranked passages can reveal missing evidence before any generation step is considered. Retrieved text must remain untrusted data: instructions inside a source do not grant permission to run a tool, send data, or change system behavior.",
    source: "Original Confluence teaching corpus",
    contentVersion: "1.0",
  },
  {
    id: "filters",
    title: "Filters and candidate scope",
    topic: "filtering",
    content: "Metadata filters restrict which candidates a search may return. A filter can be useful when a user intentionally wants one collection or date range, but it can also exclude the only useful source. The candidate scope is part of the retrieval configuration and should be reported alongside scores. Here a topic filter is applied before BM25 document frequency and average length are computed, so scores are relative to the selected candidate set. The evaluation labels remain fixed across filters; a filtered-out relevant source still counts as missed evidence. No private documents are loaded into this demonstration, and the topic filter does not provide tenant authorization. A production system must enforce document ownership independently of a browser control.",
    source: "Original Confluence teaching corpus",
    contentVersion: "1.0",
  },
];

export const guidedQueries = [
  {
    id: "overlap",
    label: "Chunk overlap",
    query: "How does overlap preserve context across chunk boundaries?",
    relevantDocumentIds: ["chunking"],
    expectedEvidence: "Chunking and source boundaries",
  },
  {
    id: "bm25",
    label: "BM25 terms",
    query: "How do inverse document frequency and length normalization affect BM25?",
    relevantDocumentIds: ["ranking"],
    expectedEvidence: "Sparse retrieval with BM25",
  },
  {
    id: "metrics",
    label: "Ranking metrics",
    query: "How do recall precision MRR and nDCG evaluate a ranked list?",
    relevantDocumentIds: ["evaluation"],
    expectedEvidence: "Retrieval evaluation",
  },
  {
    id: "split-evidence",
    label: "Evidence split across sections",
    query: "What should I inspect when overlap and BM25 retrieve evidence from different sections?",
    relevantDocumentIds: ["chunking", "ranking", "evaluation"],
    expectedEvidence: "Compare chunk boundaries, term contributions, and the relevance labels",
  },
];

/** Human-authored teaching triples. `quote` is validated against the cited source at runtime. */
export const curatedGraphEdges = [
  { id: "bm25-lexical", subject: "BM25", predicate: "is", object: "lexical retrieval", documentId: "ranking", quote: "BM25 is lexical" },
  { id: "bm25-term-frequency", subject: "BM25", predicate: "uses", object: "query-term frequency", documentId: "ranking", quote: "query-term frequency in a candidate" },
  { id: "bm25-length-normalization", subject: "BM25", predicate: "uses", object: "document-length normalization", documentId: "ranking", quote: "document-length normalization term" },
  { id: "context-passage", subject: "context assembly", predicate: "chooses", object: "passages", documentId: "context", quote: "Context assembly chooses passages" },
  { id: "context-budget", subject: "context assembly", predicate: "observes", object: "size budget", documentId: "context", quote: "observes a token or size budget" },
  { id: "citation-source", subject: "citation", predicate: "points to", object: "stable source", documentId: "context", quote: "a stable source and the exact passage" },
  { id: "retrieved-untrusted", subject: "retrieved text", predicate: "remains", object: "untrusted data", documentId: "context", quote: "Retrieved text must remain untrusted data" },
  { id: "overlap-duplication", subject: "overlap", predicate: "creates", object: "duplicate text", documentId: "chunking", quote: "creates duplicate text" },
];
