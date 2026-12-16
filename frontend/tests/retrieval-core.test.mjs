import test from "node:test";
import assert from "node:assert/strict";
import { assembleContext, buildChunkIndex, buildQueryVariants, chunkDocument, countByteTokens, evaluateRetrieval, extractiveSentences, getIndexStats, retrieveMultiQuery, searchBM25, tokenize, traverseCuratedGraph } from "@confluence/retrieval-core/core";
import { corpus, curatedGraphEdges, guidedQueries } from "@confluence/retrieval-core/corpus";

const sample = {
  id: "sample", title: "Sample", topic: "chunking", source: "test", contentVersion: "1",
  content: "Alpha beta gamma delta epsilon zeta eta theta iota kappa lambda mu nu xi omicron pi rho sigma tau upsilon. ".repeat(5),
};

test("tokenize normalizes case and keeps Unicode letters and numbers", () => {
  assert.deepEqual(tokenize("BM25, naïve Search 42"), ["bm25", "naïve", "search", "42"]);
  assert.deepEqual(tokenize(" … "), []);
});

test("chunking is deterministic, bounded, overlapping, and preserves exact source offsets", () => {
  const first = chunkDocument(sample, { size: 120, overlap: 24 });
  const second = chunkDocument(sample, { size: 120, overlap: 24 });
  assert.deepEqual(first, second);
  assert.ok(first.length > 1);
  for (const chunk of first) {
    assert.equal(chunk.text, sample.content.slice(chunk.start, chunk.end));
    assert.ok(chunk.end > chunk.start);
    assert.ok(chunk.text.length <= 120);
    assert.ok(chunk.start === 0 || sample.content[chunk.start - 1] === " ");
    assert.ok(chunk.end === sample.content.length || sample.content[chunk.end] === " ");
  }
  assert.throws(() => chunkDocument(sample, { size: 120, overlap: 120 }), RangeError);
  assert.throws(() => chunkDocument(sample, { size: 100, overlap: 0 }), RangeError);
});

test("BM25 scores match a hand-calculated IDF and length-normalized term contribution", () => {
  const chunks = [
    { ...sample, id: "a", documentId: "a", text: "apple", length: 1, start: 0, end: 5 },
    { ...sample, id: "b", documentId: "b", text: "apple pear", length: 2, start: 0, end: 10 },
    { ...sample, id: "c", documentId: "c", text: "pear", length: 1, start: 0, end: 4 },
  ];
  const { results, candidates } = searchBM25(chunks, "apple", { topK: 3 });
  const idf = Math.log1p((3 - 2 + 0.5) / (2 + 0.5));
  const normalization = 1.2 * (1 - 0.75 + 0.75 * (1 / (4 / 3)));
  assert.equal(candidates, 3);
  assert.deepEqual(results.map((result) => result.chunk.documentId), ["a", "b"]);
  assert.ok(Math.abs(results[0].score - (idf * (1 * (1.2 + 1)) / (1 + normalization))) < 1e-12);
  assert.equal(results[0].contributions[0].term, "apple");
  assert.equal(results[0].contributions[0].documentFrequency, 2);
  assert.equal(results[0].contributions[0].termFrequency, 1);
});

test("BM25 filter changes candidate scope, and unmatched terms return no fabricated hits", () => {
  const chunks = buildChunkIndex(corpus, { size: 620, overlap: 80 });
  const all = searchBM25(chunks, "BM25", { topic: "all", topK: 5 });
  const filtered = searchBM25(chunks, "BM25", { topic: "chunking", topK: 5 });
  assert.ok(all.candidates > filtered.candidates);
  assert.ok(all.results.some((result) => result.chunk.documentId === "ranking"));
  assert.ok(filtered.results.every((result) => result.chunk.topic === "chunking"));
  assert.deepEqual(searchBM25(chunks, "quuxrarexyz").results, []);
  assert.deepEqual(searchBM25(chunks, "   ").queryTerms, []);
});

test("guided query labels produce bounded source-level precision, recall, MRR and nDCG", () => {
  const chunks = buildChunkIndex(corpus, { size: 420, overlap: 60 });
  const outcomes = new Map();
  for (const query of guidedQueries) {
    const results = searchBM25(chunks, query.query, { topK: 5 }).results;
    const metrics = evaluateRetrieval(results, query.relevantDocumentIds, 5);
    assert.ok(metrics);
    outcomes.set(query.id, { results, metrics });
    for (const value of [metrics.precisionAtK, metrics.recallAtK, metrics.reciprocalRank, metrics.ndcgAtK]) {
      assert.ok(value >= 0 && value <= 1);
    }
  }
  for (const [queryId, outcome] of outcomes) {
    assert.ok(outcome.metrics.recallAtK > 0, `${queryId} retrieves at least one labeled source`);
    assert.equal(outcome.results[0].chunk.documentId, guidedQueries.find((query) => query.id === queryId).relevantDocumentIds[0]);
  }
  const split = outcomes.get("split-evidence");
  assert.equal(split.metrics.recallAtK, 1);
  assert.equal(split.metrics.relevantRetrieved, 3);
  const stats = getIndexStats(chunks, corpus);
  assert.ok(stats.sourceCharacters > 0);
  assert.ok(stats.indexedCharacters >= stats.sourceCharacters);
  assert.ok(stats.duplicationPercent > 0);
});

test("evaluation is explicitly unavailable without labels and keeps filtered evidence in its denominator", () => {
  assert.equal(evaluateRetrieval([], [], 3), null);
  const results = [];
  const metrics = evaluateRetrieval(results, ["chunking", "ranking"], 2);
  assert.deepEqual(metrics, {
    precisionAtK: 0,
    recallAtK: 0,
    reciprocalRank: 0,
    ndcgAtK: 0,
    relevantRetrieved: 0,
    relevantTotal: 2,
  });
});

test("query decomposition and reciprocal-rank fusion are deterministic and bounded", () => {
  assert.deepEqual(buildQueryVariants("How does chunking help and where is citation evidence?"), [
    { query: "How does chunking help and where is citation evidence?", reason: "Original query" },
    { query: "how does chunking help and where is citation evidence passage", reason: "Curated lexical expansion: chunking → passage" },
    { query: "How does chunking help", reason: "Deterministic clause decomposition" },
    { query: "where is citation evidence", reason: "Deterministic clause decomposition" },
  ]);
  const index = buildChunkIndex(corpus, { size: 420, overlap: 60 });
  const first = retrieveMultiQuery(index, "How do BM25 and context assembly handle a budget?", { topK: 5 });
  const second = retrieveMultiQuery(index, "How do BM25 and context assembly handle a budget?", { topK: 5 });
  assert.deepEqual(first, second);
  assert.ok(first.results.length > 0);
  assert.ok(first.results.every((result) => result.fusionScore > 0 && result.matchedQueries.length > 0));
  assert.throws(() => buildQueryVariants("query", { maxQueries: 9 }), RangeError);
});

test("byte-token accounting is exact for the named UTF-8 demo tokenizer", () => {
  assert.equal(countByteTokens("abc"), 3);
  assert.equal(countByteTokens("é"), 2);
  assert.equal(countByteTokens("🧪"), 4);
});

test("extractive selection keeps exact original sentence offsets", () => {
  const document = { id: "sentences", title: "Sentences", topic: "x", source: "fixture", contentVersion: "1", content: "Alpha is unrelated. BM25 uses term frequency. Ranking uses evidence." };
  const chunk = { id: "sentences:0", documentId: "sentences", title: "Sentences", topic: "x", source: "fixture", contentVersion: "1", start: 0, end: document.content.length, text: document.content, length: 11 };
  const result = extractiveSentences(chunk, "BM25 term frequency");
  const selected = result.find((sentence) => sentence.text === "BM25 uses term frequency.");
  assert.ok(selected);
  assert.equal(document.content.slice(selected.start, selected.end), selected.text);
});

test("context assembly respects hard byte budget, reports truncation/exclusions and honors manual decisions", () => {
  const document = { id: "budget", title: "Budget", topic: "x", source: "fixture", contentVersion: "1", content: "A useful 🧪 first sentence. Another useful sentence with evidence. Final sentence." };
  const chunk = { id: "budget:0", documentId: "budget", title: "Budget", topic: "x", source: "fixture", contentVersion: "1", start: 0, end: document.content.length, text: document.content, length: 12 };
  const candidates = [{ chunk, score: 1, contributions: [] }];
  const budget = 28;
  const packed = assembleContext(candidates, { budget, query: "evidence", compress: false });
  assert.ok(packed.used <= budget);
  assert.equal(packed.selected.length, 1);
  assert.equal(packed.selected[0].wasTruncated, true);
  assert.equal(packed.truncated[0].originalTokens, countByteTokens(document.content));
  assert.equal(document.content.slice(packed.selected[0].evidenceSpans[0].start, packed.selected[0].evidenceSpans[0].end), packed.selected[0].text.slice(0, -1));
  const excluded = assembleContext(candidates, { budget: 500, excludedIds: [chunk.id] });
  assert.equal(excluded.selected.length, 0);
  assert.equal(excluded.excluded[0].reason, "Manually excluded");
  const pinned = assembleContext(candidates, { budget: 500, includedIds: [chunk.id] });
  assert.equal(pinned.selected[0].id, chunk.id);
  assert.throws(() => assembleContext(candidates, { budget: 20_001 }), RangeError);
});

test("curated graph exposes only source-backed edges and obeys bounded traversal", () => {
  const graph = traverseCuratedGraph("How does BM25 use term frequency?", curatedGraphEdges, corpus, { maxDepth: 2 });
  assert.ok(graph.seeds.includes("BM25"));
  assert.ok(graph.edges.some((edge) => edge.id === "bm25-term-frequency"));
  assert.ok(graph.edges.every((edge) => edge.valid && corpus.find((doc) => doc.id === edge.documentId).content.slice(edge.start, edge.end) === edge.quote));
  assert.throws(() => traverseCuratedGraph("BM25", curatedGraphEdges, corpus, { maxDepth: 4 }), RangeError);
});
