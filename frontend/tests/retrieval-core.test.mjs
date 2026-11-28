import test from "node:test";
import assert from "node:assert/strict";
import { buildChunkIndex, chunkDocument, evaluateRetrieval, getIndexStats, searchBM25, tokenize } from "../src/lib/retrieval/core.mjs";
import { corpus, guidedQueries } from "../src/lib/retrieval/corpus.mjs";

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
