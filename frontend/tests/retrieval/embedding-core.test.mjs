import assert from "node:assert/strict";
import fs from "node:fs";
import test from "node:test";
import { buildChunkIndex } from "../../src/lib/retrieval/core.mjs";
import {
  compareHybrid,
  cosineSimilarity,
  embedText,
  reciprocalRankFusion,
  searchDense,
} from "../../src/lib/retrieval/embedding-core.mjs";

const doc = (id, content) => ({ id, title: id, topic: "t", content, source: "s", contentVersion: "1" });

test("hashing embedding is deterministic, unit-normalized and self-similar", () => {
  const vector = embedText("chunking splits documents into passages");
  assert.equal(vector.length, 64);
  assert.deepEqual(vector, embedText("chunking splits documents into passages"));
  const norm = Math.hypot(...vector);
  assert.ok(Math.abs(norm - 1) < 1e-12, `norm ${norm}`);
  closeCosine(cosineSimilarity(vector, vector), 1);
  // Disjoint vocabularies have no shared buckets in this fixture.
  const disjoint = cosineSimilarity(embedText("alpha beta gamma"), embedText("omega sigma tau"));
  assert.ok(Math.abs(disjoint) < 0.5, `disjoint cosine ${disjoint}`);
  assert.throws(() => cosineSimilarity([1, 0], [1]), /equal length/u);
  assert.throws(() => embedText("x", 4), /8 to 512/u);
});

function closeCosine(actual, expected) {
  assert.ok(Math.abs(actual - expected) <= 1e-12, `${actual} differs from ${expected}`);
}

test("dense search ranks the topically matching document first", () => {
  const docs = [
    doc("cats", "cats cats cats animals pets felines domestic mammals ".repeat(4)),
    doc("physics", "quantum photons electrons particles energy ".repeat(4)),
    doc("mixed", "cats quantum mixed cats quantum photons ".repeat(4)),
  ];
  const chunks = buildChunkIndex(docs, { size: 240, overlap: 20 });
  const dense = searchDense(chunks, "cats animals", { topK: 3 });
  assert.ok(dense.results.length >= 1);
  assert.equal(dense.results[0].chunk.documentId, "cats");
  assert.ok(dense.results[0].score > 0);
  assert.equal(searchDense(chunks, "", { topK: 3 }).results.length, 0);
});

test("RRF fuses ranks with the standard 1/(60+rank) scores", () => {
  const fused = reciprocalRankFusion([["a", "b", "c"], ["b", "a", "d"]], { topK: 4 });
  const byId = Object.fromEntries(fused.map((entry) => [entry.chunkId, entry]));
  const expected = (rankA, rankB) => (rankA ? 1 / (60 + rankA) : 0) + (rankB ? 1 / (60 + rankB) : 0);
  assert.ok(Math.abs(byId.a.score - expected(1, 2)) < 1e-15);
  assert.ok(Math.abs(byId.b.score - expected(2, 1)) < 1e-15);
  assert.ok(Math.abs(byId.a.score - byId.b.score) < 1e-15);
  assert.equal(byId.c.ranks[0], 3);
  assert.equal(byId.d.ranks[1], 3);
  assert.throws(() => reciprocalRankFusion([]), /at least one ranking/u);
});

test("hybrid comparison exposes both source ranks per document", () => {
  const docs = [
    doc("a", "cats cats cats animals pets felines ".repeat(6)),
    doc("b", "quantum photons electrons ".repeat(6)),
    doc("c", "cats quantum mixed cats quantum ".repeat(6)),
  ];
  const chunks = buildChunkIndex(docs, { size: 240, overlap: 20 });
  const comparison = compareHybrid(chunks, "cats animals", { topK: 3 });
  assert.equal(comparison.embedding.kind.includes("not a neural model"), true);
  assert.ok(comparison.hybrid.length >= 1);
  const first = comparison.hybrid[0];
  assert.equal(first.documentId, "a");
  assert.equal(first.bm25Rank, 1);
  assert.equal(first.denseRank, 1);
  assert.ok(first.fusedScore > 0);
  assert.ok(comparison.bm25.length >= 1 && comparison.dense.length >= 1);
});

test("ingestion page offers BM25, dense and hybrid modes over user documents", () => {
  const component = fs.readFileSync(new URL("../../src/components/retrieval/UserCorpusIngestion.tsx", import.meta.url), "utf8");
  assert.match(component, /compareHybrid/u);
  assert.match(component, /searchDense/u);
  assert.match(component, /not a neural|teaching surrogate/u);
  assert.doesNotMatch(component, /fetch\(/u);
});
