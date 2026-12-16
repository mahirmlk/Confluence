import assert from "node:assert/strict";
import fs from "node:fs";
import test from "node:test";
import {
  AUTHORED_VOCABULARY,
  EMBEDDING_FEATURES,
  cosineSimilarity,
  dotProduct,
  euclideanDistance,
  nearestNeighbors,
  pearsonCorrelation,
  projectVocabulary2d,
  vectorNorm,
} from "@confluence/embeddings-core/authored-embeddings";

test("authored vocabulary is well-formed over the declared feature space", () => {
  assert.equal(AUTHORED_VOCABULARY.length, 22);
  assert.equal(EMBEDDING_FEATURES.length, 10);
  for (const entry of AUTHORED_VOCABULARY) {
    assert.equal(entry.vector.length, 10);
    assert.ok(entry.vector.every((v) => Number.isFinite(v) && v >= 0 && v <= 1));
    assert.ok(vectorNorm(entry.vector) > 0);
  }
  const words = new Set(AUTHORED_VOCABULARY.map((e) => e.word));
  assert.equal(words.size, 22);
});

test("cosine neighbors are semantically coherent clusters", () => {
  const top3 = (word) => nearestNeighbors(word, "cosine", 3).neighbors.map((n) => n.word);
  assert.ok(top3("dog").every((w) => ["fox", "cat", "wolf"].includes(w)), top3("dog").join(","));
  assert.ok(top3("apple").every((w) => ["banana", "honey", "bread", "cheese", "pizza"].includes(w)), top3("apple").join(","));
  assert.ok(top3("car").every((w) => ["bus", "train", "bicycle", "airplane", "boat"].includes(w)), top3("car").join(","));
  assert.ok(top3("shark").includes("salmon") || top3("shark").includes("penguin") || top3("shark").includes("boat"));
});

test("metric semantics differ measurably: dot rewards norm, euclidean ascends", () => {
  const byWord = (word) => AUTHORED_VOCABULARY.find((e) => e.word === word).vector;
  // dot = cosine * ||a|| * ||b|| identity.
  const dog = byWord("dog");
  const wolf = byWord("wolf");
  assert.ok(Math.abs(dotProduct(dog, wolf) - cosineSimilarity(dog, wolf) * vectorNorm(dog) * vectorNorm(wolf)) < 1e-12);
  const dotTop = nearestNeighbors("dog", "dot", 1).neighbors[0].word;
  const cosineTop3 = nearestNeighbors("dog", "cosine", 3).neighbors.map((n) => n.word);
  assert.equal(dotTop, "wolf", "largest-norm mammal wins dot product despite lower cosine");
  assert.ok(cosineTop3.includes("fox"));
  const euclidean = nearestNeighbors("dog", "euclidean", 5).neighbors;
  const distances = euclidean.map((n) => n.score);
  assert.deepEqual(distances, [...distances].sort((a, b) => a - b));
  assert.ok(distances.every((d) => d >= 0));
  const cosineScores = nearestNeighbors("dog", "cosine", 5).neighbors.map((n) => n.score);
  assert.deepEqual(cosineScores, [...cosineScores].sort((a, b) => b - a));
  assert.ok(cosineScores.every((s) => s >= -1 && s <= 1));
});

test("PCA projection is deterministic with measured distortion", () => {
  const first = projectVocabulary2d();
  const second = projectVocabulary2d();
  assert.deepEqual(first, second);
  assert.equal(first.projections.length, 22);
  const [r1, r2] = first.explainedVarianceRatio;
  assert.ok(r1 > 0 && r2 > 0 && r1 >= r2 && r1 + r2 <= 1 + 1e-9, `${r1}, ${r2}`);
  assert.ok(first.distanceCorrelation > 0.5 && first.distanceCorrelation <= 1, `corr ${first.distanceCorrelation}`);
  assert.ok(Math.abs(pearsonCorrelation([1, 2, 3], [2, 4, 6]) - 1) < 1e-12);
  assert.ok(Math.abs(pearsonCorrelation([1, 2, 3], [6, 4, 2]) + 1) < 1e-12);
});

test("invalid inputs reject loudly", () => {
  assert.throws(() => nearestNeighbors("dog", "manhattan", 3), /Unknown metric/);
  assert.throws(() => nearestNeighbors("dog", "cosine", 0), /k must be/);
  assert.throws(() => nearestNeighbors("dog", "cosine", 99), /k must be/);
  assert.throws(() => nearestNeighbors("quantum", "cosine", 3), /Unknown word/);
  assert.throws(() => cosineSimilarity([1, 2], [1, 2]), /finite numbers/);
});

test("explorer is mounted in the transformer lab with honest model-card copy", () => {
  const section = fs.readFileSync(new URL("../src/app/labs/transformer/EmbeddingExplorerSection.tsx", import.meta.url), "utf8");
  const lab = fs.readFileSync(new URL("../src/app/labs/transformer/TransformerMicroscope.tsx", import.meta.url), "utf8");
  assert.match(lab, /EmbeddingExplorerSection/u);
  assert.match(section, /nearestNeighbors\(word, metric, k\)/u);
  assert.match(section, /projectVocabulary2d\(\)/u);
  assert.match(section, /not pretrained embeddings|cannot|NOT a pretrained|not a pretrained model/iu);
  assert.match(section, /distanceCorrelation/u);
  assert.doesNotMatch(section, /fetch\(/u);
});
