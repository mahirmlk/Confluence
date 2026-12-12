import assert from "node:assert/strict";
import { createHash } from "node:crypto";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import test from "node:test";

const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");
const FILES = ["authored-embeddings.mjs", "authored-embeddings.d.mts"];
const hash = (buf) => createHash("sha256").update(buf.toString("utf8").replace(/\r\n/gu, "\n")).digest("hex");

test("every synced file is byte-identical (EOL-normalized) between package and frontend copy", () => {
  for (const file of FILES) {
    const source = fs.readFileSync(path.join(root, "src", file));
    const copy = fs.readFileSync(path.resolve(root, "../../frontend/src/lib/embeddings", file));
    assert.equal(hash(copy), hash(source), file);
  }
});

test("package metadata declares exports and sync entry point", () => {
  const pkg = JSON.parse(fs.readFileSync(path.join(root, "package.json"), "utf8"));
  assert.equal(pkg.name, "@confluence/embeddings-core");
  assert.equal(pkg.private, true);
  assert.equal(pkg.exports["./authored-embeddings"], "./src/authored-embeddings.mjs");
  assert.match(pkg.scripts.sync, /sync-embeddings-core/u);
});

test("package sources run standalone (metrics, neighbors, honest model card)", async () => {
  const emb = await import("../src/authored-embeddings.mjs");
  assert.equal(emb.AUTHORED_VOCABULARY.length, 22);
  assert.equal(emb.EMBEDDING_FEATURES.length, 10);
  assert.match(emb.EMBEDDING_MODEL_CARD.kind, /not a pretrained model/u);

  const zeros = [0, 0, 0, 0, 0, 0, 0, 0, 0, 0];
  const a = [1, ...zeros.slice(1)];
  const b = [0, 1, ...zeros.slice(2)];
  assert.equal(emb.cosineSimilarity(a, a), 1);
  assert.equal(emb.cosineSimilarity(a, b), 0);
  assert.equal(emb.vectorNorm([3, 4, ...zeros.slice(2)]), 5);
  assert.equal(emb.pearsonCorrelation(a, a), 1);
  assert.throws(() => emb.cosineSimilarity([1, 0], [1, 0]), RangeError, "wrong-dimension vectors are rejected");

  const nearest = emb.nearestNeighbors("cat", "cosine", 3);
  assert.equal(nearest.neighbors.length, 3);
  assert.equal(nearest.neighbors[0].word, "dog");
  assert.ok(nearest.neighbors[0].score > 0.98, `cat-dog cosine ${nearest.neighbors[0].score}`);

  const projection = emb.projectVocabulary2d();
  assert.equal(projection.projections.length, 22);
  assert.ok(projection.projections.every((p) => Number.isFinite(p.x) && Number.isFinite(p.y)));
  assert.equal(projection.explainedVarianceRatio.length, 2);
});
