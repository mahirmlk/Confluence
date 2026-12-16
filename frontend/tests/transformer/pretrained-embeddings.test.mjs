import assert from "node:assert/strict";
import test from "node:test";
import {
  PRETRAINED_EMBEDDING_MODEL,
  compareEmbeddings,
  cosineSimilarity,
  createEmbeddingSessionWithFallback,
  normalizeEmbeddingRows,
  runEmbeddingComparison,
  validateEmbeddingTexts,
} from "@confluence/transformer-core/pretrained-embeddings";

test("model card pins the licensed artifact (id, revision, license, dtype)", () => {
  assert.equal(PRETRAINED_EMBEDDING_MODEL.id, "Xenova/all-MiniLM-L6-v2");
  assert.equal(PRETRAINED_EMBEDDING_MODEL.revision, "751bff37182d3f1213fa05d7196b954e230abad9");
  assert.equal(PRETRAINED_EMBEDDING_MODEL.license, "Apache-2.0");
  assert.equal(PRETRAINED_EMBEDDING_MODEL.dtype, "q8");
  assert.equal(PRETRAINED_EMBEDDING_MODEL.dimensions, 384);
});

test("cosineSimilarity matches hand-computed values and rejects degenerate input", () => {
  assert.ok(Math.abs(cosineSimilarity([1, 0], [1, 0]) - 1) < 1e-12);
  assert.ok(Math.abs(cosineSimilarity([1, 0], [0, 1])) < 1e-12);
  assert.ok(Math.abs(cosineSimilarity([1, 0], [-1, 0]) + 1) < 1e-12);
  assert.ok(Math.abs(cosineSimilarity([1, 1], [1, 0]) - Math.SQRT1_2) < 1e-12);
  assert.throws(() => cosineSimilarity([0, 0], [1, 0]), /zero vector/u);
  assert.throws(() => cosineSimilarity([1], [1, 0]), /equal length/u);
  assert.throws(() => cosineSimilarity([Number.NaN], [1]), /finite/u);
});

test("validateEmbeddingTexts accepts bounded input and rejects unbounded or empty text", () => {
  assert.deepEqual(validateEmbeddingTexts(["a", "b"]), ["a", "b"]);
  assert.throws(() => validateEmbeddingTexts([]), /At least one/u);
  assert.throws(() => validateEmbeddingTexts(["ok", "  "]), /non-empty/u);
  assert.throws(() => validateEmbeddingTexts(["x".repeat(1001)]), /1000/u);
  assert.throws(() => validateEmbeddingTexts(Array(9).fill("x")), /At most 8/u);
  assert.throws(() => validateEmbeddingTexts("not-an-array"), /At least one/u);
});

test("normalizeEmbeddingRows accepts tolist arrays, tensor-likes, and flat data+dims; rejects ragged/non-finite", () => {
  assert.deepEqual(normalizeEmbeddingRows([[1, 2], [3, 4]]), [[1, 2], [3, 4]]);
  assert.deepEqual(normalizeEmbeddingRows({ tolist: () => [[0.5], [0.25]] }), [[0.5], [0.25]]);
  assert.deepEqual(normalizeEmbeddingRows({ data: [1, 2, 3, 4], dims: [2, 2] }), [[1, 2], [3, 4]]);
  assert.throws(() => normalizeEmbeddingRows({ data: [1, 2, 3], dims: [2, 2] }), /does not match/u);
  assert.throws(() => normalizeEmbeddingRows([[1], [1, 2]]), /same dimension/u);
  assert.throws(() => normalizeEmbeddingRows([[Number.POSITIVE_INFINITY]]), /finite/u);
  assert.throws(() => normalizeEmbeddingRows([]), /no rows/u);
  assert.throws(() => normalizeEmbeddingRows({ data: [1, 2], dims: [2] }), /must be 2-D/u);
});

test("compareEmbeddings ranks candidates by exact cosine against the query row", () => {
  const { scores, nearestCandidateIndex } = compareEmbeddings([[1, 0], [0, 1], [1, 1]]);
  assert.ok(Math.abs(scores[0]) < 1e-12);
  assert.ok(Math.abs(scores[1] - Math.SQRT1_2) < 1e-12);
  assert.equal(nearestCandidateIndex, 1);
  assert.throws(() => compareEmbeddings([[1, 0]]), /at least one candidate/u);
});

test("session fallback tries factories in order and labels the winning engine honestly", async () => {
  const session = await createEmbeddingSessionWithFallback([
    async () => { throw new Error("webgpu unavailable"); },
    async () => ({ engine: "CPU (WASM)", extract: async () => [[1, 0]] }),
  ]);
  assert.equal(session.engine, "CPU (WASM)");
  await assert.rejects(
    createEmbeddingSessionWithFallback([
      async () => { throw new Error("first boom"); },
      async () => { throw new Error("second boom"); },
    ]),
    /first boom.*second boom/su,
  );
  await assert.rejects(createEmbeddingSessionWithFallback([]), /At least one/u);
});

test("runEmbeddingComparison embeds through the injected extractor and measures, never invents", async () => {
  const fakeExtract = async (texts) => {
    assert.deepEqual(texts, ["cat", "feline", "stocks"]);
    return { tolist: () => [[1, 0], [0.8, 0.6], [0, 1]] };
  };
  const result = await runEmbeddingComparison({
    texts: ["cat", "feline", "stocks"],
    session: { engine: "CPU (WASM)", extract: fakeExtract },
  });
  assert.equal(result.engine, "CPU (WASM)");
  assert.equal(result.model.id, PRETRAINED_EMBEDDING_MODEL.id);
  assert.equal(result.nearestCandidateIndex, 0);
  assert.ok(Math.abs(result.scores[0] - 0.8) < 1e-12);
  await assert.rejects(
    runEmbeddingComparison({ texts: ["only one candidate pair", "x"], session: { engine: "fake", extract: async () => [[1, 0]] } }),
    /returned 1 rows for 2 texts/u,
  );
  await assert.rejects(
    runEmbeddingComparison({ texts: ["", "x"], session: { engine: "fake", extract: fakeExtract } }),
    /non-empty/u,
  );
});
