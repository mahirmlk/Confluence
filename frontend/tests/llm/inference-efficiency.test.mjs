import assert from "node:assert/strict";
import test from "node:test";
import { attentionMode, estimateEfficiency, estimateMemoryAtPrecision, formatByteEstimate, validateEfficiencyConfig } from "../../src/lib/llm/inference-efficiency.mjs";

const small = {
  hiddenSize: 32,
  layers: 2,
  queryHeads: 4,
  kvHeads: 2,
  batchSize: 1,
  promptTokens: 3,
  generatedTokens: 2,
  vocabularySize: 16,
  ffnMultiplier: 4,
  tileSize: 8,
};

test("reports exact cache shape, elements and simplified parameter count", () => {
  const estimate = estimateEfficiency(small);
  assert.deepEqual(estimate.cacheShape, [2, 2, 1, 2, 5, 8]);
  assert.equal(estimate.cacheElements, 320n);
  assert.equal(estimate.parameterCount, 23_040n);
  assert.equal(estimate.precisions.find((item) => item.precision === "fp16")?.kvCacheBytes, 640n);
  assert.equal(estimate.precisions.find((item) => item.precision === "int4")?.kvCacheBytes, 160n);
});

test("reports correct architecture modes and GQA/MQA cache savings", () => {
  assert.equal(attentionMode(8, 8), "MHA");
  assert.equal(attentionMode(8, 2), "GQA");
  assert.equal(attentionMode(8, 1), "MQA");
  const mha = estimateEfficiency({ ...small, queryHeads: 4, kvHeads: 4 });
  const gqa = estimateEfficiency({ ...small, queryHeads: 4, kvHeads: 2 });
  const mqa = estimateEfficiency({ ...small, queryHeads: 4, kvHeads: 1 });
  assert.equal(mha.cacheElements, 640n);
  assert.equal(gqa.cacheElements, 320n);
  assert.equal(mqa.cacheElements, 160n);
  assert.ok(gqa.parameterCount < mha.parameterCount);
  assert.ok(mqa.parameterCount < gqa.parameterCount);
});

test("compares cached incremental decode with full-prefix recomputation analytically", () => {
  const estimate = estimateEfficiency(small);
  assert.equal(estimate.prefillFlops, 137_472n);
  assert.equal(estimate.cachedDecodeFlops, 45_824n);
  assert.equal(estimate.cacheOnTotalFlops, 183_296n);
  assert.equal(estimate.uncachedTotalFlops, 321_792n);
  assert.ok(estimate.cacheOnTotalFlops < estimate.uncachedTotalFlops);
  const oneOutput = estimateEfficiency({ ...small, generatedTokens: 1 });
  assert.equal(oneOutput.cacheOnTotalFlops, oneOutput.uncachedTotalFlops);
  assert.equal(oneOutput.cachedDecodeFlops, 0n);
});

test("counts causal query/key tiles without claiming a speedup", () => {
  assert.equal(estimateEfficiency({ ...small, promptTokens: 3, generatedTokens: 2, tileSize: 8 }).causalTileCount, 1n);
  assert.equal(estimateEfficiency({ ...small, promptTokens: 32, generatedTokens: 1, tileSize: 16 }).causalTileCount, 3n);
});

test("scales same architecture estimates across raw storage precisions", () => {
  const estimate = estimateEfficiency(small);
  const fp32 = estimateMemoryAtPrecision(estimate, "fp32");
  const int8 = estimateMemoryAtPrecision(estimate, "int8");
  const int4 = estimateMemoryAtPrecision(estimate, "int4");
  assert.equal(fp32.weightBytes, 92_160n);
  assert.equal(int8.weightBytes, 23_040n);
  assert.equal(int4.weightBytes, 11_520n);
  assert.equal(int4.naiveAttentionScratchBytes, 32n);
  assert.equal(formatByteEstimate(16384n), "16 KiB");
});

test("uses exact integer arithmetic for large KV reservations and FLOP counts", () => {
  const estimate = estimateEfficiency({
    hiddenSize: 4096,
    layers: 96,
    queryHeads: 64,
    kvHeads: 1,
    batchSize: 16,
    promptTokens: 4096,
    generatedTokens: 512,
    vocabularySize: 200_000,
    ffnMultiplier: 8,
    tileSize: 64,
  });
  assert.equal(estimate.cacheShape[4], 4608);
  assert.ok(estimate.uncachedTotalFlops > BigInt(Number.MAX_SAFE_INTEGER));
  assert.equal(estimate.cacheElements, 905_969_664n);
  assert.ok(estimate.precisions[0].kvCacheBytes > 0n);
});

test("rejects invalid dimensions, incompatible grouping, and overlong reservations", () => {
  assert.throws(() => validateEfficiencyConfig({ ...small, hiddenSize: 42 }), /divisible/);
  assert.throws(() => validateEfficiencyConfig({ ...small, kvHeads: 3 }), /divisible by kvHeads/);
  assert.throws(() => validateEfficiencyConfig({ ...small, promptTokens: 8000, generatedTokens: 512 }), /8,192/);
  assert.throws(() => validateEfficiencyConfig({ ...small, batchSize: 17 }), /batchSize/);
  assert.throws(() => attentionMode(8, 3), /grouping ratio/);
});
