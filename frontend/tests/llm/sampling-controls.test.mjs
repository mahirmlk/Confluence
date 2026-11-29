import test from "node:test";
import assert from "node:assert/strict";
import {
  prepareSamplingDistribution,
  sampleFromDistribution,
} from "../../src/lib/llm/sampling-controls.mjs";

test("repetition penalty applies the sign-aware rule once per repeated token and leaves input unchanged", () => {
  const logits = [2, -2, 1];
  const result = prepareSamplingDistribution({
    logits,
    previousTokenIds: [0, 1, 0],
    repetitionPenalty: 2,
  });

  assert.deepEqual(result.adjustedLogits, [1, -4, 1]);
  assert.deepEqual(logits, [2, -2, 1]);
});

test("temperature changes the measured distribution before truncation", () => {
  const sharp = prepareSamplingDistribution({ logits: [2, 1, 0], temperature: 0.5 });
  const flat = prepareSamplingDistribution({ logits: [2, 1, 0], temperature: 2 });

  assert.ok(sharp.distributionBeforeFiltering[0] > flat.distributionBeforeFiltering[0]);
  assert.ok(Math.abs(sharp.probabilities.reduce((a, b) => a + b, 0) - 1) < 1e-12);
});

test("top-k runs before top-p and the nucleus includes the threshold-crossing token", () => {
  const result = prepareSamplingDistribution({ logits: [4, 3, 1, 0], topK: 3, topP: 0.8 });

  assert.deepEqual(result.retainedTokenIds, [0, 1]);
  assert.equal(result.candidates.find(({ tokenId }) => tokenId === 2).retained, false);
  assert.equal(result.removedCount, 2);
  assert.ok(Math.abs(result.probabilities.reduce((a, b) => a + b, 0) - 1) < 1e-12);
  assert.ok(result.probabilities.every((probability) => probability >= 0 && probability <= 1));
});

test("equal logits resolve candidate order by token ID for reproducible cutoffs", () => {
  const result = prepareSamplingDistribution({ logits: [1, 1, 1], topK: 2 });
  assert.deepEqual(result.retainedTokenIds, [0, 1]);
  assert.deepEqual(result.probabilities, [0.5, 0.5]);
});

test("explicit random draws select a token from the normalized filtered distribution", () => {
  const result = prepareSamplingDistribution({ logits: [3, 2, 1], topK: 2 });
  assert.deepEqual(sampleFromDistribution(result.retainedTokenIds, result.probabilities, 0), {
    tokenId: 0,
    probability: result.probabilities[0],
    cumulativeProbability: result.probabilities[0],
  });
  assert.equal(sampleFromDistribution(result.retainedTokenIds, result.probabilities, 0.99).tokenId, 1);
});

test("rejects malformed scores, controls, history and random draws", () => {
  assert.throws(() => prepareSamplingDistribution({ logits: [0, Number.NaN] }), /finite/);
  assert.throws(() => prepareSamplingDistribution({ logits: [0], temperature: 0 }), /temperature/);
  assert.throws(() => prepareSamplingDistribution({ logits: [0], topK: 0 }), /topK/);
  assert.throws(() => prepareSamplingDistribution({ logits: [0], topP: 0 }), /topP/);
  assert.throws(() => prepareSamplingDistribution({ logits: [0, 1], previousTokenIds: [2] }), /vocabulary/);
  assert.throws(() => sampleFromDistribution([0], [1], 1), /\[0, 1\)/);
  assert.throws(() => sampleFromDistribution([0, 0], [0.5, 0.5], 0.5), /unique/);
});
