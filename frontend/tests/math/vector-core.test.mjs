import assert from "node:assert/strict";
import test from "node:test";
import { inspectVectors } from "../../src/lib/math/vector-core.mjs";

const close = (actual, expected, tolerance = 1e-12) => assert.ok(Math.abs(actual - expected) <= tolerance, `${actual} differs from ${expected}`);

test("hand-computed dot, norms, cosine, projection, rejection and distance agree", () => {
  const result = inspectVectors([3, 4], [1, 0]);
  assert.equal(result.dot, 3);
  assert.equal(result.normA, 5);
  assert.equal(result.normB, 1);
  assert.equal(result.distance, Math.sqrt(20));
  close(result.cosineSimilarity, 0.6);
  close(result.angleDegrees, 53.13010235415598);
  assert.deepEqual(result.projectionOnB, [3, 0]);
  assert.deepEqual(result.rejectionFromB, [0, 4]);
});

test("orthogonal and opposite vectors preserve geometric identities", () => {
  const perpendicular = inspectVectors([3, 4], [-4, 3]);
  assert.equal(perpendicular.dot, 0);
  close(perpendicular.cosineSimilarity, 0);
  assert.deepEqual(perpendicular.projectionOnB, [0, 0]);

  const opposite = inspectVectors([3, 4], [-3, -4]);
  close(opposite.cosineSimilarity, -1);
  close(opposite.angleDegrees, 180);
  close(Math.hypot(...opposite.rejectionFromB), 0);
});

test("zero vector makes cosine and projection onto it explicitly undefined", () => {
  const zeroTarget = inspectVectors([3, 4], [0, 0]);
  assert.equal(zeroTarget.dot, 0);
  assert.equal(zeroTarget.cosineSimilarity, null);
  assert.equal(zeroTarget.angleDegrees, null);
  assert.equal(zeroTarget.projectionOnB, null);
  assert.equal(zeroTarget.rejectionFromB, null);

  const zeroSource = inspectVectors([0, 0], [1, 2]);
  assert.equal(zeroSource.cosineSimilarity, null);
  assert.deepEqual(zeroSource.projectionOnB, [0, 0]);
});

test("rejects malformed, non-finite and out-of-range vectors", () => {
  assert.throws(() => inspectVectors([1], [1, 2]), /exactly 2/);
  assert.throws(() => inspectVectors([1, NaN], [1, 2]), /finite/);
  assert.throws(() => inspectVectors([5.01, 0], [1, 2]), /between -5 and 5/);
});
