import assert from "node:assert/strict";
import fs from "node:fs";
import test from "node:test";
import { inspectMutualInformation } from "@confluence/math-core/mutual-information-core";

const close = (actual, expected, tolerance = 1e-12) => assert.ok(
  Math.abs(actual - expected) <= tolerance,
  `${actual} differs from ${expected}`,
);

test("uniform independent joint has exactly zero mutual information", () => {
  const result = inspectMutualInformation([[1, 1, 1], [1, 1, 1], [1, 1, 1]]);
  close(result.mutualInformation, 0);
  close(result.entropyX, Math.log(3));
  close(result.entropyY, Math.log(3));
  close(result.jointEntropy, Math.log(9));
  close(result.conditionalEntropyXGivenY, Math.log(3));
  assert.ok(result.decompositionResidual < 1e-12);
});

test("perfectly correlated diagonal reaches MI = ln 3 with zero conditional entropy", () => {
  const result = inspectMutualInformation([[10, 0, 0], [0, 10, 0], [0, 0, 10]]);
  close(result.mutualInformation, Math.log(3));
  close(result.conditionalEntropyXGivenY, 0);
  close(result.conditionalEntropyYGivenX, 0);
  close(result.normalizedMutualInformation, 1);
  assert.deepEqual(result.conditionalYGivenX, [[1, 0, 0], [0, 1, 0], [0, 0, 1]]);
});

test("embedded binary joint matches the hand-computed MI", () => {
  // P = [[0.4, 0.1], [0.1, 0.4]] on the first two outcomes; marginals are 0.5.
  // MI = 0.8*ln(1.6) + 0.2*ln(0.4) = 0.192745...
  const result = inspectMutualInformation([[4, 1, 0], [1, 4, 0], [0, 0, 0]]);
  close(result.mutualInformation, 0.8 * Math.log(1.6) + 0.2 * Math.log(0.4));
  close(result.entropyX, Math.log(2));
  // Decomposition identity must hold to machine precision.
  close(result.entropyX + result.entropyY - result.jointEntropy, result.mutualInformation, 1e-12);
  assert.ok(result.decompositionResidual < 1e-12);
});

test("marginals normalize and conditional rows sum to one where defined", () => {
  const result = inspectMutualInformation([[6, 1, 0.5], [1, 6, 1], [0.5, 1, 6]]);
  close(result.marginalX.reduce((sum, value) => sum + value, 0), 1);
  close(result.marginalY.reduce((sum, value) => sum + value, 0), 1);
  for (const row of result.conditionalYGivenX) {
    close(row.reduce((sum, value) => sum + value, 0), 1);
  }
  assert.ok(result.mutualInformation > 0 && result.mutualInformation < Math.log(3));
});

test("rejects malformed, non-finite, out-of-range and all-zero joints", () => {
  assert.throws(() => inspectMutualInformation([[1, 1], [1, 1]]), /exactly 3 rows of 3/);
  assert.throws(() => inspectMutualInformation([[1, NaN, 0], [0, 1, 0], [0, 0, 1]]), /finite/);
  assert.throws(() => inspectMutualInformation([[11, 0, 0], [0, 1, 0], [0, 0, 1]]), /between 0 and 10/);
  assert.throws(() => inspectMutualInformation([[0, 0, 0], [0, 0, 0], [0, 0, 0]]), /at least one positive/);
});

test("mutual-information lesson routes the existing numerical core through its bounded local worker", () => {
  const component = fs.readFileSync(new URL("../../src/components/math/MutualInformationLesson.tsx", import.meta.url), "utf8");
  const worker = fs.readFileSync(new URL("../../src/components/math/mutual-information.worker.ts", import.meta.url), "utf8");
  const engine = fs.readFileSync(new URL("../../../packages/compute-core/src/experiment-engine.ts", import.meta.url), "utf8");
  assert.match(component, /new JavaScriptRunCoordinator/u);
  assert.match(component, /runner\.start<MutualInformationInspection>\("mutual-information"/u);
  assert.doesNotMatch(component, /inspectMutualInformation\(/u);
  assert.match(worker, /inspectMutualInformation\(request\.joint\)/u);
  assert.match(worker, /Object\.keys\(message\)\.length !== 5/u);
  assert.match(engine, /moduleId === "mutual-information"/u);
});
