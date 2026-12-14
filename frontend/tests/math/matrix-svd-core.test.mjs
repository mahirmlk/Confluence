import assert from "node:assert/strict";
import fs from "node:fs";
import test from "node:test";
import { inspectMatrixSvd } from "@confluence/math-core/matrix-svd-core";

const close = (actual, expected, tolerance = 1e-12) => assert.ok(
  Math.abs(actual - expected) <= tolerance,
  `${actual} differs from ${expected}`,
);

const dot = (a, b) => a[0] * b[0] + a[1] * b[1];

test("diagonal stretch has exact singular values, axes and reconstruction", () => {
  const result = inspectMatrixSvd([[2, 0], [0, 0.5]]);
  close(result.singularValues[0], 2);
  close(result.singularValues[1], 0.5);
  close(result.conditionNumber, 4);
  close(result.rank1ReconstructionError, 0.5);
  close(result.fullReconstructionError, 0, 1e-15);
  close(result.energyFractions[0], 4 / 4.25);
  close(result.energyFractions[1], 0.25 / 4.25);
  assert.deepEqual(result.rank1Reconstruction, [[2, 0], [0, 0]]);
});

test("shear singular values match the closed form and A = U Sigma Vt reconstructs", () => {
  const result = inspectMatrixSvd([[1, 1], [0, 1]]);
  // A^T A = [[1,1],[1,2]] has eigenvalues (3 ± sqrt(5)) / 2.
  close(result.singularValues[0], Math.sqrt((3 + Math.sqrt(5)) / 2), 1e-12);
  close(result.singularValues[1], Math.sqrt((3 - Math.sqrt(5)) / 2), 1e-12);
  close(result.fullReconstructionError, 0, 1e-12);
  // Rank-1 error equals sigma2 (best rank-1 approximation in Frobenius norm).
  close(result.rank1ReconstructionError, result.singularValues[1], 1e-12);
  // Both singular-vector pairs are orthonormal.
  for (const pair of [result.leftSingularVectors, result.rightSingularVectors]) {
    close(Math.hypot(...pair[0]), 1);
    close(Math.hypot(...pair[1]), 1);
    close(dot(pair[0], pair[1]), 0, 1e-12);
  }
  // Each pair satisfies A v = sigma u.
  const [[a, b], [c, d]] = [[1, 1], [0, 1]];
  result.rightSingularVectors.forEach((v, index) => {
    const u = result.leftSingularVectors[index];
    close(a * v[0] + b * v[1], result.singularValues[index] * u[0], 1e-12);
    close(c * v[0] + d * v[1], result.singularValues[index] * u[1], 1e-12);
  });
});

test("singular matrix reports infinite condition as unavailable and rank-1 is exact", () => {
  const result = inspectMatrixSvd([[1, 1], [1, 1]]);
  close(result.singularValues[0], 2);
  close(result.singularValues[1], 0);
  assert.equal(result.isSingular, true);
  assert.equal(result.conditionNumber, null);
  close(result.rank1ReconstructionError, 0, 1e-12);
  close(result.energyFractions[0], 1);
  close(result.energyFractions[1], 0);
});

test("repeated singular values (rotation-scaling) keep orthonormal bases", () => {
  const result = inspectMatrixSvd([[1.5, -0.5], [0.5, 1.5]]);
  close(result.singularValues[0], result.singularValues[1], 1e-12);
  close(result.singularValues[0], Math.sqrt(2.5), 1e-12);
  for (const pair of [result.leftSingularVectors, result.rightSingularVectors]) {
    close(dot(pair[0], pair[1]), 0, 1e-12);
  }
  close(result.fullReconstructionError, 0, 1e-12);
});

test("zero matrix reports null directions and null energy instead of invented values", () => {
  const result = inspectMatrixSvd([[0, 0], [0, 0]]);
  assert.deepEqual(result.singularValues, [0, 0]);
  assert.deepEqual(result.leftSingularVectors, [null, null]);
  assert.deepEqual(result.rightSingularVectors, [null, null]);
  assert.deepEqual(result.energyFractions, [null, null]);
  assert.equal(result.conditionNumber, null);
  assert.equal(result.imageOfCircle.every(([x, y]) => x === 0 && y === 0), true);
});

test("rejects malformed, non-finite and out-of-range matrices", () => {
  assert.throws(() => inspectMatrixSvd([[1, 2]]), /exactly 2 rows of 2/);
  assert.throws(() => inspectMatrixSvd([[1, NaN], [0, 1]]), /finite/);
  assert.throws(() => inspectMatrixSvd([[3.01, 0], [0, 1]]), /between -3 and 3/);
  assert.throws(() => inspectMatrixSvd("nope"), /exactly 2 rows of 2/);
});

test("svd lesson routes the existing numerical core through its bounded local worker", () => {
  const component = fs.readFileSync(new URL("../../src/components/math/SvdLesson.tsx", import.meta.url), "utf8");
  const worker = fs.readFileSync(new URL("../../src/components/math/matrix-svd.worker.ts", import.meta.url), "utf8");
  const engine = fs.readFileSync(new URL("../../../packages/compute-core/src/experiment-engine.ts", import.meta.url), "utf8");
  assert.match(component, /new JavaScriptRunCoordinator/u);
  assert.match(component, /runner\.start<MatrixSvdInspection>\("matrix-svd"/u);
  assert.doesNotMatch(component, /inspectMatrixSvd\(/u);
  assert.match(worker, /inspectMatrixSvd\(request\.matrix\)/u);
  assert.match(worker, /Object\.keys\(message\)\.length !== 5/u);
  assert.match(engine, /moduleId === "matrix-svd"/u);
});
