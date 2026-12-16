import assert from "node:assert/strict";
import fs from "node:fs";
import test from "node:test";
import { inspectMatrixTransform } from "@confluence/math-core/matrix-core";

const close = (actual, expected, tolerance = 1e-12) => assert.ok(
  Math.abs(actual - expected) <= tolerance,
  `${actual} differs from ${expected}`,
);

test("hand-computed transform, determinant, trace, inverse product and eigensystem agree", () => {
  // M = [[2, 1], [1, 2]] has det 3, trace 4, eigenvalues 3 and 1.
  const result = inspectMatrixTransform([[2, 1], [1, 2]], [1, 3]);
  assert.deepEqual(result.transformedVector, [5, 7]);
  assert.deepEqual(result.rowProducts, [5, 7]);
  assert.equal(result.determinant, 3);
  assert.equal(result.trace, 4);
  assert.equal(result.rank, 2);
  assert.equal(result.isSingular, false);
  close(result.inverse[0][0], 2 / 3);
  close(result.inverse[0][1], -1 / 3);
  close(result.inverseCheckMaxDeviation, 0, 1e-15);
  assert.deepEqual(result.eigenvalues.kind, "distinct-real");
  close(result.eigenvalues.values[0], 3);
  close(result.eigenvalues.values[1], 1);
  // Eigenvectors are unit vectors along (1, 1) and (1, -1) up to sign convention.
  for (const [eigenvector, lambda] of [[result.eigenvectors[0], 3], [result.eigenvectors[1], 1]]) {
    close(Math.hypot(...eigenvector), 1);
    const image = [
      2 * eigenvector[0] + eigenvector[1],
      eigenvector[0] + 2 * eigenvector[1],
    ];
    close(image[0], lambda * eigenvector[0]);
    close(image[1], lambda * eigenvector[1]);
  }
  // Axis images are the exact scaled columns.
  assert.deepEqual(result.axisImages.x[4], [0, 0]);
  assert.deepEqual(result.axisImages.x[8], [4, 2]);
  assert.deepEqual(result.axisImages.y[8], [2, 4]);
});

test("singular projection has rank 1, no inverse and collapses the plane onto a line", () => {
  const result = inspectMatrixTransform([[1, 1], [1, 1]], [2, -1]);
  assert.deepEqual(result.transformedVector, [1, 1]);
  assert.equal(result.determinant, 0);
  assert.equal(result.rank, 1);
  assert.equal(result.isSingular, true);
  assert.equal(result.inverse, null);
  assert.equal(result.inverseCheckMaxDeviation, null);
  // Every transformed point satisfies y = x for this projection.
  for (const point of [...result.axisImages.x, ...result.axisImages.y]) {
    close(point[0], point[1]);
  }
  close(result.eigenvalues.values[0], 2);
  close(result.eigenvalues.values[1], 0);
});

test("rotation-scaling matrix reports the complex eigenvalue pair and no real eigenvector", () => {
  const result = inspectMatrixTransform([[1.5, -0.5], [0.5, 1.5]], [1, 0]);
  assert.deepEqual(result.eigenvalues.kind, "complex");
  close(result.eigenvalues.real, 1.5);
  close(result.eigenvalues.imaginary, 0.5);
  assert.deepEqual(result.eigenvectors, [null, null]);
  assert.deepEqual(result.transformedVector, [1.5, 0.5]);
});

test("scalar matrix reports a repeated eigenvalue with every direction preserved", () => {
  const result = inspectMatrixTransform([[2, 0], [0, 2]], [3, -1]);
  assert.deepEqual(result.eigenvalues, { kind: "repeated-real", values: [2, 2] });
  assert.deepEqual(result.eigenvectors, [null, null]);
  assert.deepEqual(result.transformedVector, [6, -2]);
});

test("zero matrix has rank 0 and a zero inverse check is explicitly unavailable", () => {
  const result = inspectMatrixTransform([[0, 0], [0, 0]], [1, 2]);
  assert.equal(result.rank, 0);
  assert.equal(result.isSingular, true);
  assert.deepEqual(result.transformedVector, [0, 0]);
  assert.deepEqual(result.eigenvalues, { kind: "repeated-real", values: [0, 0] });
});

test("rejects malformed, non-finite and out-of-range matrices and vectors", () => {
  assert.throws(() => inspectMatrixTransform([[1, 2]], [1, 2]), /exactly 2 rows of 2/);
  assert.throws(() => inspectMatrixTransform([[1, NaN], [0, 1]], [1, 2]), /finite/);
  assert.throws(() => inspectMatrixTransform([[3.01, 0], [0, 1]], [1, 2]), /between -3 and 3/);
  assert.throws(() => inspectMatrixTransform([[1, 0], [0, 1]], [1]), /exactly 2 components/);
  assert.throws(() => inspectMatrixTransform([[1, 0], [0, 1]], [Infinity, 0]), /finite/);
  assert.throws(() => inspectMatrixTransform([[1, 0], [0, 1]], [5.01, 0]), /between -5 and 5/);
});

test("matrix lesson routes the existing numerical core through its bounded local worker", () => {
  const component = fs.readFileSync(new URL("../../src/components/math/MatricesLesson.tsx", import.meta.url), "utf8");
  const worker = fs.readFileSync(new URL("../../src/components/math/matrices.worker.ts", import.meta.url), "utf8");
  const engine = fs.readFileSync(new URL("../../../packages/compute-core/src/experiment-engine.ts", import.meta.url), "utf8");
  const estimateNote = fs.readFileSync(new URL("../../src/components/compute/ComputeEstimateNote.tsx", import.meta.url), "utf8");
  assert.match(component, /new JavaScriptRunCoordinator/u);
  assert.match(component, /runner\.start<MatrixTransformInspection>\("matrices"/u);
  assert.match(component, /<ComputeEstimateNote estimate=\{computeEstimate\}/u);
  assert.match(estimateNote, /Device-specific run time and peak memory are not measured/u);
  assert.doesNotMatch(component, /inspectMatrixTransform\(/u);
  assert.match(worker, /inspectMatrixTransform\(request\.matrix, request\.vector\)/u);
  assert.match(worker, /Object\.keys\(message\)\.length !== 6/u);
  assert.match(engine, /moduleId === "matrices"/u);
});
