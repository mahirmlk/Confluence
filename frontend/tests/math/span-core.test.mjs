import assert from "node:assert/strict";
import fs from "node:fs";
import test from "node:test";
import { inspectSpan } from "@confluence/math-core/span-core";

const close = (actual, expected, tolerance = 1e-12) => assert.ok(
  Math.abs(actual - expected) <= tolerance,
  `${actual} differs from ${expected}`,
);

test("hand-computed combination, determinant-as-area and basis coordinates", () => {
  // a=(2,0), b=(1,1): det = 2*1 - 0*1 = 2. alpha*a+beta*b for (1.5,-0.5) = (2.5,-0.5).
  // Target (3,1) = 1*a + 1*b by Cramer's rule.
  const result = inspectSpan({ a: [2, 0], b: [1, 1], alpha: 1.5, beta: -0.5, target: [3, 1] });
  assert.deepEqual(result.combination, [2.5, -0.5]);
  close(result.determinant, 2);
  close(result.area, 2);
  assert.equal(result.isIndependent, true);
  assert.deepEqual(result.coordinates, [1, 1]);
  assert.deepEqual(result.reconstructedTarget, [3, 1]);
  assert.deepEqual(result.corners, [[3, 1], [1, -1], [-3, -1], [-1, 1]]);
});

test("parallelogram area equals |det| for a rotated basis", () => {
  // a=(1,2), b=(3,-1): det = 1*(-1) - 2*3 = -7, area 7 (orientation flips).
  const result = inspectSpan({ a: [1, 2], b: [3, -1], alpha: 0, beta: 0, target: [4, 1] });
  close(result.determinant, -7);
  close(result.area, 7);
  // 4 = alpha + 3 beta; 1 = 2 alpha - beta -> beta=1, alpha=1.
  assert.deepEqual(result.coordinates, [1, 1]);
});

test("dependent vectors have zero area, null coordinates and honest on-line reporting", () => {
  const onLine = inspectSpan({ a: [1, 1], b: [2, 2], alpha: 1, beta: 1, target: [3, 3] });
  close(onLine.determinant, 0);
  assert.equal(onLine.isIndependent, false);
  assert.equal(onLine.coordinates, null);
  assert.equal(onLine.reconstructedTarget, null);
  assert.equal(onLine.onLineThroughA, true);
  assert.deepEqual(onLine.combination, [3, 3]);

  const offLine = inspectSpan({ a: [1, 1], b: [2, 2], alpha: 0, beta: 0, target: [1, 0] });
  assert.equal(offLine.onLineThroughA, false);
});

test("zero vector collapses the span and is dependent", () => {
  const result = inspectSpan({ a: [0, 0], b: [1, 0], alpha: 2, beta: 3, target: [0, 2] });
  assert.equal(result.isIndependent, false);
  assert.equal(result.coordinates, null);
  assert.deepEqual(result.combination, [3, 0]);
});

test("rejects malformed vectors and out-of-range coefficients", () => {
  const base = { a: [1, 0], b: [0, 1], alpha: 1, beta: 1, target: [1, 1] };
  assert.throws(() => inspectSpan({ ...base, a: [1] }), /exactly 2/);
  assert.throws(() => inspectSpan({ ...base, b: [NaN, 0] }), /finite/);
  assert.throws(() => inspectSpan({ ...base, target: [5.5, 0] }), /between -5 and 5/);
  assert.throws(() => inspectSpan({ ...base, alpha: 3.5 }), /alpha.*between -3 and 3/);
});

test("span lesson routes the existing numerical core through its bounded local worker", () => {
  const component = fs.readFileSync(new URL("../../src/components/math/SpanLesson.tsx", import.meta.url), "utf8");
  const worker = fs.readFileSync(new URL("../../src/components/math/span.worker.ts", import.meta.url), "utf8");
  const engine = fs.readFileSync(new URL("../../../packages/compute-core/src/experiment-engine.ts", import.meta.url), "utf8");
  assert.match(component, /new JavaScriptRunCoordinator/u);
  assert.match(component, /runner\.start<SpanInspection>\("span-bases"/u);
  assert.doesNotMatch(component, /inspectSpan\(/u);
  assert.match(worker, /inspectSpan\(\{/u);
  assert.match(worker, /Object\.keys\(message\)\.length !== 9/u);
  assert.match(engine, /moduleId === "span-bases"/u);
});
