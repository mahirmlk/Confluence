import assert from "node:assert/strict";
import fs from "node:fs";
import test from "node:test";
import { inspectInfoTheory } from "@confluence/math-core/info-theory-core";

const close = (actual, expected, tolerance = 1e-12) => assert.ok(
  Math.abs(actual - expected) <= tolerance,
  `${actual} differs from ${expected}`,
);

test("identical distributions have zero KL and cross-entropy equal to entropy", () => {
  const result = inspectInfoTheory([2, 1, 1, 2], [2, 1, 1, 2]);
  close(result.klPQ, 0);
  close(result.klQP, 0);
  close(result.crossEntropyPQ, result.entropyP);
  close(result.jsDivergence, 0);
  // p = [1/3, 1/6, 1/6, 1/3]; H in bits = log2(6) - 1/3 * ... hand value:
  close(result.entropyPBits, -(1 / 3) * Math.log2(1 / 3) * 2 - (1 / 6) * Math.log2(1 / 6) * 2);
});

test("hand-computed asymmetric KL in both directions (p=[.6,.2,.1,.1], q=[.1,.2,.3,.4])", () => {
  const result = inspectInfoTheory([6, 2, 1, 1], [1, 2, 3, 4]);
  const expectedPQ = 0.6 * Math.log(6) + 0.1 * Math.log(1 / 3) + 0.1 * Math.log(0.25);
  const expectedQP = 0.1 * Math.log(1 / 6) + 0.3 * Math.log(3) + 0.4 * Math.log(4);
  close(result.klPQ, expectedPQ);
  close(result.klQP, expectedQP);
  assert.notEqual(result.klPQ, result.klQP);
  // Cross-entropy decomposition must hold exactly in both directions.
  close(result.crossEntropyPQ, result.entropyP + result.klPQ);
  close(result.crossEntropyQP, result.entropyQ + result.klQP);
  assert.ok(result.jsDivergence > 0 && result.jsDivergence <= Math.log(2));
});

test("support mismatch makes KL and cross-entropy infinite (null), never a large finite number", () => {
  const result = inspectInfoTheory([1, 1, 1, 1], [4, 0, 0, 0]);
  assert.equal(result.klPQ, null);
  assert.equal(result.crossEntropyPQ, null);
  // Reverse direction is finite: D(q||p) = ln 4 for q pointed, p uniform.
  close(result.klQP, Math.log(4));
  assert.ok(result.jsDivergence > 0 && result.jsDivergence < Math.log(2));
});

test("disjoint supports saturate JS divergence at ln 2", () => {
  const result = inspectInfoTheory([4, 4, 0, 0], [0, 0, 4, 4]);
  assert.equal(result.klPQ, null);
  assert.equal(result.klQP, null);
  close(result.jsDivergence, Math.log(2), 1e-12);
});

test("uniform distribution attains maximum entropy log2(4) = 2 bits", () => {
  const result = inspectInfoTheory([1, 1, 1, 1], [1, 1, 1, 1]);
  close(result.entropyPBits, 2);
  close(result.maxEntropy, Math.log(4));
});

test("rejects malformed, non-finite, out-of-range and all-zero weights", () => {
  assert.throws(() => inspectInfoTheory([1, 1, 1], [1, 1, 1, 1]), /exactly 4/);
  assert.throws(() => inspectInfoTheory([1, NaN, 1, 1], [1, 1, 1, 1]), /finite/);
  assert.throws(() => inspectInfoTheory([11, 0, 0, 0], [1, 1, 1, 1]), /between 0 and 10/);
  assert.throws(() => inspectInfoTheory([-1, 1, 1, 1], [1, 1, 1, 1]), /between 0 and 10/);
  assert.throws(() => inspectInfoTheory([0, 0, 0, 0], [1, 1, 1, 1]), /at least one positive/);
});

test("info-theory lesson routes the existing numerical core through its bounded local worker", () => {
  const component = fs.readFileSync(new URL("../../src/components/math/InfoTheoryLesson.tsx", import.meta.url), "utf8");
  const worker = fs.readFileSync(new URL("../../src/components/math/info-theory.worker.ts", import.meta.url), "utf8");
  const engine = fs.readFileSync(new URL("../../../packages/compute-core/src/experiment-engine.ts", import.meta.url), "utf8");
  assert.match(component, /new JavaScriptRunCoordinator/u);
  assert.match(component, /runner\.start<InfoTheoryInspection>\("info-theory"/u);
  assert.doesNotMatch(component, /inspectInfoTheory\(/u);
  assert.match(worker, /inspectInfoTheory\(request\.p, request\.q\)/u);
  assert.match(worker, /Object\.keys\(message\)\.length !== 6/u);
  assert.match(engine, /moduleId === "info-theory"/u);
});
