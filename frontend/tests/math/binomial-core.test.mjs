import assert from "node:assert/strict";
import fs from "node:fs";
import test from "node:test";
import { inspectBinomial } from "@confluence/math-core/binomial-core";

const close = (actual, expected, tolerance = 1e-12) => assert.ok(
  Math.abs(actual - expected) <= tolerance,
  `${actual} differs from ${expected}`,
);

function binomCoeff(n, k) {
  let result = 1;
  for (let i = 0; i < k; i += 1) result = (result * (n - i)) / (i + 1);
  return result;
}

test("fair coin n=4 matches the hand-computed distribution", () => {
  const result = inspectBinomial(4, 0.5, 1);
  assert.deepEqual(result.pmf.map((value) => Math.round(value * 16)), [1, 4, 6, 4, 1]);
  close(result.cdfThroughK, 5 / 16);
  close(result.tailAtLeastK, 15 / 16);
  close(result.mean, 2);
  close(result.variance, 1);
  assert.deepEqual(result.modes, [2]);
});

test("n=10 p=0.3 matches direct combinatorial computation for every outcome", () => {
  const result = inspectBinomial(10, 0.3, 5);
  for (let j = 0; j <= 10; j += 1) {
    close(result.pmf[j], binomCoeff(10, j) * 0.3 ** j * 0.7 ** (10 - j), 1e-12);
  }
  close(result.pmf.reduce((sum, value) => sum + value, 0), 1, 1e-12);
  close(result.probabilityExactlyK, binomCoeff(10, 5) * 0.3 ** 5 * 0.7 ** 5);
  close(result.expectedCountPerThousand, 1000 * result.probabilityExactlyK, 1e-9);
  assert.deepEqual(result.modes, [3]);
});

test("Bernoulli edge case n=1 and boundary k values", () => {
  const result = inspectBinomial(1, 0.25, 0);
  close(result.pmf[0], 0.75);
  close(result.pmf[1], 0.25);
  close(result.cdfThroughK, 0.75);
  close(result.tailAtLeastK, 1);
  const atTop = inspectBinomial(5, 0.5, 5);
  close(atTop.cdfThroughK, 1);
  close(atTop.tailAtLeastK, 1 / 32);
});

test("cdf and tail are complementary around k", () => {
  const result = inspectBinomial(12, 0.4, 6);
  const below = result.pmf.slice(0, 6).reduce((sum, value) => sum + value, 0);
  close(below + result.tailAtLeastK, 1, 1e-12);
  close(result.cdfThroughK, below + result.pmf[6], 1e-12);
});

test("rejects out-of-range trials, probabilities and k", () => {
  assert.throws(() => inspectBinomial(0, 0.5, 0), /integer from 1 through 30/);
  assert.throws(() => inspectBinomial(31, 0.5, 0), /integer from 1 through 30/);
  assert.throws(() => inspectBinomial(2.5, 0.5, 0), /integer/);
  assert.throws(() => inspectBinomial(10, 0, 0), /greater than 0/);
  assert.throws(() => inspectBinomial(10, 1, 0), /less than 1/);
  assert.throws(() => inspectBinomial(10, NaN, 0), /finite/);
  assert.throws(() => inspectBinomial(10, 0.5, 11), /through n/);
});

test("binomial lesson routes the existing numerical core through its bounded local worker", () => {
  const component = fs.readFileSync(new URL("../../src/components/math/DiscreteProbabilityLesson.tsx", import.meta.url), "utf8");
  const worker = fs.readFileSync(new URL("../../src/components/math/binomial.worker.ts", import.meta.url), "utf8");
  const engine = fs.readFileSync(new URL("../../../packages/compute-core/src/experiment-engine.ts", import.meta.url), "utf8");
  assert.match(component, /new JavaScriptRunCoordinator/u);
  assert.match(component, /runner\.start<BinomialInspection>\("discrete-probability"/u);
  assert.doesNotMatch(component, /inspectBinomial\(/u);
  assert.match(worker, /inspectBinomial\(request\.n, request\.p, request\.k\)/u);
  assert.match(worker, /Object\.keys\(message\)\.length !== 7/u);
  assert.match(engine, /moduleId === "discrete-probability"/u);
});
