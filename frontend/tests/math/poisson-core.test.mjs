import assert from "node:assert/strict";
import { test } from "node:test";
import { inspectPoisson, POISSON_LIMITS } from "../../node_modules/@confluence/math-core/src/poisson-core.mjs";

const directPmf = (lambda, j) => {
  let logFactorial = 0;
  for (let i = 2; i <= j; i += 1) logFactorial += Math.log(i);
  return Math.exp(-lambda + j * Math.log(lambda) - logFactorial);
};

test("Poisson PMF matches the direct formula and normalizes", () => {
  for (const [lambda, k] of [[3, 5], [0.5, 0], [1, 1], [10, 12], [20, 25]]) {
    const result = inspectPoisson(lambda, k);
    assert.equal(result.pmf.length > k, true);
    for (let j = 0; j < result.pmf.length; j += 1) {
      assert.ok(Math.abs(result.pmf[j] - directPmf(lambda, j)) <= 1e-12 * Math.max(1, result.pmf[j]), `lambda=${lambda} j=${j}`);
    }
    const sum = result.pmf.reduce((total, value) => total + value, 0);
    assert.ok(Math.abs(sum - 1) < 1e-9, `sum=${sum}`);
    assert.ok(Math.abs(result.probabilityExactlyK - directPmf(lambda, k)) <= 1e-12);
    assert.ok(Math.abs(result.cdfThroughK - result.pmf.slice(0, k + 1).reduce((a, b) => a + b, 0)) < 1e-12);
    assert.ok(Math.abs(result.tailAtLeastK - (1 - result.pmf.slice(0, k).reduce((a, b) => a + b, 0))) < 1e-9);
    assert.equal(result.mean, lambda);
    assert.equal(result.variance, lambda);
  }
});

test("Poisson modes follow the ratio rule including integer ties", () => {
  assert.deepEqual(inspectPoisson(3, 0).modes, [2, 3]);
  assert.deepEqual(inspectPoisson(2.5, 0).modes, [2]);
  assert.deepEqual(inspectPoisson(0.5, 0).modes, [0]);
  assert.deepEqual(inspectPoisson(1, 0).modes, [0, 1]);
});

test("Poisson validation rejects out-of-contract inputs", () => {
  assert.throws(() => inspectPoisson(0, 0), RangeError);
  assert.throws(() => inspectPoisson(21, 0), RangeError);
  assert.throws(() => inspectPoisson("3", 0), TypeError);
  assert.throws(() => inspectPoisson(3, -1), RangeError);
  assert.throws(() => inspectPoisson(3, 1.5), RangeError);
  assert.equal(POISSON_LIMITS.maxLambda, 20);
  assert.equal(POISSON_LIMITS.maxSupport, 80);
});
