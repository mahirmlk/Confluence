import assert from "node:assert/strict";
import { test } from "node:test";
import { inspectContinuous, normalCdf, normalPpf, CONTINUOUS_LIMITS } from "../../node_modules/@confluence/math-core/src/continuous-core.mjs";

const closeTo = (actual, expected, tolerance, label) => {
  assert.ok(Math.abs(actual - expected) <= tolerance, `${label}: ${actual} vs ${expected}`);
};

test("normal CDF/PPF match known values within approximation tolerance", () => {
  closeTo(normalCdf(0), 0.5, 1e-7, "Phi(0)");
  closeTo(normalCdf(1), 0.841344746, 1e-6, "Phi(1)");
  closeTo(normalCdf(1.96), 0.975002104, 1e-6, "Phi(1.96)");
  closeTo(normalCdf(-1.96), 0.024997896, 1e-6, "Phi(-1.96)");
  for (const z of [-2.5, -0.7, 0.3, 1.27, 3]) {
    closeTo(normalPpf(normalCdf(z)), z, 1e-5, `roundtrip z=${z}`);
  }
  closeTo(normalPpf(0.975), 1.959964, 1e-5, "ppf .975");
});

test("normal moments, interval probability, and curve are exact", () => {
  const result = inspectContinuous({ distribution: "normal", mean: 1, stdDev: 2, a: -1, b: 3 });
  assert.equal(result.distribution, "normal");
  assert.deepEqual(result.parameters, { mean: 1, stdDev: 2 });
  closeTo(result.probabilityBetween, normalCdf(1) - normalCdf(-1), 1e-12, "between");
  closeTo(result.probabilityBelowA + result.probabilityBetween + result.probabilityAboveB, 1, 1e-9, "parts sum");
  assert.equal(result.mean, 1);
  assert.equal(result.variance, 4);
  assert.equal(result.median, 1);
  closeTo(result.q975 - result.q025, 2 * 2 * 1.959964, 1e-4, "95% width");
  assert.deepEqual(result.modes, [1]);
  assert.equal(result.curveX.length, 61);
  assert.equal(result.curvePdf.length, 61);
  const peak = Math.max(...result.curvePdf);
  closeTo(peak, 1 / (2 * Math.sqrt(2 * Math.PI)), 1e-3, "peak density");
});

test("exponential closed forms are exact", () => {
  const rate = 0.5;
  const result = inspectContinuous({ distribution: "exponential", rate, a: 1, b: 3 });
  assert.deepEqual(result.parameters, { rate });
  closeTo(result.probabilityBelowA, 1 - Math.exp(-0.5), 1e-12, "below");
  closeTo(result.probabilityBetween, Math.exp(-0.5) - Math.exp(-1.5), 1e-12, "between");
  closeTo(result.probabilityAboveB, Math.exp(-1.5), 1e-12, "above");
  assert.equal(result.mean, 2);
  assert.equal(result.variance, 4);
  closeTo(result.median, Math.log(2) / rate, 1e-12, "median");
  closeTo(result.q975, -Math.log(0.025) / rate, 1e-12, "q975");
  assert.deepEqual(result.modes, [0]);
  assert.equal(result.curveX[0], 0);
});

test("continuous validation rejects out-of-contract inputs", () => {
  assert.throws(() => inspectContinuous({ distribution: "normal", mean: 6, stdDev: 1, a: 0, b: 1 }), RangeError);
  assert.throws(() => inspectContinuous({ distribution: "normal", mean: 0, stdDev: 0.05, a: 0, b: 1 }), RangeError);
  assert.throws(() => inspectContinuous({ distribution: "exponential", rate: 0, a: 0, b: 1 }), RangeError);
  assert.throws(() => inspectContinuous({ distribution: "exponential", rate: 1, a: -1, b: 1 }), RangeError);
  assert.throws(() => inspectContinuous({ distribution: "normal", mean: 0, stdDev: 1, a: 2, b: 1 }), RangeError);
  assert.throws(() => inspectContinuous({ distribution: "uniform", a: 0, b: 1 }), RangeError);
  assert.equal(CONTINUOUS_LIMITS.curvePoints, 61);
});
