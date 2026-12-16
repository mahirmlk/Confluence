import assert from "node:assert/strict";
import fs from "node:fs";
import test from "node:test";
import { inspectDerivatives } from "@confluence/math-core/derivatives-core";

const close = (actual, expected, tolerance = 1e-12) => assert.ok(
  Math.abs(actual - expected) <= tolerance,
  `${actual} differs from ${expected}`,
);

test("cubic hill: hand values, critical classification and inflection", () => {
  // f(x) = -x^3 + 3x; at x=0.5: f=1.375, f'=-3x^2+3=2.25, f''=-6x=-3
  const result = inspectDerivatives({ a: -1, b: 0, c: 3, d: 0, x: 0.5 });
  close(result.fx, 1.375);
  close(result.fpx, 2.25);
  close(result.fppx, -3);
  assert.ok(result.fdDeviation < 1e-8);
  assert.deepEqual(result.criticalPoints, [
    { x: -1, kind: "local-min" },
    { x: 1, kind: "local-max" },
  ]);
  close(result.inflectionX, 0);
  // Secant over [0, 1]: (f(1)-f(0))/1 = 2 exactly for this cubic at h=0.5 around 0.5.
  close(result.secantSlope, 2, 1e-12);
  close(result.tangentIntercept, 1.375 - 2.25 * 0.5);
});

test("quadratic bowl: single classified minimum at the vertex", () => {
  const result = inspectDerivatives({ a: 0, b: 1, c: 0, d: -1, x: 1.5 });
  close(result.fx, 1.25);
  close(result.fpx, 3);
  close(result.fppx, 2);
  assert.deepEqual(result.criticalPoints, [{ x: 0, kind: "local-min" }]);
  assert.equal(result.inflectionX, null);
});

test("x^3 has a stationary (non-extremum) critical point at 0", () => {
  const result = inspectDerivatives({ a: 1, b: 0, c: 0, d: 0, x: 2 });
  close(result.fx, 8);
  close(result.fpx, 12);
  close(result.fppx, 12);
  assert.deepEqual(result.criticalPoints, [{ x: 0, kind: "stationary" }]);
});

test("linear and constant functions report no critical points", () => {
  const linear = inspectDerivatives({ a: 0, b: 0, c: 2, d: 1, x: 0 });
  close(linear.fpx, 2);
  assert.deepEqual(linear.criticalPoints, []);
  const constant = inspectDerivatives({ a: 0, b: 0, c: 0, d: 3, x: 1 });
  close(constant.fx, 3);
  close(constant.fpx, 0);
  assert.deepEqual(constant.criticalPoints, []);
});

test("rejects out-of-range coefficients and points", () => {
  const base = { a: -1, b: 0, c: 3, d: 0, x: 0.5 };
  assert.throws(() => inspectDerivatives({ ...base, a: 3.5 }), /between -3 and 3/);
  assert.throws(() => inspectDerivatives({ ...base, x: NaN }), /finite/);
  assert.throws(() => inspectDerivatives({ ...base, x: 3.5 }), /between -3 and 3/);
  assert.throws(() => inspectDerivatives({ ...base, c: Infinity }), /finite/);
});

test("derivatives lesson routes the existing numerical core through its bounded local worker", () => {
  const component = fs.readFileSync(new URL("../../src/components/math/DerivativesLesson.tsx", import.meta.url), "utf8");
  const worker = fs.readFileSync(new URL("../../src/components/math/derivatives.worker.ts", import.meta.url), "utf8");
  const engine = fs.readFileSync(new URL("../../../packages/compute-core/src/experiment-engine.ts", import.meta.url), "utf8");
  assert.match(component, /new JavaScriptRunCoordinator/u);
  assert.match(component, /runner\.start<DerivativesInspection>\("derivatives"/u);
  assert.doesNotMatch(component, /inspectDerivatives\(/u);
  assert.match(worker, /inspectDerivatives\(\{/u);
  assert.match(worker, /Object\.keys\(message\)\.length !== 9/u);
  assert.match(engine, /moduleId === "derivatives"/u);
});
