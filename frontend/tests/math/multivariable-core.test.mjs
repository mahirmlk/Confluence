import assert from "node:assert/strict";
import fs from "node:fs";
import test from "node:test";
import { inspectMultivariable } from "@confluence/math-core/multivariable-core";

const close = (actual, expected, tolerance = 1e-12) => assert.ok(
  Math.abs(actual - expected) <= tolerance,
  `${actual} differs from ${expected}`,
);

test("bowl: gradient, Hessian classification and stationary point by hand", () => {
  // f = x^2 + y^2 - 2x - 2y; grad = (2x-2, 2y-2); H = 2I (det 4); stationary (1,1), f=-2.
  const atOrigin = inspectMultivariable({ a: 1, b: 0, c: 1, d: -2, e: -2, x: 0, y: 0, thetaDeg: 0 });
  close(atOrigin.fx, 0);
  assert.deepEqual(atOrigin.gradient, [-2, -2]);
  close(atOrigin.hessianDeterminant, 4);
  assert.equal(atOrigin.classification, "local-min");
  assert.deepEqual(atOrigin.stationaryPoint, [1, 1]);
  close(atOrigin.directionalDerivative, -2);
  assert.ok(atOrigin.fdDeviationX < 1e-8 && atOrigin.fdDeviationY < 1e-8);

  const atStationary = inspectMultivariable({ a: 1, b: 0, c: 1, d: -2, e: -2, x: 1, y: 1, thetaDeg: 45 });
  assert.deepEqual(atStationary.gradient, [0, 0]);
  close(atStationary.fx, -2);
  close(atStationary.gradientNorm, 0);
});

test("cross term enters both partials and the Hessian off-diagonal", () => {
  // f = x^2 + xy + 2y^2 at (1,1): fx = 2x + y = 3; fy = x + 4y = 5; H=[[2,1],[1,4]], det 7.
  const result = inspectMultivariable({ a: 1, b: 1, c: 2, d: 0, e: 0, x: 1, y: 1, thetaDeg: 0 });
  assert.deepEqual(result.gradient, [3, 5]);
  assert.deepEqual(result.hessian, [[2, 1], [1, 4]]);
  close(result.hessianDeterminant, 7);
  assert.equal(result.classification, "local-min");
  // Directional derivative at theta=90 is exactly the y-partial.
  const north = inspectMultivariable({ a: 1, b: 1, c: 2, d: 0, e: 0, x: 1, y: 1, thetaDeg: 90 });
  close(north.directionalDerivative, 5, 1e-12);
});

test("saddle classification when the Hessian determinant is negative", () => {
  const result = inspectMultivariable({ a: 1, b: 0, c: -1, d: 0, e: 0, x: 1, y: 1, thetaDeg: 90 });
  assert.equal(result.classification, "saddle");
  close(result.hessianDeterminant, -4);
  assert.deepEqual(result.gradient, [2, -2]);
  assert.deepEqual(result.stationaryPoint, [0, 0]);
});

test("degenerate Hessian (det 0) reports no stationary point", () => {
  const result = inspectMultivariable({ a: 1, b: 2, c: 1, d: 0, e: 0, x: 1, y: 1, thetaDeg: 0 });
  close(result.hessianDeterminant, 0);
  assert.equal(result.classification, "degenerate");
  assert.equal(result.stationaryPoint, null);
});

test("rejects out-of-range coefficients, points and angles", () => {
  const base = { a: 1, b: 0, c: 1, d: 0, e: 0, x: 0, y: 0, thetaDeg: 0 };
  assert.throws(() => inspectMultivariable({ ...base, a: 3.5 }), /between -3 and 3/);
  assert.throws(() => inspectMultivariable({ ...base, x: NaN }), /finite/);
  assert.throws(() => inspectMultivariable({ ...base, thetaDeg: 361 }), /between 0 and 360/);
  assert.throws(() => inspectMultivariable({ ...base, thetaDeg: -1 }), /between 0 and 360/);
});

test("multivariable lesson routes the existing numerical core through its bounded local worker", () => {
  const component = fs.readFileSync(new URL("../../src/components/math/MultivariableLesson.tsx", import.meta.url), "utf8");
  const worker = fs.readFileSync(new URL("../../src/components/math/multivariable.worker.ts", import.meta.url), "utf8");
  const engine = fs.readFileSync(new URL("../../../packages/compute-core/src/experiment-engine.ts", import.meta.url), "utf8");
  assert.match(component, /new JavaScriptRunCoordinator/u);
  assert.match(component, /runner\.start<MultivariableInspection>\("multivariable-calculus"/u);
  assert.doesNotMatch(component, /inspectMultivariable\(/u);
  assert.match(worker, /inspectMultivariable\(\{/u);
  assert.match(worker, /Object\.keys\(message\)\.length !== 12/u);
  assert.match(engine, /moduleId === "multivariable-calculus"/u);
});
