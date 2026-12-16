import assert from "node:assert/strict";
import fs from "node:fs";
import test from "node:test";
import { inspectOptimization } from "@confluence/math-core/optimization-core";

const close = (actual, expected, tolerance = 1e-12) => assert.ok(
  Math.abs(actual - expected) <= tolerance,
  `${actual} differs from ${expected}`,
);

test("one GD step matches hand computation on the quadratic", () => {
  // f = 0.5*(2x^2 + y^2), grad at (1,2) = (2,2); lr 0.1 -> (0.8, 1.8), f = 2.26
  const result = inspectOptimization({ a: 2, b: 1, startX: 1, startY: 2, method: "gd", lr: 0.1, steps: 1 });
  close(result.finalPoint[0], 0.8);
  close(result.finalPoint[1], 1.8);
  close(result.finalValue, 2.26);
  close(result.losses[0], 3);
  assert.equal(result.trajectory.length, 2);
  assert.equal(result.diverged, false);
});

test("momentum's first step equals GD (zero initial velocity)", () => {
  const gd = inspectOptimization({ a: 2, b: 1, startX: 1, startY: 2, method: "gd", lr: 0.1, steps: 1 });
  const momentum = inspectOptimization({ a: 2, b: 1, startX: 1, startY: 2, method: "momentum", lr: 0.1, steps: 1 });
  assert.deepEqual(momentum.finalPoint, gd.finalPoint);
});

test("Adam's first step is approximately lr * sign(gradient)", () => {
  const result = inspectOptimization({ a: 2, b: 1, startX: 1, startY: 2, method: "adam", lr: 0.1, steps: 1 });
  close(result.finalPoint[0], 0.9, 1e-6);
  close(result.finalPoint[1], 1.9, 1e-6);
});

test("GD diverges past the stability limit lr < 2/max(a,b) on ill-conditioned curvature", () => {
  const result = inspectOptimization({ a: 9, b: 0.5, startX: 2.5, startY: 2.5, method: "gd", lr: 0.3, steps: 60 });
  assert.equal(result.diverged, true);
  assert.ok(result.stepsExecuted < 60, "divergence should stop the run early");
  const stable = inspectOptimization({ a: 9, b: 0.5, startX: 2.5, startY: 2.5, method: "gd", lr: 0.1, steps: 60 });
  assert.equal(stable.diverged, false);
  assert.ok(stable.finalValue < stable.losses[0]);
});

test("Adam reaches a far smaller loss than diverging GD at the same rate", () => {
  const adam = inspectOptimization({ a: 9, b: 0.5, startX: 2.5, startY: 2.5, method: "adam", lr: 0.3, steps: 60 });
  assert.equal(adam.diverged, false);
  assert.ok(adam.finalValue < 0.01, `adam final ${adam.finalValue}`);
  close(adam.conditionNumber, 18);
});

test("rejects out-of-range curvature, steps, lr and unknown methods", () => {
  const base = { a: 2, b: 1, startX: 1, startY: 2, method: "gd", lr: 0.1, steps: 10 };
  assert.throws(() => inspectOptimization({ ...base, a: 0 }), /between 0.1 and 10/);
  assert.throws(() => inspectOptimization({ ...base, steps: 0 }), /from 1 through 200/);
  assert.throws(() => inspectOptimization({ ...base, lr: 0 }), /between 0.001 and 2/);
  assert.throws(() => inspectOptimization({ ...base, startX: 3.5 }), /between -3 and 3/);
  assert.throws(() => inspectOptimization({ ...base, method: "rmsprop" }), /Unknown method/);
});

test("optimization lesson routes the existing numerical core through its bounded local worker", () => {
  const component = fs.readFileSync(new URL("../../src/components/math/OptimizationLesson.tsx", import.meta.url), "utf8");
  const worker = fs.readFileSync(new URL("../../src/components/math/optimization.worker.ts", import.meta.url), "utf8");
  const engine = fs.readFileSync(new URL("../../../packages/compute-core/src/experiment-engine.ts", import.meta.url), "utf8");
  assert.match(component, /new JavaScriptRunCoordinator/u);
  assert.match(component, /runner\.start<OptimizationInspection>\("optimization"/u);
  assert.doesNotMatch(component, /inspectOptimization\(/u);
  assert.match(worker, /inspectOptimization\(\{/u);
  assert.match(worker, /Object\.keys\(message\)\.length !== 11/u);
  assert.match(engine, /moduleId === "optimization"/u);
});
