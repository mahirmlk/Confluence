import assert from "node:assert/strict";
import fs from "node:fs";
import test from "node:test";
import {
  FLOW_TARGETS,
  flowVelocity,
  runFlowMatchingExperiment,
} from "@confluence/generative-core/flow-core";

const close = (actual, expected, tolerance = 1e-12) => assert.ok(
  Math.abs(actual - expected) <= tolerance,
  `${actual} differs from ${expected}`,
);

test("velocity at t=0 equals prior mean minus the point (exact identity)", () => {
  const target = FLOW_TARGETS["two-blobs"];
  // Prior mean of the symmetric two-blob target is (0, 0); at t=0 the
  // posterior over components is still the prior, so v(x, 0) = -x.
  const velocity = flowVelocity([1, 2], 0, target);
  close(velocity[0], -1);
  close(velocity[1], -2);
  const shifted = FLOW_TARGETS["shifted-blob"];
  const shiftedVelocity = flowVelocity([0, 0], 0, shifted);
  close(shiftedVelocity[0], 1.5);
  close(shiftedVelocity[1], 1);
});

test("velocity at a blob centre at t=1 points from the source mean through the centre", () => {
  const target = FLOW_TARGETS["two-blobs"];
  // At t=1, gain = 1 and the owning component dominates, so v(mu_k, 1) = mu_k
  // for x0 ~ N(0, I): E[x1 - x0 | x1 = mu_k] = mu_k - E[x0] = mu_k.
  const velocity = flowVelocity([2, 0], 1, target);
  close(velocity[0], 2, 1e-9);
  close(velocity[1], 0, 1e-9);
});

test("seeded runs are deterministic and change with the seed", () => {
  const options = { targetId: "two-blobs", particleCount: 64, steps: 16, method: "euler", seed: 42 };
  const first = runFlowMatchingExperiment(options);
  const second = runFlowMatchingExperiment(options);
  assert.deepEqual(first.finalPoints, second.finalPoints);
  const other = runFlowMatchingExperiment({ ...options, seed: 43 });
  assert.notDeepEqual(first.finalPoints, other.finalPoints);
  assert.equal(first.trajectories.length, 64);
  assert.equal(first.trajectories[0].length, 17);
  assert.deepEqual(first.trajectories[0][0], first.starts[0]);
});

test("final distribution matches theoretical target moments within sampling tolerance", () => {
  const result = runFlowMatchingExperiment({
    targetId: "two-blobs", particleCount: 512, steps: 32, method: "midpoint", seed: 42,
  });
  for (const dim of [0, 1]) {
    close(result.finalSummary.mean[dim], result.targetSummary.mean[dim], 0.15);
    close(result.finalSummary.stdDev[dim], result.targetSummary.stdDev[dim], 0.15);
  }
  const shifted = runFlowMatchingExperiment({
    targetId: "shifted-blob", particleCount: 256, steps: 32, method: "midpoint", seed: 7,
  });
  close(shifted.finalSummary.mean[0], 1.5, 0.15);
  close(shifted.finalSummary.mean[1], 1, 0.15);
});

test("midpoint reaches the target spread with far fewer steps than Euler at the same budget", () => {
  const base = { targetId: "two-blobs", particleCount: 256, steps: 8, seed: 42 };
  const euler = runFlowMatchingExperiment({ ...base, method: "euler" });
  const midpoint = runFlowMatchingExperiment({ ...base, method: "midpoint" });
  const spreadError = (summary) => Math.hypot(
    summary.finalSummary.stdDev[0] - summary.targetSummary.stdDev[0],
    summary.finalSummary.stdDev[1] - summary.targetSummary.stdDev[1],
  );
  // Reference values at seed 42: Euler(8) ≈ 0.227, midpoint(8) ≈ 0.042.
  assert.ok(spreadError(midpoint) < 0.12, `midpoint spread error ${spreadError(midpoint)} should be ≤ 0.12`);
  assert.ok(spreadError(midpoint) < spreadError(euler), "midpoint should beat Euler at equal steps");
});

test("rejects out-of-bounds controls with explicit errors", () => {
  const base = { targetId: "two-blobs", particleCount: 64, steps: 16, method: "euler", seed: 42 };
  assert.throws(() => runFlowMatchingExperiment({ ...base, particleCount: 16 }), /Particle count/);
  assert.throws(() => runFlowMatchingExperiment({ ...base, steps: 4 }), /Integration steps/);
  assert.throws(() => runFlowMatchingExperiment({ ...base, seed: -1 }), /Seed/);
  assert.throws(() => runFlowMatchingExperiment({ ...base, method: "rk4" }), /Integration method/);
  assert.throws(() => runFlowMatchingExperiment({ ...base, targetId: "ring" }), /Unknown flow target/);
  assert.throws(() => flowVelocity([0, 0], 1.5, FLOW_TARGETS["two-blobs"]), /between 0 and 1/);
});

test("flow section routes the analytic kernel through its bounded local worker", () => {
  const component = fs.readFileSync(new URL("../../src/app/labs/generative/FlowMatchingSection.tsx", import.meta.url), "utf8");
  const worker = fs.readFileSync(new URL("../../src/app/labs/generative/flow.worker.ts", import.meta.url), "utf8");
  const page = fs.readFileSync(new URL("../../src/app/labs/generative/GenerativeDiffusionLab.tsx", import.meta.url), "utf8");
  const engine = fs.readFileSync(new URL("../../../packages/compute-core/src/experiment-engine.ts", import.meta.url), "utf8");
  assert.match(component, /new JavaScriptRunCoordinator/u);
  assert.match(component, /runner\.start<FlowMatchingResult>\("flow-matching"/u);
  assert.match(component, /prefers-reduced-motion/u);
  assert.doesNotMatch(component, /runFlowMatchingExperiment\(/u);
  assert.match(worker, /runFlowMatchingExperiment\(message\.options\)/u);
  assert.match(worker, /algorithm: "flow-matching"/u);
  assert.match(page, /<FlowMatchingSection \/>/u);
  assert.match(engine, /moduleId === "flow-matching"/u);
});
