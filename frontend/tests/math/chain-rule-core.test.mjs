import assert from "node:assert/strict";
import fs from "node:fs";
import test from "node:test";
import { inspectChainRule } from "@confluence/math-core/chain-rule-core";

const close = (actual, expected, tolerance = 1e-12) => assert.ok(
  Math.abs(actual - expected) <= tolerance,
  `${actual} differs from ${expected}`,
);

test("hand-computed identity chain: forward values, local derivatives, backward products", () => {
  // pre = 3*2+1 = 7; z = 7; L = 0.5*(7-4)^2 = 4.5
  // dL/dz = 3; dL/dw = 3*1*2 = 6; dL/db = 3; dL/dx = 3*1*3 = 9
  const result = inspectChainRule({ x: 2, w: 3, b: 1, target: 4, lr: 0.1, activation: "identity" });
  close(result.preActivation, 7);
  close(result.z, 7);
  close(result.loss, 4.5);
  close(result.localDerivatives.dLossDZ, 3);
  close(result.localDerivatives.dActivationDPre, 1);
  close(result.localDerivatives.dPreDW, 2);
  close(result.gradients.dLdW, 6);
  close(result.gradients.dLdB, 3);
  close(result.gradients.dLdX, 9);
  assert.ok(result.finiteDifferenceDeviation < 1e-8, `fd deviation ${result.finiteDifferenceDeviation}`);
  // One step: w' = 3 - 0.1*6 = 2.4, b' = 1 - 0.3 = 0.7; pre' = 5.5; L' = 0.5*1.5^2 = 1.125
  close(result.gradientStep.nextW, 2.4);
  close(result.gradientStep.nextB, 0.7);
  close(result.gradientStep.nextLoss, 1.125);
});

test("sigmoid at zero has derivative 1/4 and matching finite-difference gradient", () => {
  const result = inspectChainRule({ x: 1, w: 0, b: 0, target: 1, lr: 0.5, activation: "sigmoid" });
  close(result.z, 0.5);
  close(result.localDerivatives.dActivationDPre, 0.25);
  close(result.gradients.dLdW, -0.125);
  assert.ok(result.finiteDifferenceDeviation < 1e-8);
});

test("tanh at zero has derivative 1 and saturates for large pre-activations", () => {
  const atZero = inspectChainRule({ x: 1, w: 1, b: -1, target: 0.5, lr: 0.2, activation: "tanh" });
  close(atZero.localDerivatives.dActivationDPre, 1);
  const saturated = inspectChainRule({ x: 5, w: 5, b: 5, target: 0, lr: 0.1, activation: "tanh" });
  assert.ok(saturated.localDerivatives.dActivationDPre < 1e-12, "tanh derivative should vanish in saturation");
  assert.ok(saturated.finiteDifferenceDeviation < 1e-6);
});

test("dead ReLU blocks all gradients and finite differences agree", () => {
  const result = inspectChainRule({ x: 2, w: -1, b: 0.5, target: 1, lr: 0.5, activation: "relu" });
  assert.equal(result.isDeadRelu, true);
  close(result.preActivation, -1.5);
  close(result.z, 0);
  close(result.gradients.dLdW, 0);
  close(result.gradients.dLdB, 0);
  close(result.finiteDifferenceGradW, 0, 1e-9);
  // Gradient step cannot move a dead ReLU.
  close(result.gradientStep.nextLoss, result.loss);
});

test("rejects out-of-range scalars, negative learning rate and unknown activations", () => {
  const base = { x: 1, w: 1, b: 0, target: 0, lr: 0.1, activation: "identity" };
  assert.throws(() => inspectChainRule({ ...base, x: 5.01 }), /between -5 and 5/);
  assert.throws(() => inspectChainRule({ ...base, w: NaN }), /finite/);
  assert.throws(() => inspectChainRule({ ...base, lr: -0.1 }), /lr must be between 0 and 1/);
  assert.throws(() => inspectChainRule({ ...base, lr: 1.5 }), /between -1 and 1/);
  assert.throws(() => inspectChainRule({ ...base, activation: "gelu" }), /Unknown activation/);
});

test("chain-rule lesson routes the existing numerical core through its bounded local worker", () => {
  const component = fs.readFileSync(new URL("../../src/components/math/ChainRuleLesson.tsx", import.meta.url), "utf8");
  const worker = fs.readFileSync(new URL("../../src/components/math/chain-rule.worker.ts", import.meta.url), "utf8");
  const engine = fs.readFileSync(new URL("../../../packages/compute-core/src/experiment-engine.ts", import.meta.url), "utf8");
  assert.match(component, /new JavaScriptRunCoordinator/u);
  assert.match(component, /runner\.start<ChainRuleInspection>\("chain-rule"/u);
  assert.doesNotMatch(component, /inspectChainRule\(/u);
  assert.match(worker, /inspectChainRule\(\{/u);
  assert.match(worker, /Object\.keys\(message\)\.length !== 10/u);
  assert.match(engine, /moduleId === "chain-rule"/u);
});
