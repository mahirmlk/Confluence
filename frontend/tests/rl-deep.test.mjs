import assert from "node:assert/strict";
import fs from "node:fs";
import test from "node:test";
import {
  DEFAULT_GRID,
  evaluateGreedy,
  trainTd,
} from "@confluence/rl-core/gridworld";
import { trainDqn, trainPolicyGradient } from "@confluence/rl-core/deep-rl";

test("DQN learns the default grid to full greedy success within budget, deterministically", () => {
  const result = trainDqn(DEFAULT_GRID, { steps: 4000, seed: 42 });
  assert.ok(result.finalEvaluation.taskSuccessRate >= 0.9, `success ${result.finalEvaluation.taskSuccessRate}`);
  assert.ok(result.targetSyncs > 0);
  assert.ok(result.replaySize > 0);
  assert.equal(result.curve[0].step, 0);
  assert.equal(result.curve.at(-1).step, 4000);
  assert.equal(result.qMatrix.length, 25);
  assert.ok(result.qMatrix.every((row) => row.length === 4 && row.every(Number.isFinite)));
  const again = trainDqn(DEFAULT_GRID, { steps: 4000, seed: 42 });
  assert.deepEqual(again.qMatrix, result.qMatrix, "identical seeds replay identical Q networks");
});

test("DQN respects bounds and rejects invalid configs", () => {
  assert.throws(() => trainDqn(DEFAULT_GRID, { steps: 10 }), /Steps/);
  assert.throws(() => trainDqn(DEFAULT_GRID, { hiddenUnits: 999 }), /Hidden units/);
  assert.throws(() => trainDqn(DEFAULT_GRID, { epsilonEnd: 0.9, epsilonStart: 0.1 }), /Epsilon end/);
  assert.throws(() => trainDqn({ ...DEFAULT_GRID, width: 99 }, {}), /cells/);
});

test("PPO-style policy gradient improves greedy success and is deterministic", () => {
  const result = trainPolicyGradient(DEFAULT_GRID, { batches: 25, batchSteps: 512, epochsPerBatch: 4, learningRate: 0.1, seed: 42 });
  assert.ok(result.finalEvaluation.taskSuccessRate >= 0.9, `success ${result.finalEvaluation.taskSuccessRate}`);
  assert.ok(result.finalEvaluation.taskSuccessRate >= result.initialEvaluation.taskSuccessRate);
  assert.equal(result.curve.length, 26);
  assert.equal(result.preferences.length, 25);
  assert.ok(result.preferences.every((row) => row.length === 4 && row.every(Number.isFinite)));
  const again = trainPolicyGradient(DEFAULT_GRID, { batches: 25, batchSteps: 512, epochsPerBatch: 4, learningRate: 0.1, seed: 42 });
  assert.deepEqual(again.preferences, result.preferences);
  assert.throws(() => trainPolicyGradient(DEFAULT_GRID, { batches: 0 }), /Batches/);
  assert.throws(() => trainPolicyGradient(DEFAULT_GRID, { learningRate: 99 }), /Learning rate/);
});

test("tabular baseline on the same budget is reported honestly (it is strong here)", () => {
  const training = trainTd(DEFAULT_GRID, "q-learning", { seed: 42, interactionBudget: 4000, alpha: 0.2, epsilon: 0.1 });
  const evaluation = evaluateGreedy(DEFAULT_GRID, training.q, { episodes: 20, seed: 100042 });
  // Measured on this seed/budget: 0.80 (a greedy loop remains in some state).
  assert.ok(evaluation.taskSuccessRate >= 0.7, `tabular success ${evaluation.taskSuccessRate}`);
});

test("stochastic slip grid still trains both learners without NaN", () => {
  const slippery = { ...DEFAULT_GRID, slipProbability: 0.2 };
  const dqn = trainDqn(slippery, { steps: 4000, seed: 3 });
  assert.ok(Number.isFinite(dqn.finalEvaluation.meanShapedReturn));
  const pg = trainPolicyGradient(slippery, { batches: 15, batchSteps: 512, seed: 3 });
  assert.ok(Number.isFinite(pg.finalEvaluation.meanShapedReturn));
  assert.ok(pg.finalEvaluation.taskSuccessRate >= pg.initialEvaluation.taskSuccessRate - 0.2);
});

test("RL lab mounts the deep-RL section on the live grid config", () => {
  const lab = fs.readFileSync(new URL("../src/app/labs/reinforcement/page.tsx", import.meta.url), "utf8");
  const section = fs.readFileSync(new URL("../src/app/labs/reinforcement/DeepRlSection.tsx", import.meta.url), "utf8");
  assert.match(lab, /<DeepRlSection config=\{config\} \/>/u);
  assert.match(section, /trainDqn/u);
  assert.match(section, /trainPolicyGradient/u);
  assert.match(section, /trainTd/u);
  assert.doesNotMatch(section, /fetch\(/u);
});
