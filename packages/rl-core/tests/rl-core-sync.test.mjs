import assert from "node:assert/strict";
import { createHash } from "node:crypto";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import test from "node:test";

const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");
const FILES = ["gridworld.ts", "deep-rl.ts"];
const hash = (buf) => createHash("sha256").update(buf.toString("utf8").replace(/\r\n/gu, "\n")).digest("hex");

test("every synced file is byte-identical (EOL-normalized) between package and frontend copy", () => {
  for (const file of FILES) {
    const source = fs.readFileSync(path.join(root, "src", file));
    const copy = fs.readFileSync(path.resolve(root, "../../frontend/src/lib/rl", file));
    assert.equal(hash(copy), hash(source), file);
  }
});

test("package metadata declares exports and sync entry point", () => {
  const pkg = JSON.parse(fs.readFileSync(path.join(root, "package.json"), "utf8"));
  assert.equal(pkg.name, "@confluence/rl-core");
  assert.equal(pkg.private, true);
  for (const sub of ["gridworld", "deep-rl"]) {
    assert.ok(pkg.exports[`./${sub}`], `missing export ./${sub}`);
  }
  assert.match(pkg.scripts.sync, /sync-rl-core/u);
});

test("package kernels run standalone (exact MDP + TD + DQN measurements)", async () => {
  const grid = await import("../src/gridworld.ts");

  // Hand-computable deterministic MDP: V(1)=1, V(0)=gamma*1.
  const solved = grid.valueIteration({
    width: 2, height: 2, start: 0, goal: 3, obstacles: [2], slipProbability: 0,
    stepReward: 0, goalReward: 1, discount: 0.9,
  });
  assert.equal(solved.converged, true);
  assert.ok(Math.abs(solved.values[1] - 1) < 1e-9);
  assert.ok(Math.abs(solved.values[0] - 0.9) < 1e-9);
  assert.equal(solved.values[3], 0);

  // Slip outcomes are a proper distribution.
  const slippery = { ...grid.DEFAULT_GRID, slipProbability: 0.2 };
  const outcomes = grid.transitionOutcomes(slippery, slippery.start, "right");
  assert.ok(outcomes.length > 1);
  assert.ok(Math.abs(outcomes.reduce((sum, o) => sum + o.probability, 0) - 1) < 1e-12);

  // TD update arithmetic, including terminal bootstrap cut-off.
  const update = grid.qLearningUpdate(0, 1, [0, 2], 0.5, 0.9, false);
  assert.equal(update.target, 2.8);
  assert.equal(update.newValue, 1.4);
  const terminal = grid.qLearningUpdate(0, 1, [0, 5], 0.5, 0.9, true);
  assert.equal(terminal.target, 1);
  assert.equal(terminal.newValue, 0.5);

  // Seeded tabular training is exactly reproducible.
  const train = () => grid.trainTd(grid.DEFAULT_GRID, "q-learning", { seed: 7, interactionBudget: 500, alpha: 0.2, epsilon: 0.1 });
  assert.deepEqual(train().q, train().q);

  // DQN over the same grid reaches measured greedy success within budget.
  const deep = await import("../src/deep-rl.ts");
  const dqn = deep.trainDqn(grid.DEFAULT_GRID, { steps: 4000, seed: 42 });
  assert.ok(dqn.finalEvaluation.taskSuccessRate >= 0.9, `DQN success ${dqn.finalEvaluation.taskSuccessRate}`);
  assert.equal(dqn.qMatrix.length, 25);
  assert.throws(() => deep.trainDqn(grid.DEFAULT_GRID, { steps: 10 }), /Steps/u);
});
