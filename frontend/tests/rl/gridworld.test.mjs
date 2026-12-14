import test from "node:test";
import fs from "node:fs";
import path from "node:path";
import assert from "node:assert/strict";
import {
  ACTIONS,
  DEFAULT_GRID,
  compareAlgorithms,
  createRandom,
  evaluateGreedy,
  qLearningUpdate,
  sampleTransition,
  sarsaUpdate,
  trainTd,
  transitionOutcomes,
  valueIteration,
} from "@confluence/rl-core/gridworld";

const readRepoFile = (relative) => fs.readFileSync(path.resolve(import.meta.dirname, "../..", relative), "utf8");

test("RL learning and paired comparison run through the bounded catalogued worker", () => {
  const worker = readRepoFile("src/app/labs/reinforcement/reinforcement.worker.ts");
  const page = readRepoFile("src/app/labs/reinforcement/page.tsx");
  const engine = readRepoFile("../packages/compute-core/src/experiment-engine.ts");
  assert.match(worker, /validateGrid\(message\.config\)/);
  assert.match(worker, /boundedNumber\(options\.interactionBudget, 0, 5_000, true\)/);
  assert.match(worker, /compareAlgorithms\(message\.config/);
  assert.match(worker, /algorithm: "reinforcement-learning"/);
  assert.match(page, /new JavaScriptRunCoordinator/);
  assert.match(page, /reinforcement\.worker\.ts/);
  assert.match(page, /The dedicated worker was terminated and its result discarded/);
  assert.match(page, /aria-live="polite" aria-busy=\{running\}/);
  assert.match(page, /createRunArtifactEnvelope/);
  assert.match(page, /execution_mode: "deterministic-simulation"/);
  assert.match(page, /Export completed run JSON/);
  assert.match(engine, /validGridworldRequest\(request\)/);
  assert.match(engine, /moduleId === "reinforcement-learning"/);
});

test("value iteration solves a hand-computable deterministic MDP", () => {
  const config = {
    width: 2, height: 2, start: 0, goal: 3, obstacles: [2], slipProbability: 0,
    stepReward: 0, goalReward: 1, discount: 0.9,
  };
  const result = valueIteration(config);
  assert.equal(result.converged, true);
  assert.ok(result.residual <= 1e-10);
  assert.ok(Math.abs(result.values[1] - 1) < 1e-9);
  assert.ok(Math.abs(result.values[0] - 0.9) < 1e-9);
  assert.equal(result.values[3], 0, "the terminal state's value is fixed at zero");
  assert.equal(result.policy[0], "right");
});

test("terminal transitions pay their arrival reward and do not bootstrap", () => {
  const config = { ...DEFAULT_GRID, start: 18, goal: 19, obstacles: [], stepReward: -0.2, goalReward: 2, discount: 0.99 };
  const transition = transitionOutcomes(config, 18, "right");
  assert.deepEqual(transition, [{ state: 18, action: "right", nextState: 19, probability: 1, reward: 2, terminated: true }]);
  const result = valueIteration(config);
  assert.ok(Math.abs(result.values[18] - 2) < 1e-9);
  assert.deepEqual(transitionOutcomes(config, config.goal, "left"), []);
  assert.throws(() => sampleTransition(config, config.goal, "left", () => 0.2), /terminal state/);
});

test("Q-learning and SARSA apply their distinct exact TD targets", () => {
  const nextActionValues = [0.2, 0.8, 0.4, 0.1];
  const qLearning = qLearningUpdate(0.3, -0.1, nextActionValues, 0.5, 0.9, false);
  assert.equal(qLearning.oldValue, 0.3);
  assert.ok(Math.abs(qLearning.target - 0.62) < 1e-12);
  assert.ok(Math.abs(qLearning.tdError - 0.32) < 1e-12);
  assert.ok(Math.abs(qLearning.newValue - 0.46) < 1e-12);

  const sarsa = sarsaUpdate(0.3, -0.1, nextActionValues[0], 0.5, 0.9, false);
  assert.ok(Math.abs(sarsa.target - 0.08) < 1e-12);
  assert.ok(Math.abs(sarsa.tdError - (-0.22)) < 1e-12);
  assert.ok(Math.abs(sarsa.newValue - 0.19) < 1e-12);
  const terminal = qLearningUpdate(0.3, 2, nextActionValues, 0.5, 0.9, true);
  assert.equal(terminal.target, 2);
  assert.ok(Math.abs(terminal.newValue - 1.15) < 1e-12);
});

test("seeded stochastic episodes and Q tables repeat exactly", () => {
  const config = { ...DEFAULT_GRID, slipProbability: 0.2 };
  const options = { seed: 712, interactionBudget: 1_200, alpha: 0.25, epsilon: 0.2, maxEpisodeSteps: 40 };
  const first = trainTd(config, "sarsa", options);
  const second = trainTd(config, "sarsa", options);
  assert.deepEqual(first, second);
  assert.equal(first.interactions, options.interactionBudget);
  assert.ok(first.finalEpisodeTrace.length <= 40);
  if (first.finalEpisodeTrace.length) {
    assert.equal(first.finalEpisodeTrace.at(-1).cumulativeReturn, first.episodes.at(-1).shapedReturn);
  }
  const randomA = createRandom(88);
  const randomB = createRandom(88);
  assert.deepEqual(Array.from({ length: 12 }, randomA), Array.from({ length: 12 }, randomB));
});

test("replayed training transition records the action that produced it", () => {
  const config = { width: 2, height: 2, start: 0, goal: 3, obstacles: [], slipProbability: 0, stepReward: 0, goalReward: 1, discount: 0.9 };
  const result = trainTd(config, "q-learning", { seed: 2, interactionBudget: 1, alpha: 0.2, epsilon: 1 });
  assert.deepEqual(result.finalEpisodeTrace, [{
    state: 0, action: "right", reward: 0, cumulativeReturn: 0, nextState: 1, terminated: false,
  }]);
});

test("greedy evaluation enforces a bounded episode horizon", () => {
  const q = Array.from({ length: DEFAULT_GRID.width * DEFAULT_GRID.height }, () => [0, 0, 0, 0]);
  assert.throws(() => evaluateGreedy(DEFAULT_GRID, q, { episodes: 1, seed: 1, maxEpisodeSteps: 0 }), /Evaluation step cap/);
  assert.throws(() => evaluateGreedy(DEFAULT_GRID, q, { episodes: 1, seed: 1, maxEpisodeSteps: 1_001 }), /Evaluation step cap/);
  assert.equal(evaluateGreedy(DEFAULT_GRID, q, { episodes: 1, seed: 1, maxEpisodeSteps: 1 }).episodes[0].steps, 1);
});

test("model transition probabilities sum to one and blocked moves stay in place", () => {
  const config = { ...DEFAULT_GRID, slipProbability: 0.3 };
  for (let state = 0; state < config.width * config.height; state += 1) {
    if (state === config.goal || config.obstacles.includes(state)) continue;
    for (const action of ACTIONS) {
      const outcomes = transitionOutcomes(config, state, action);
      assert.ok(Math.abs(outcomes.reduce((sum, outcome) => sum + outcome.probability, 0) - 1) < 1e-12);
    }
  }
  const blocked = transitionOutcomes({ ...config, slipProbability: 0 }, 0, "up");
  assert.equal(blocked[0].nextState, 0);
});

test("paired comparison uses the same bounded environment-step budget", () => {
  const rows = compareAlgorithms(DEFAULT_GRID, { seeds: [10, 11], interactionBudget: 500, alpha: 0.3, epsilon: 0.1, evaluationEpisodes: 5 });
  assert.equal(rows.length, 4);
  assert.deepEqual(rows.map((row) => row.training.interactions), [500, 500, 500, 500]);
  assert.ok(rows.every((row) => row.evaluation.exploratoryActions === 0));
  assert.ok(rows.every((row) => row.evaluation.episodes.length === 5));
});

test("run bounds reject unbounded or malformed requests", () => {
  assert.throws(() => trainTd(DEFAULT_GRID, "q-learning", { seed: 1, interactionBudget: 50_001, alpha: 0.2, epsilon: 0.1 }), /Interaction budget/);
  assert.throws(() => trainTd(DEFAULT_GRID, "q-learning", { seed: 1, interactionBudget: 1, alpha: 1.1, epsilon: 0.1 }), /Alpha/);
  assert.throws(() => valueIteration({ ...DEFAULT_GRID, width: 11, height: 10 }), /Grid dimensions/);
});
