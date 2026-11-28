export const ACTIONS = ["up", "right", "down", "left"] as const;
export type Action = (typeof ACTIONS)[number];
export type Algorithm = "q-learning" | "sarsa";

export interface GridConfig {
  width: number;
  height: number;
  start: number;
  goal: number;
  obstacles: number[];
  slipProbability: number;
  stepReward: number;
  goalReward: number;
  discount: number;
}

export interface Transition {
  state: number;
  action: Action;
  nextState: number;
  probability: number;
  reward: number;
  terminated: boolean;
}

export interface TdUpdate {
  oldValue: number;
  target: number;
  tdError: number;
  newValue: number;
}

export interface EpisodeSummary {
  steps: number;
  shapedReturn: number;
  success: boolean;
}

export interface TrainingResult {
  algorithm: Algorithm;
  seed: number;
  interactionBudget: number;
  interactions: number;
  q: number[][];
  episodes: EpisodeSummary[];
  finalEpisodeTrace: Array<{ state: number; action: Action; reward: number; cumulativeReturn: number; nextState: number; terminated: boolean }>;
  completedEpisodes: number;
}

export const DEFAULT_GRID: GridConfig = {
  width: 5,
  height: 5,
  start: 20,
  goal: 4,
  obstacles: [7, 12, 17],
  slipProbability: 0,
  stepReward: -0.04,
  goalReward: 1,
  discount: 0.95,
};

export const MAX_GRID_CELLS = 100;
export const MAX_INTERACTION_BUDGET = 50_000;

export function validateGrid(config: GridConfig): GridConfig {
  const { width, height, start, goal, obstacles, slipProbability, stepReward, goalReward, discount } = config;
  if (!Number.isInteger(width) || !Number.isInteger(height) || width < 2 || height < 2 || width * height > MAX_GRID_CELLS) {
    throw new RangeError(`Grid dimensions must contain between 4 and ${MAX_GRID_CELLS} cells.`);
  }
  const cellCount = width * height;
  if (![start, goal, ...obstacles].every((cell) => Number.isInteger(cell) && cell >= 0 && cell < cellCount)) {
    throw new RangeError("Start, goal and obstacles must be valid grid cells.");
  }
  if (start === goal || obstacles.includes(start) || obstacles.includes(goal) || new Set(obstacles).size !== obstacles.length) {
    throw new RangeError("Start, goal and obstacle cells must be distinct.");
  }
  if (!Number.isFinite(slipProbability) || slipProbability < 0 || slipProbability > 0.75) {
    throw new RangeError("Slip probability must be between 0 and 0.75.");
  }
  if (![stepReward, goalReward].every(Number.isFinite)) throw new RangeError("Rewards must be finite numbers.");
  if (!Number.isFinite(discount) || discount < 0 || discount > 1) throw new RangeError("Discount must be between 0 and 1.");
  return config;
}

/** Small deterministic PRNG. Each run owns its stream; identical seeds replay exactly. */
export function createRandom(seed: number): () => number {
  let state = seed >>> 0;
  return () => {
    state = (state + 0x6d2b79f5) >>> 0;
    let value = state;
    value = Math.imul(value ^ (value >>> 15), value | 1);
    value ^= value + Math.imul(value ^ (value >>> 7), value | 61);
    return ((value ^ (value >>> 14)) >>> 0) / 4_294_967_296;
  };
}

function move(config: GridConfig, state: number, action: Action): number {
  const row = Math.floor(state / config.width);
  const col = state % config.width;
  const delta: Record<Action, [number, number]> = {
    up: [-1, 0], right: [0, 1], down: [1, 0], left: [0, -1],
  };
  const [dr, dc] = delta[action];
  const nextRow = row + dr;
  const nextCol = col + dc;
  if (nextRow < 0 || nextRow >= config.height || nextCol < 0 || nextCol >= config.width) return state;
  const next = nextRow * config.width + nextCol;
  return config.obstacles.includes(next) ? state : next;
}

function rewardFor(config: GridConfig, nextState: number): number {
  return nextState === config.goal ? config.goalReward : config.stepReward;
}

/** The goal is terminal. Its entering reward is paid once; terminal V/Q bootstrap is zero. */
export function transitionOutcomes(configInput: GridConfig, state: number, action: Action): Transition[] {
  const config = validateGrid(configInput);
  if (!Number.isInteger(state) || state < 0 || state >= config.width * config.height) throw new RangeError("Invalid state.");
  if (state === config.goal) return [];
  const slipActions = ACTIONS.filter((candidate) => candidate !== action);
  const raw = [
    { action, probability: 1 - config.slipProbability },
    ...slipActions.map((slipAction) => ({ action: slipAction, probability: config.slipProbability / 3 })),
  ];
  const merged = new Map<number, number>();
  for (const outcome of raw) {
    const next = move(config, state, outcome.action);
    merged.set(next, (merged.get(next) ?? 0) + outcome.probability);
  }
  return [...merged].filter(([, probability]) => probability > 0).map(([nextState, probability]) => ({
    state,
    action,
    nextState,
    probability,
    reward: rewardFor(config, nextState),
    terminated: nextState === config.goal,
  }));
}

export function sampleTransition(config: GridConfig, state: number, action: Action, random: () => number): Transition {
  const outcomes = transitionOutcomes(config, state, action);
  if (outcomes.length === 0) throw new Error("A terminal state has no outgoing transition.");
  const draw = random();
  let cumulative = 0;
  for (const outcome of outcomes) {
    cumulative += outcome.probability;
    if (draw < cumulative) return outcome;
  }
  return outcomes[outcomes.length - 1];
}

export function valueIteration(configInput: GridConfig, tolerance = 1e-10, maxIterations = 10_000) {
  const config = validateGrid(configInput);
  if (!(tolerance > 0) || !Number.isFinite(tolerance) || !Number.isInteger(maxIterations) || maxIterations < 1) {
    throw new RangeError("Value iteration needs a positive tolerance and iteration cap.");
  }
  const values = Array(config.width * config.height).fill(0) as number[];
  const obstacles = new Set(config.obstacles);
  let residual = Infinity;
  let iterations = 0;
  while (residual > tolerance && iterations < maxIterations) {
    residual = 0;
    const nextValues = values.slice();
    for (let state = 0; state < values.length; state += 1) {
      if (state === config.goal || obstacles.has(state)) continue;
      let best = -Infinity;
      for (const action of ACTIONS) {
        const expected = transitionOutcomes(config, state, action).reduce((sum, outcome) => (
          sum + outcome.probability * (outcome.reward + (outcome.terminated ? 0 : config.discount * values[outcome.nextState]))
        ), 0);
        best = Math.max(best, expected);
      }
      nextValues[state] = best;
      residual = Math.max(residual, Math.abs(best - values[state]));
    }
    for (let state = 0; state < values.length; state += 1) values[state] = nextValues[state];
    iterations += 1;
  }
  return {
    values,
    residual,
    iterations,
    converged: residual <= tolerance,
    policy: values.map((_, state) => {
      if (state === config.goal || obstacles.has(state)) return null;
      let bestAction: Action = ACTIONS[0];
      let best = -Infinity;
      for (const action of ACTIONS) {
        const expected = transitionOutcomes(config, state, action).reduce((sum, outcome) => (
          sum + outcome.probability * (outcome.reward + (outcome.terminated ? 0 : config.discount * values[outcome.nextState]))
        ), 0);
        if (expected > best) { best = expected; bestAction = action; }
      }
      return bestAction;
    }),
  };
}

export function tdUpdate(
  oldValue: number,
  reward: number,
  nextValue: number,
  alpha: number,
  gamma: number,
  terminated: boolean,
): TdUpdate {
  if (![oldValue, reward, nextValue, alpha, gamma].every(Number.isFinite) || alpha < 0 || alpha > 1 || gamma < 0 || gamma > 1) {
    throw new RangeError("TD values must be finite; alpha and gamma must be between 0 and 1.");
  }
  const target = reward + (terminated ? 0 : gamma * nextValue);
  const tdError = target - oldValue;
  return { oldValue, target, tdError, newValue: oldValue + alpha * tdError };
}

export function qLearningUpdate(oldValue: number, reward: number, nextActionValues: number[], alpha: number, gamma: number, terminated: boolean): TdUpdate {
  if (!nextActionValues.length || !nextActionValues.every(Number.isFinite)) throw new RangeError("Q-learning needs finite next-state action values.");
  return tdUpdate(oldValue, reward, terminated ? 0 : Math.max(...nextActionValues), alpha, gamma, terminated);
}

export function sarsaUpdate(oldValue: number, reward: number, sampledNextActionValue: number, alpha: number, gamma: number, terminated: boolean): TdUpdate {
  return tdUpdate(oldValue, reward, sampledNextActionValue, alpha, gamma, terminated);
}

function greedyAction(qRow: number[], random: () => number): Action {
  const max = Math.max(...qRow);
  const ties = ACTIONS.map((_, index) => index).filter((index) => Math.abs(qRow[index] - max) < 1e-12);
  return ACTIONS[ties[Math.floor(random() * ties.length)]];
}

export function epsilonGreedy(qRow: number[], epsilon: number, random: () => number): Action {
  if (qRow.length !== ACTIONS.length || !qRow.every(Number.isFinite)) throw new RangeError("A Q row must have four finite action values.");
  if (!Number.isFinite(epsilon) || epsilon < 0 || epsilon > 1) throw new RangeError("Epsilon must be between 0 and 1.");
  return random() < epsilon ? ACTIONS[Math.floor(random() * ACTIONS.length)] : greedyAction(qRow, random);
}

export function trainTd(
  configInput: GridConfig,
  algorithm: Algorithm,
  options: { seed: number; interactionBudget: number; alpha: number; epsilon: number; maxEpisodeSteps?: number },
): TrainingResult {
  const config = validateGrid(configInput);
  const { seed, interactionBudget, alpha, epsilon } = options;
  const maxEpisodeSteps = options.maxEpisodeSteps ?? 100;
  if (!Number.isInteger(interactionBudget) || interactionBudget < 0 || interactionBudget > MAX_INTERACTION_BUDGET) {
    throw new RangeError(`Interaction budget must be an integer from 0 to ${MAX_INTERACTION_BUDGET}.`);
  }
  if (!Number.isInteger(seed)) throw new RangeError("Seed must be an integer.");
  if (!Number.isFinite(alpha) || alpha <= 0 || alpha > 1 || !Number.isFinite(epsilon) || epsilon < 0 || epsilon > 1) {
    throw new RangeError("Alpha must be in (0, 1] and epsilon in [0, 1].");
  }
  if (!Number.isInteger(maxEpisodeSteps) || maxEpisodeSteps < 1 || maxEpisodeSteps > 1_000) throw new RangeError("Episode step cap must be 1–1,000.");

  const random = createRandom(seed);
  const q = Array.from({ length: config.width * config.height }, () => [0, 0, 0, 0]);
  const episodes: EpisodeSummary[] = [];
  let finalEpisodeTrace: TrainingResult["finalEpisodeTrace"] = [];
  let interactions = 0;
  while (interactions < interactionBudget) {
    let state = config.start;
    let action = epsilonGreedy(q[state], epsilon, random);
    let steps = 0;
    let shapedReturn = 0;
    let success = false;
    const trace: TrainingResult["finalEpisodeTrace"] = [];
    while (steps < maxEpisodeSteps && interactions < interactionBudget) {
      const currentAction = action;
      const transition = sampleTransition(config, state, currentAction, random);
      const nextAction = transition.terminated ? null : algorithm === "sarsa" ? epsilonGreedy(q[transition.nextState], epsilon, random) : null;
      const nextValue = transition.terminated ? 0 : algorithm === "sarsa"
        ? q[transition.nextState][ACTIONS.indexOf(nextAction!)]
        : Math.max(...q[transition.nextState]);
      const update = algorithm === "sarsa"
        ? sarsaUpdate(q[state][ACTIONS.indexOf(currentAction)], transition.reward, nextValue, alpha, config.discount, transition.terminated)
        : qLearningUpdate(q[state][ACTIONS.indexOf(currentAction)], transition.reward, q[transition.nextState], alpha, config.discount, transition.terminated);
      q[state][ACTIONS.indexOf(currentAction)] = update.newValue;
      state = transition.nextState;
      action = nextAction ?? ACTIONS[0];
      steps += 1;
      interactions += 1;
      shapedReturn += transition.reward;
      trace.push({ state: transition.state, action: currentAction, reward: transition.reward, cumulativeReturn: shapedReturn, nextState: transition.nextState, terminated: transition.terminated });
      if (transition.terminated) { success = true; break; }
    }
    episodes.push({ steps, shapedReturn, success });
    finalEpisodeTrace = trace;
  }
  return { algorithm, seed, interactionBudget, interactions, q, episodes, finalEpisodeTrace, completedEpisodes: episodes.length };
}

/** Greedy evaluation uses no exploratory actions; metrics keep task success distinct from reward. */
export function evaluateGreedy(configInput: GridConfig, q: number[][], options: { episodes: number; seed: number; maxEpisodeSteps?: number }) {
  const config = validateGrid(configInput);
  const maxEpisodeSteps = options.maxEpisodeSteps ?? 100;
  if (!Number.isInteger(options.episodes) || options.episodes < 1 || options.episodes > 1_000) throw new RangeError("Evaluation episodes must be 1–1,000.");
  if (!Number.isInteger(maxEpisodeSteps) || maxEpisodeSteps < 1 || maxEpisodeSteps > 1_000) throw new RangeError("Evaluation step cap must be 1–1,000.");
  const random = createRandom(options.seed);
  const episodes: EpisodeSummary[] = [];
  for (let episode = 0; episode < options.episodes; episode += 1) {
    let state = config.start;
    let shapedReturn = 0;
    let success = false;
    let steps = 0;
    while (steps < maxEpisodeSteps) {
      const action = greedyAction(q[state], random);
      const transition = sampleTransition(config, state, action, random);
      state = transition.nextState;
      shapedReturn += transition.reward;
      steps += 1;
      if (transition.terminated) { success = true; break; }
    }
    episodes.push({ steps, shapedReturn, success });
  }
  return {
    episodes,
    taskSuccessRate: episodes.filter((episode) => episode.success).length / episodes.length,
    meanShapedReturn: episodes.reduce((sum, episode) => sum + episode.shapedReturn, 0) / episodes.length,
    exploratoryActions: 0,
  };
}

/** Repeats both algorithms over identical seeds and an identical number of environment transitions. */
export function compareAlgorithms(
  config: GridConfig,
  options: { seeds: number[]; interactionBudget: number; alpha: number; epsilon: number; evaluationEpisodes?: number; maxEpisodeSteps?: number },
) {
  if (options.seeds.length < 2) throw new RangeError("Use at least two seeds for a comparative summary.");
  const results = options.seeds.flatMap((seed) => (["q-learning", "sarsa"] as const).map((algorithm) => {
    const training = trainTd(config, algorithm, { ...options, seed });
    const evaluation = evaluateGreedy(config, training.q, {
      episodes: options.evaluationEpisodes ?? 20,
      seed: seed ^ 0x5f3759df,
      maxEpisodeSteps: options.maxEpisodeSteps,
    });
    return { algorithm, seed, training, evaluation };
  }));
  return results;
}
