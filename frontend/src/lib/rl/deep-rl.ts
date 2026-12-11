import {
  ACTIONS,
  createRandom,
  evaluateGreedy,
  sampleTransition,
  validateGrid,
  type Action,
  type GridConfig,
} from "./gridworld.ts";

/**
 * Bounded deep-RL teaching implementations over the existing gridworld:
 *
 * - DQN: one-hot state → tanh hidden → linear Q outputs, analytic
 *   backprop (semi-gradient on the taken action), experience replay,
 *   periodically synced target network, Adam updates. Deterministic
 *   under its seed: identical configs replay identical runs.
 * - PPO-style policy gradient: tabular softmax preferences θ[s][a],
 *   episodic returns-to-go minus a tabular value baseline, several
 *   epochs of clipped-surrogate ascent per batch (analytic softmax
 *   gradients with the standard clip mask), entropy-free by design.
 *
 * Both are small teaching algorithms on a ≤100-cell deterministic-seeded
 * gridworld — not Atari-scale DQN/PPO, and no superiority over tabular
 * Q-learning is claimed (the tabular baseline is usually stronger here,
 * which the section surfaces by evaluating both on the same budget).
 */

export interface DqnConfig {
  steps?: number;
  hiddenUnits?: number;
  replayCapacity?: number;
  batchSize?: number;
  learningRate?: number;
  epsilonStart?: number;
  epsilonEnd?: number;
  epsilonDecaySteps?: number;
  targetSyncSteps?: number;
  evalEverySteps?: number;
  seed?: number;
}

export interface DqnCurvePoint {
  step: number;
  episodesCompleted: number;
  taskSuccessRate: number;
  meanTdLoss: number | null;
  epsilon: number;
}

export interface DqnRunResult {
  curve: DqnCurvePoint[];
  qMatrix: number[][];
  replaySize: number;
  targetSyncs: number;
  finalEvaluation: { taskSuccessRate: number; meanShapedReturn: number };
  initialEvaluation: { taskSuccessRate: number; meanShapedReturn: number };
}

type Matrix = number[][];

interface QParams {
  w1: Matrix;
  b1: number[];
  w2: Matrix;
  b2: number[];
}

function assertBoundedInt(name: string, value: number, low: number, high: number): number {
  if (!Number.isInteger(value) || value < low || value > high) {
    throw new RangeError(`${name} must be an integer between ${low} and ${high}.`);
  }
  return value;
}

function assertBounded(name: string, value: number, low: number, high: number): number {
  if (!Number.isFinite(value) || value < low || value > high) {
    throw new RangeError(`${name} must be between ${low} and ${high}.`);
  }
  return value;
}

function cloneParams(params: QParams): QParams {
  return {
    w1: params.w1.map((row) => [...row]),
    b1: [...params.b1],
    w2: params.w2.map((row) => [...row]),
    b2: [...params.b2],
  };
}

function initParams(stateCount: number, hidden: number, random: () => number): QParams {
  const scale1 = Math.sqrt(2 / stateCount);
  const w1 = Array.from({ length: stateCount }, () =>
    Array.from({ length: hidden }, () => (random() * 2 - 1) * scale1));
  const w2 = Array.from({ length: hidden }, () =>
    Array.from({ length: ACTIONS.length }, () => (random() * 2 - 1) * 0.1));
  return { w1, b1: Array(hidden).fill(0), w2, b2: Array(ACTIONS.length).fill(0) };
}

function forward(params: QParams, state: number): { hidden: number[]; q: number[] } {
  const hidden = params.w1[state].map((w, h) => Math.tanh(w + params.b1[h]));
  const q = params.b2.map((b, a) => b + hidden.reduce((sum, hv, h) => sum + hv * params.w2[h][a], 0));
  return { hidden, q };
}

interface AdamState {
  m: QParams;
  v: QParams;
  t: number;
}

function zeroParams(stateCount: number, hidden: number): QParams {
  return {
    w1: Array.from({ length: stateCount }, () => Array(hidden).fill(0)),
    b1: Array(hidden).fill(0),
    w2: Array.from({ length: hidden }, () => Array(ACTIONS.length).fill(0)),
    b2: Array(ACTIONS.length).fill(0),
  };
}

function adamStep(params: QParams, grads: QParams, adam: AdamState, lr: number): void {
  adam.t += 1;
  const beta1 = 0.9;
  const beta2 = 0.999;
  const bc1 = 1 - beta1 ** adam.t;
  const bc2 = 1 - beta2 ** adam.t;
  const apply = (p: number[], g: number[], m: number[], v: number[]) => {
    for (let i = 0; i < p.length; i += 1) {
      m[i] = beta1 * m[i] + (1 - beta1) * g[i];
      v[i] = beta2 * v[i] + (1 - beta2) * g[i] * g[i];
      p[i] -= lr * (m[i] / bc1) / (Math.sqrt(v[i] / bc2) + 1e-8);
    }
  };
  params.w1.forEach((row, i) => apply(row, grads.w1[i], adam.m.w1[i], adam.v.w1[i]));
  apply(params.b1, grads.b1, adam.m.b1, adam.v.b1);
  params.w2.forEach((row, i) => apply(row, grads.w2[i], adam.m.w2[i], adam.v.w2[i]));
  apply(params.b2, grads.b2, adam.m.b2, adam.v.b2);
}

interface ReplaySample {
  state: number;
  actionIndex: number;
  reward: number;
  nextState: number;
  terminated: boolean;
}

export function trainDqn(configInput: GridConfig, options: DqnConfig = {}): DqnRunResult {
  const config = validateGrid(configInput);
  const stateCount = config.width * config.height;
  const steps = assertBoundedInt("Steps", options.steps ?? 4000, 100, 20_000);
  const hidden = assertBoundedInt("Hidden units", options.hiddenUnits ?? 32, 4, 64);
  const replayCapacity = assertBoundedInt("Replay capacity", options.replayCapacity ?? 2000, 64, 10_000);
  const batchSize = assertBoundedInt("Batch size", options.batchSize ?? 32, 4, 128);
  const learningRate = assertBounded("Learning rate", options.learningRate ?? 0.01, 0.0001, 0.5);
  const epsilonStart = assertBounded("Epsilon start", options.epsilonStart ?? 1, 0, 1);
  const epsilonEnd = assertBounded("Epsilon end", options.epsilonEnd ?? 0.05, 0, 1);
  const epsilonDecaySteps = assertBoundedInt("Epsilon decay steps", options.epsilonDecaySteps ?? 1500, 10, 20_000);
  const targetSyncSteps = assertBoundedInt("Target sync steps", options.targetSyncSteps ?? 250, 10, 5_000);
  const evalEvery = assertBoundedInt("Eval interval", options.evalEverySteps ?? 500, 50, 5_000);
  const seed = assertBoundedInt("Seed", options.seed ?? 42, 0, 0xffffffff);
  if (epsilonEnd > epsilonStart) throw new RangeError("Epsilon end must not exceed epsilon start.");

  const random = createRandom(seed);
  const online = initParams(stateCount, hidden, random);
  let target = cloneParams(online);
  const adam: AdamState = {
    m: zeroParams(stateCount, hidden),
    v: zeroParams(stateCount, hidden),
    t: 0,
  };
  const replay: ReplaySample[] = [];
  const qMatrixOf = (params: QParams): number[][] =>
    Array.from({ length: stateCount }, (_, s) => forward(params, s).q);
  const evaluate = () => {
    const evaluation = evaluateGreedy(config, qMatrixOf(online), { episodes: 20, seed: seed + 99991 });
    return { taskSuccessRate: evaluation.taskSuccessRate, meanShapedReturn: evaluation.meanShapedReturn };
  };
  const initialEvaluation = evaluate();
  const curve: DqnCurvePoint[] = [{
    step: 0, episodesCompleted: 0, ...initialEvaluation, meanTdLoss: null, epsilon: epsilonStart,
  }];

  let state = config.start;
  let episodesCompleted = 0;
  let targetSyncs = 0;
  let updates = 0;
  let tdLossWindow: number[] = [];

  for (let step = 1; step <= steps; step += 1) {
    const epsilon = epsilonEnd + (epsilonStart - epsilonEnd) * Math.exp(-step / epsilonDecaySteps);
    const { q } = forward(online, state);
    const actionIndex = random() < epsilon
      ? Math.floor(random() * ACTIONS.length)
      : q.indexOf(Math.max(...q));
    const action = ACTIONS[actionIndex];
    const transition = sampleTransition(config, state, action, random);
    replay.push({
      state,
      actionIndex,
      reward: transition.reward,
      nextState: transition.nextState,
      terminated: transition.terminated,
    });
    if (replay.length > replayCapacity) replay.shift();

    if (replay.length >= batchSize) {
      const grads = zeroParams(stateCount, hidden);
      let lossSum = 0;
      for (let b = 0; b < batchSize; b += 1) {
        const sample = replay[Math.floor(random() * replay.length)];
        const { hidden: hid, q: qs } = forward(online, sample.state);
        const targetQ = sample.terminated
          ? sample.reward
          : sample.reward + config.discount * Math.max(...forward(target, sample.nextState).q);
        const error = qs[sample.actionIndex] - targetQ;
        lossSum += error * error;
        const dQ = error;
        for (let h = 0; h < hidden; h += 1) grads.w2[h][sample.actionIndex] += (dQ * hid[h]) / batchSize;
        grads.b2[sample.actionIndex] += dQ / batchSize;
        for (let h = 0; h < hidden; h += 1) {
          const dh = (dQ * online.w2[h][sample.actionIndex] * (1 - hid[h] * hid[h])) / batchSize;
          grads.w1[sample.state][h] += dh;
          grads.b1[h] += dh;
        }
      }
      adamStep(online, grads, adam, learningRate);
      updates += 1;
      tdLossWindow.push(lossSum / batchSize);
      if (updates % targetSyncSteps === 0) {
        target = cloneParams(online);
        targetSyncs += 1;
      }
    }

    if (transition.terminated) {
      episodesCompleted += 1;
      state = config.start;
    } else {
      state = transition.nextState;
    }

    if (step % evalEvery === 0 || step === steps) {
      const evaluation = evaluate();
      curve.push({
        step,
        episodesCompleted,
        taskSuccessRate: evaluation.taskSuccessRate,
        meanTdLoss: tdLossWindow.length ? tdLossWindow.reduce((s, v) => s + v, 0) / tdLossWindow.length : null,
        epsilon,
      });
      tdLossWindow = [];
    }
  }

  return {
    curve,
    qMatrix: qMatrixOf(online),
    replaySize: replay.length,
    targetSyncs,
    finalEvaluation: evaluate(),
    initialEvaluation,
  };
}

export interface PolicyGradientConfig {
  batches?: number;
  batchSteps?: number;
  epochsPerBatch?: number;
  learningRate?: number;
  clipEpsilon?: number;
  seed?: number;
}

export interface PolicyCurvePoint {
  batch: number;
  stepsSeen: number;
  taskSuccessRate: number;
  meanEpisodeReturn: number;
}

export interface PolicyGradientResult {
  curve: PolicyCurvePoint[];
  preferences: number[][];
  finalEvaluation: { taskSuccessRate: number; meanShapedReturn: number };
  initialEvaluation: { taskSuccessRate: number; meanShapedReturn: number };
}

function softmaxRow(row: number[]): number[] {
  const max = Math.max(...row);
  const exps = row.map((v) => Math.exp(v - max));
  const total = exps.reduce((s, v) => s + v, 0);
  return exps.map((v) => v / total);
}

export function trainPolicyGradient(configInput: GridConfig, options: PolicyGradientConfig = {}): PolicyGradientResult {
  const config = validateGrid(configInput);
  const stateCount = config.width * config.height;
  const batches = assertBoundedInt("Batches", options.batches ?? 25, 1, 200);
  const batchSteps = assertBoundedInt("Batch steps", options.batchSteps ?? 512, 32, 4096);
  const epochs = assertBoundedInt("Epochs per batch", options.epochsPerBatch ?? 4, 1, 16);
  const learningRate = assertBounded("Learning rate", options.learningRate ?? 0.1, 0.001, 2);
  const clipEpsilon = assertBounded("Clip epsilon", options.clipEpsilon ?? 0.2, 0.01, 1);
  const seed = assertBoundedInt("Seed", options.seed ?? 42, 0, 0xffffffff);

  const random = createRandom(seed);
  const preferences: number[][] = Array.from({ length: stateCount }, () => Array(ACTIONS.length).fill(0));
  const values = Array(stateCount).fill(0);
  const evaluationOf = () => {
    // Greedy policy from current preferences, evaluated on the shared harness.
    const greedyQ = preferences.map((row) => row.map((v) => v));
    const evaluation = evaluateGreedy(config, greedyQ, { episodes: 20, seed: seed + 77777 });
    return { taskSuccessRate: evaluation.taskSuccessRate, meanShapedReturn: evaluation.meanShapedReturn };
  };
  const initialEvaluation = evaluationOf();
  const curve: PolicyCurvePoint[] = [{
    batch: 0, stepsSeen: 0, ...initialEvaluation, meanEpisodeReturn: initialEvaluation.meanShapedReturn,
  }];

  let stepsSeen = 0;
  for (let batch = 1; batch <= batches; batch += 1) {
    const trajectory: Array<{ state: number; actionIndex: number; reward: number; oldProb: number; done: boolean }> = [];
    let state = config.start;
    let episodeReturn = 0;
    let episodeReturns: number[] = [];
    for (let t = 0; t < batchSteps; t += 1) {
      const probs = softmaxRow(preferences[state]);
      const draw = random();
      let actionIndex = probs.length - 1;
      let cumulative = 0;
      for (let a = 0; a < probs.length; a += 1) {
        cumulative += probs[a];
        if (draw <= cumulative) { actionIndex = a; break; }
      }
      const transition = sampleTransition(config, state, ACTIONS[actionIndex], random);
      trajectory.push({ state, actionIndex, reward: transition.reward, oldProb: probs[actionIndex], done: transition.terminated });
      episodeReturn += transition.reward;
      stepsSeen += 1;
      if (transition.terminated) {
        episodeReturns.push(episodeReturn);
        episodeReturn = 0;
        state = config.start;
      } else {
        state = transition.nextState;
      }
    }
    if (episodeReturns.length === 0) episodeReturns = [episodeReturn];

    // Returns-to-go + advantages with the tabular value baseline.
    const advantages = new Array<number>(trajectory.length).fill(0);
    let runningReturn = 0;
    for (let t = trajectory.length - 1; t >= 0; t -= 1) {
      runningReturn = trajectory[t].reward + config.discount * (trajectory[t].done ? 0 : runningReturn);
      advantages[t] = runningReturn - values[trajectory[t].state];
      if (trajectory[t].done) runningReturn = 0;
    }
    const meanAdv = advantages.reduce((s, v) => s + v, 0) / Math.max(1, advantages.length);
    const stdAdv = Math.sqrt(advantages.reduce((s, v) => s + (v - meanAdv) ** 2, 0) / Math.max(1, advantages.length)) || 1;

    for (let epoch = 0; epoch < epochs; epoch += 1) {
      const grads = preferences.map((row) => row.map(() => 0));
      for (let t = 0; t < trajectory.length; t += 1) {
        const step = trajectory[t];
        const probs = softmaxRow(preferences[step.state]);
        const ratio = probs[step.actionIndex] / Math.max(step.oldProb, 1e-12);
        const advantage = (advantages[t] - meanAdv) / stdAdv;
        const clipped = ratio > 1 + clipEpsilon || ratio < 1 - clipEpsilon;
        if (clipped && ((advantage > 0 && ratio > 1) || (advantage < 0 && ratio < 1))) continue;
        const scale = (advantage * ratio) / trajectory.length;
        for (let a = 0; a < ACTIONS.length; a += 1) {
          grads[step.state][a] += scale * ((a === step.actionIndex ? 1 : 0) - probs[a]);
        }
      }
      for (let s = 0; s < stateCount; s += 1) {
        for (let a = 0; a < ACTIONS.length; a += 1) preferences[s][a] += learningRate * grads[s][a];
      }
    }
    // Value baseline tracking toward observed returns-to-go.
    const valueSums = new Map<number, { sum: number; count: number }>();
    let runningReturn2 = 0;
    for (let t = trajectory.length - 1; t >= 0; t -= 1) {
      runningReturn2 = trajectory[t].reward + config.discount * (trajectory[t].done ? 0 : runningReturn2);
      const entry = valueSums.get(trajectory[t].state) ?? { sum: 0, count: 0 };
      entry.sum += runningReturn2;
      entry.count += 1;
      valueSums.set(trajectory[t].state, entry);
      if (trajectory[t].done) runningReturn2 = 0;
    }
    for (const [s, entry] of valueSums) values[s] += 0.1 * (entry.sum / entry.count - values[s]);

    const evaluation = evaluationOf();
    curve.push({
      batch,
      stepsSeen,
      taskSuccessRate: evaluation.taskSuccessRate,
      meanEpisodeReturn: episodeReturns.reduce((s, v) => s + v, 0) / episodeReturns.length,
    });
  }

  return {
    curve,
    preferences: preferences.map((row) => [...row]),
    finalEvaluation: evaluationOf(),
    initialEvaluation,
  };
}
