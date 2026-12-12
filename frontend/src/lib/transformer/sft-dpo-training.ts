import {
  getTinyTransformerMlpInputWeights,
  outputVocabulary,
  runTinyTransformerWithMlpInputWeights,
} from "./tiny-transformer.ts";

/**
 * Bounded SFT / DPO runs on the teaching fixture.
 *
 * Only the 16 entries of the MLP input matrix W1 are trainable (the one
 * matrix the fixture accepts externally); every other weight stays frozen
 * at its hand-authored value. Gradients are central finite differences of
 * the exact fixture loss — no analytic backprop is claimed. Movement is
 * modest because residual + LayerNorm paths dominate the fixture; the
 * section reports held-out change alongside train change so the subset
 * restriction is visible, not hidden. Nothing here resembles full
 * fine-tuning of a pretrained model.
 */

export interface TokenPair {
  prompt: string;
  target: string;
}

export const SFT_PAIRS: readonly TokenPair[] = [
  { prompt: "the cat", target: "sat" },
  { prompt: "the cat sat", target: "on" },
  { prompt: "the cat sat on", target: "mat" },
  { prompt: "cat sat on", target: "mat" },
];

export const SFT_HELD_OUT: TokenPair = { prompt: "cat sat", target: "on" };

export interface DpoTriple {
  prompt: string;
  chosen: string;
  rejected: string;
}

export const DPO_TRIPLE: DpoTriple = { prompt: "the cat sat", chosen: "on", rejected: "mat" };

export type WeightMatrix = number[][];

function assertWeights(weights: WeightMatrix): void {
  if (!Array.isArray(weights) || weights.length !== 4
    || weights.some((row) => !Array.isArray(row) || row.length !== 4 || row.some((v) => !Number.isFinite(v)))) {
    throw new TypeError("Trainable weights must be a finite 4×4 matrix.");
  }
}

function assertSteps(steps: number): void {
  if (!Number.isInteger(steps) || steps < 1 || steps > 400) {
    throw new RangeError("Steps must be an integer between 1 and 400.");
  }
}

function assertLearningRate(learningRate: number): void {
  if (!Number.isFinite(learningRate) || learningRate <= 0 || learningRate > 50) {
    throw new RangeError("Learning rate must be between 0 (exclusive) and 50 for this bounded fixture run.");
  }
}

/** Log probability of `token` as the next token after `prompt` under the fixture. */
export function tokenLogProbability(weights: WeightMatrix, prompt: string, token: string): number {
  assertWeights(weights);
  const vocabulary = outputVocabulary();
  const index = vocabulary.indexOf(token as (typeof vocabulary)[number]);
  if (index < 0) throw new RangeError(`Token "${token}" is outside the fixture vocabulary.`);
  const result = runTinyTransformerWithMlpInputWeights(prompt, weights);
  return Math.log(Math.max(result.probabilities[index], 1e-12));
}

/** Mean response-token negative log likelihood (the SFT loss surface here). */
export function sftLoss(weights: WeightMatrix, pairs: readonly TokenPair[] = SFT_PAIRS): number {
  assertWeights(weights);
  if (!Array.isArray(pairs) || pairs.length === 0) throw new RangeError("SFT needs at least one prompt/target pair.");
  return pairs.reduce((sum, pair) => sum - tokenLogProbability(weights, pair.prompt, pair.target), 0) / pairs.length;
}

/** DPO loss for one triple; zero policy/reference divergence gives ln 2. */
export function dpoLoss(weights: WeightMatrix, reference: WeightMatrix, triple: DpoTriple = DPO_TRIPLE, beta = 0.5): number {
  assertWeights(weights);
  assertWeights(reference);
  if (!Number.isFinite(beta) || beta <= 0 || beta > 10) throw new RangeError("β must be between 0 (exclusive) and 10.");
  const margin = beta * (
    (tokenLogProbability(weights, triple.prompt, triple.chosen) - tokenLogProbability(reference, triple.prompt, triple.chosen))
    - (tokenLogProbability(weights, triple.prompt, triple.rejected) - tokenLogProbability(reference, triple.prompt, triple.rejected))
  );
  const p = margin >= 0 ? 1 / (1 + Math.exp(-margin)) : Math.exp(margin) / (1 + Math.exp(margin));
  return -Math.log(Math.max(p, 1e-300));
}

/** Model-implied probability that the chosen token beats the rejected one. */
export function impliedWinProbability(weights: WeightMatrix, reference: WeightMatrix, triple: DpoTriple = DPO_TRIPLE, beta = 0.5): number {
  const loss = dpoLoss(weights, reference, triple, beta);
  return Math.exp(-loss);
}

/** Central finite-difference gradient of a scalar loss over the 4×4 matrix. */
export function finiteDifferenceGradient(
  lossAt: (weights: WeightMatrix) => number,
  weights: WeightMatrix,
  epsilon = 1e-5,
): WeightMatrix {
  assertWeights(weights);
  if (!Number.isFinite(epsilon) || epsilon <= 0 || epsilon > 0.01) {
    throw new RangeError("Finite-difference epsilon must be between 0 (exclusive) and 0.01.");
  }
  return weights.map((row, i) => row.map((_, j) => {
    const plus = weights.map((r) => [...r]);
    plus[i][j] += epsilon;
    const minus = weights.map((r) => [...r]);
    minus[i][j] -= epsilon;
    return (lossAt(plus) - lossAt(minus)) / (2 * epsilon);
  }));
}

export interface TrainingHistoryPoint {
  step: number;
  loss: number;
}

export interface SftRunResult {
  history: TrainingHistoryPoint[];
  initialLoss: number;
  finalLoss: number;
  heldOutLogProbabilityBefore: number;
  heldOutLogProbabilityAfter: number;
  weights: WeightMatrix;
}

export interface DpoRunResult {
  history: TrainingHistoryPoint[];
  initialLoss: number;
  finalLoss: number;
  winProbabilityBefore: number;
  winProbabilityAfter: number;
  chosenLogProbabilityBefore: number;
  chosenLogProbabilityAfter: number;
  weights: WeightMatrix;
}

interface TrainOptions {
  steps?: number;
  learningRate?: number;
  momentum?: number;
  onProgress?: (point: TrainingHistoryPoint) => void;
  yieldEverySteps?: number;
}

async function descend(
  lossAt: (weights: WeightMatrix) => number,
  initial: WeightMatrix,
  options: TrainOptions,
): Promise<{ history: TrainingHistoryPoint[]; weights: WeightMatrix }> {
  const steps = options.steps ?? 120;
  const learningRate = options.learningRate ?? 5;
  const momentum = options.momentum ?? 0.9;
  const yieldEvery = options.yieldEverySteps ?? 15;
  assertSteps(steps);
  assertLearningRate(learningRate);
  if (!Number.isFinite(momentum) || momentum < 0 || momentum >= 1) {
    throw new RangeError("Momentum must be between 0 (inclusive) and 1 (exclusive).");
  }
  let weights = initial.map((row) => [...row]);
  const velocity = weights.map((row) => row.map(() => 0));
  const history: TrainingHistoryPoint[] = [{ step: 0, loss: lossAt(weights) }];
  options.onProgress?.(history[0]);
  for (let step = 1; step <= steps; step += 1) {
    const gradient = finiteDifferenceGradient(lossAt, weights);
    weights = weights.map((row, i) => row.map((value, j) => {
      velocity[i][j] = momentum * velocity[i][j] + gradient[i][j];
      return value - learningRate * velocity[i][j];
    }));
    if (step % yieldEvery === 0 || step === steps) {
      const point = { step, loss: lossAt(weights) };
      history.push(point);
      options.onProgress?.(point);
      await new Promise((resolve) => setTimeout(resolve, 0));
    }
  }
  return { history, weights };
}

/** Bounded SFT: finite-difference descent on W1 only, everything else frozen. */
export async function trainSftOnFixture(options: TrainOptions = {}): Promise<SftRunResult> {
  const initial = getTinyTransformerMlpInputWeights();
  const heldOutBefore = tokenLogProbability(initial, SFT_HELD_OUT.prompt, SFT_HELD_OUT.target);
  const { history, weights } = await descend((w) => sftLoss(w), initial, options);
  return {
    history,
    initialLoss: history[0].loss,
    finalLoss: history.at(-1)?.loss ?? history[0].loss,
    heldOutLogProbabilityBefore: heldOutBefore,
    heldOutLogProbabilityAfter: tokenLogProbability(weights, SFT_HELD_OUT.prompt, SFT_HELD_OUT.target),
    weights,
  };
}

/** Bounded DPO: finite-difference descent on W1 against the frozen fixture reference. */
export async function trainDpoOnFixture(options: TrainOptions & { beta?: number } = {}): Promise<DpoRunResult> {
  const reference = getTinyTransformerMlpInputWeights();
  const beta = options.beta ?? 0.5;
  const chosenBefore = tokenLogProbability(reference, DPO_TRIPLE.prompt, DPO_TRIPLE.chosen);
  const { history, weights } = await descend((w) => dpoLoss(w, reference, DPO_TRIPLE, beta), reference, options);
  return {
    history,
    initialLoss: history[0].loss,
    finalLoss: history.at(-1)?.loss ?? history[0].loss,
    winProbabilityBefore: impliedWinProbability(reference, reference, DPO_TRIPLE, beta),
    winProbabilityAfter: impliedWinProbability(weights, reference, DPO_TRIPLE, beta),
    chosenLogProbabilityBefore: chosenBefore,
    chosenLogProbabilityAfter: tokenLogProbability(weights, DPO_TRIPLE.prompt, DPO_TRIPLE.chosen),
    weights,
  };
}
