export interface GaussianMixture {
  means: number[];
  weights: number[];
  componentStdDev: number;
}

export interface DiffusionSchedule {
  steps: number;
  beta: number[];
  alpha: number[];
  alphaBar: number[];
}

export interface Summary {
  count: number;
  mean: number;
  variance: number;
  standardDeviation: number;
}

export interface ExperimentOptions {
  steps?: number;
  betaStart?: number;
  betaEnd?: number;
  sampleCount?: number;
  seed?: number;
}

export interface DiffusionResult {
  seed: number;
  sampleCount: number;
  schedule: DiffusionSchedule;
  targetValues: number[];
  generatedValues: number[];
  forwardSamplesByT: number[][];
  reversePaths: number[][];
  selectedForwardPath: number[];
  targetSummary: Summary;
  terminalSummary: Summary;
  generatedSummary: Summary;
}

export const DEFAULT_MIXTURE: Readonly<GaussianMixture>;
export const LIMITS: Readonly<{ minSteps: number; maxSteps: number; minSamples: number; maxSamples: number }>;
export function createRandom(seed: number): () => number;
export function buildSchedule(steps?: number, betaStart?: number, betaEnd?: number): DiffusionSchedule;
export function sampleInitial(mixture?: GaussianMixture, random?: () => number): { component: number; value: number };
export function theoreticalMarginal(mixture: GaussianMixture, schedule: DiffusionSchedule, timestep: number): { mean: number; variance: number; componentMeans: number[]; componentVariance: number };
export function sampleForwardPath(initial: { value: number }, schedule: DiffusionSchedule, random: () => number): number[];
export function posteriorComponentProbabilities(valueAtT: number, timestep: number, mixture: GaussianMixture, schedule: DiffusionSchedule): number[];
export function posteriorComponentMoments(valueAtT: number, timestep: number, component: number, mixture: GaussianMixture, schedule: DiffusionSchedule): { mean: number; variance: number };
export function posteriorMean(valueAtT: number, timestep: number, mixture: GaussianMixture, schedule: DiffusionSchedule): number;
export function sampleReverseStep(valueAtT: number, timestep: number, mixture: GaussianMixture, schedule: DiffusionSchedule, random: () => number): number;
export function sampleExactTerminal(mixture: GaussianMixture, schedule: DiffusionSchedule, random: () => number): number;
export function sampleReversePath(mixture: GaussianMixture, schedule: DiffusionSchedule, random: () => number): number[];
export function summarize(values: number[]): Summary;
export function runDiffusionExperiment(options?: ExperimentOptions): DiffusionResult;
