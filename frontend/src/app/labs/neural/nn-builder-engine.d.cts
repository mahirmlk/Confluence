import type { ArchitectureSummary, BuilderLayerSpec } from "./nn-builder-spec.d.cts";

export type BuilderOptimizerName = "sgd" | "momentum" | "rmsprop" | "adam" | "adamw";
export type BuilderLrSchedule = "constant" | "step" | "exponential" | "cosine";
export type BuilderGradientClip =
  | { mode: "value"; maxValue: number }
  | { mode: "globalNorm"; maxNorm: number };
export type BuilderNormalization = "none" | "batch" | "layer";
export type BuilderInitializer = "glorotUniform" | "heNormal" | "orthogonal" | "zeros";

export interface BuilderTrainConfig {
  layers: BuilderLayerSpec[];
  epochs: number;
  batchSize: number;
  learningRate: number;
  optimizer: BuilderOptimizerName;
  seed: number;
  sampleCount?: number;
  lrSchedule?: BuilderLrSchedule;
  lrDecay?: number;
  lrStepEpochs?: number;
  gradientClip?: BuilderGradientClip | null;
  normalization?: BuilderNormalization;
  initializer?: BuilderInitializer;
}

export interface OptimizerRaceConfig {
  layers: BuilderLayerSpec[];
  epochs: number;
  batchSize: number;
  learningRate: number;
  seed: number;
  sampleCount?: number;
  lrSchedule?: BuilderLrSchedule;
  lrDecay?: number;
  lrStepEpochs?: number;
  gradientClip?: BuilderGradientClip | null;
  normalization?: BuilderNormalization;
  initializer?: BuilderInitializer;
  optimizers: BuilderOptimizerName[];
}

export interface OptimizerRaceEntry {
  optimizer: string;
  diverged: boolean;
  stepsExecuted: number;
  history: Array<{
    epoch: number;
    train_loss: number;
    validation_loss: number;
    train_accuracy: number;
    validation_accuracy: number;
    learning_rate?: number;
    gradient_clip_fraction?: number;
  }>;
  final: {
    epoch: number;
    train_loss: number;
    validation_loss: number;
    train_accuracy: number;
    validation_accuracy: number;
    learning_rate?: number;
    gradient_clip_fraction?: number;
  } | null;
}

export interface OptimizerRaceResult {
  results: OptimizerRaceEntry[];
  winner: string | null;
  winningValidationLoss: number | null;
  architecture: ArchitectureSummary;
  train_count: number;
  validation_count: number;
  runtime: { tensorflowjs_version: string; backend: string; seed: number };
}

export interface BuilderEpochSnapshot {
  epoch: number;
  train_loss: number;
  validation_loss: number;
  train_accuracy: number;
  validation_accuracy: number;
  learning_rate: number;
  gradient_clip_enabled: boolean;
  gradient_clip_fraction: number;
  weights: Array<{ name: string; weights: Array<{ shape: number[]; values: number[] }> }>;
}

export interface BuilderTrainingResult {
  train_count: number;
  validation_count: number;
  history: BuilderEpochSnapshot[];
  weights: Array<{ name: string; weights: Array<{ shape: number[]; values: number[] }> }>;
  architecture: ArchitectureSummary;
  layers: BuilderLayerSpec[];
  selected_sample: { x: number; y: number; label: 0 | 1; id: number };
  selected_forward: {
    hiddenPreactivation: number[];
    hiddenActivation: number[];
    logit: number;
    probability: number;
    target: number;
    loss: number;
  } | null;
  selected_gradient_norms: number[];
  runtime: { tensorflowjs_version: string; backend: string; seed: number; normalization: BuilderNormalization; initializer: BuilderInitializer };
}

declare const engine: {
  NORMALIZATIONS: readonly BuilderNormalization[];
  INITIALIZERS: readonly BuilderInitializer[];
  LR_SCHEDULES: readonly BuilderLrSchedule[];
  GRADIENT_CLIP_MODES: readonly string[];
  OPTIMIZERS: readonly BuilderOptimizerName[];
  learningRateAtEpoch(schedule: string | undefined, baseLearningRate: number, epoch: number, totalEpochs: number, options?: { decay?: number; stepEpochs?: number }): number;
  setOptimizerLearningRate(optimizer: { learningRate: number; setLearningRate?: (lr: number) => void }, learningRate: number): void;
  validateGradientClip(clip: BuilderGradientClip | null | undefined): BuilderGradientClip | null;
  attachGradientClipping<T extends { applyGradients: (grads: unknown) => void }>(optimizer: T, clip: BuilderGradientClip | null | undefined): { optimizer: T; stats: { calls: number; clippedCalls: number } };
  AdamWOptimizer: new (learningRate: number, weightDecay?: number) => { dispose(): void };
  createOptimizer(name: string, learningRate: number): { dispose(): void };
  buildModel(layers: BuilderLayerSpec[], seed: number, options?: { normalization?: BuilderNormalization; initializer?: BuilderInitializer }): { model: unknown; summary: ArchitectureSummary };
  collectWeights(model: { layers: Array<{ name: string; getWeights(): Array<{ shape: number[]; dataSync(): ArrayLike<number> }> }> }): Array<{ name: string; weights: Array<{ shape: number[]; values: number[] }> }>;
  trainBuiltArchitecture(
    config: BuilderTrainConfig,
    emit?: (event: { type: string; [key: string]: unknown }) => void,
    shouldCancel?: () => boolean,
  ): Promise<BuilderTrainingResult>;
  trainOptimizerRace(
    config: OptimizerRaceConfig,
    emit?: (event: { type: string; [key: string]: unknown }) => void,
    shouldCancel?: () => boolean,
  ): Promise<OptimizerRaceResult>;
};

export = engine;
