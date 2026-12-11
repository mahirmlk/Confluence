import type { ArchitectureSummary, BuilderLayerSpec } from "./nn-builder-spec.d.cts";

export type BuilderOptimizerName = "sgd" | "momentum" | "rmsprop" | "adam" | "adamw";

export interface BuilderTrainConfig {
  layers: BuilderLayerSpec[];
  epochs: number;
  batchSize: number;
  learningRate: number;
  optimizer: BuilderOptimizerName;
  seed: number;
  sampleCount?: number;
}

export interface OptimizerRaceConfig {
  layers: BuilderLayerSpec[];
  epochs: number;
  batchSize: number;
  learningRate: number;
  seed: number;
  sampleCount?: number;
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
  }>;
  final: {
    epoch: number;
    train_loss: number;
    validation_loss: number;
    train_accuracy: number;
    validation_accuracy: number;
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
  runtime: { tensorflowjs_version: string; backend: string; seed: number };
}

declare const engine: {
  OPTIMIZERS: readonly BuilderOptimizerName[];
  AdamWOptimizer: new (learningRate: number, weightDecay?: number) => { dispose(): void };
  createOptimizer(name: string, learningRate: number): { dispose(): void };
  buildModel(layers: BuilderLayerSpec[], seed: number): { model: unknown; summary: ArchitectureSummary };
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
