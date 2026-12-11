import type { ArchitectureSummary, BuilderLayerSpec } from "./nn-builder-spec.d.cts";

export interface BuilderTrainConfig {
  layers: BuilderLayerSpec[];
  epochs: number;
  batchSize: number;
  learningRate: number;
  optimizer: "adam" | "sgd";
  seed: number;
  sampleCount?: number;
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
  buildModel(layers: BuilderLayerSpec[], seed: number): { model: unknown; summary: ArchitectureSummary };
  collectWeights(model: { layers: Array<{ name: string; getWeights(): Array<{ shape: number[]; dataSync(): ArrayLike<number> }> }> }): Array<{ name: string; weights: Array<{ shape: number[]; values: number[] }> }>;
  trainBuiltArchitecture(
    config: BuilderTrainConfig,
    emit?: (event: { type: string; [key: string]: unknown }) => void,
    shouldCancel?: () => boolean,
  ): Promise<BuilderTrainingResult>;
};

export = engine;
