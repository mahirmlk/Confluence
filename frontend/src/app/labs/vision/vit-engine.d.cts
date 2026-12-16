export interface VitShapeSample {
  id: number;
  label: number;
  pixels: number[];
}

export interface VitTrainConfig {
  sampleCount?: number;
  epochs?: number;
  batchSize?: number;
  learningRate?: number;
  heads?: number;
  blocks?: number;
  dModel?: number;
  mlpDim?: number;
  seed?: number;
}

export interface VitEpochSnapshot {
  epoch: number;
  train_loss: number;
  validation_loss: number;
  train_accuracy: number;
  validation_accuracy: number;
}

export interface VitAttentionBlock {
  block: number;
  heads: number[][][];
  head_averaged: number[][];
}

export interface VitTrainingResult {
  dataset: VitShapeSample[];
  train_count: number;
  validation_count: number;
  history: VitEpochSnapshot[];
  confusion: number[][];
  final_accuracy: number;
  final_loss: number;
  parameterCount: number;
  architecture: string;
  selected_sample: VitShapeSample;
  probabilities: number[];
  predicted_class: number;
  token_labels: string[];
  token_norms: number[];
  attention: {
    patch_size: number;
    grid_size: number;
    token_count: number;
    heads: number;
    blocks: VitAttentionBlock[];
  };
  class_names: string[];
  runtime: { tensorflowjs_version: string; backend: string; seed: number };
}

declare const engine: {
  CLASS_NAMES: readonly string[];
  GRID_SIZE: number;
  PATCH_SIZE: number;
  TOKEN_COUNT: number;
  VIT_TRAIN_CONFIG: Readonly<Required<VitTrainConfig>>;
  buildVitModel(config: Required<VitTrainConfig>): {
    forward(images: unknown, collectAttention?: boolean): { logits: unknown; attentions: unknown[]; embedding: unknown };
    variables: Array<{ dispose(): void; size: number }>;
    parameterCount: number;
  };
  tokenLabels(): string[];
  validateVitConfig(config: VitTrainConfig): Required<VitTrainConfig>;
  trainVit(
    config: VitTrainConfig,
    emit?: (event: { type: string; [key: string]: unknown }) => void,
    shouldCancel?: () => boolean,
  ): Promise<VitTrainingResult>;
};

export = engine;
