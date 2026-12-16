export interface ShapeSample {
  id: number;
  label: number;
  pixels: number[];
}

export interface CnnTrainConfig {
  sampleCount?: number;
  epochs?: number;
  batchSize?: number;
  learningRate?: number;
  filters1?: number;
  filters2?: number;
  seed?: number;
}

export interface CnnEpochSnapshot {
  epoch: number;
  train_loss: number;
  validation_loss: number;
  train_accuracy: number;
  validation_accuracy: number;
}

export interface CnnTrainingResult {
  dataset: ShapeSample[];
  train_count: number;
  validation_count: number;
  history: CnnEpochSnapshot[];
  confusion: number[][];
  final_accuracy: number;
  parameterCount: number;
  architecture: string;
  selected_sample: ShapeSample;
  feature_maps: number[][][];
  occlusion: { baseProbabilities: number[]; drops: number[][] };
  gradcam: { heatmap: number[][]; classIndex: number; classProbability: number; channelContributions: number[] };
  class_names: string[];
  runtime: { tensorflowjs_version: string; backend: string; seed: number };
}

export interface TextbookGradCamResult {
  heatmap: number[][];
  heatmapLowRes: number[][];
  channelWeights: number[];
  classifierWeights: number[];
  predictedClass: number;
  targetClass: number;
  classProbability: number;
  probabilities: number[];
  featureMapShape: [number, number, number];
  featureMaps: number[][][];
  class_names: string[];
}

export interface GapTrainingResult {
  model: unknown;
  train_count: number;
  validation_count: number;
  history: CnnEpochSnapshot[];
  confusion: number[][];
  final_accuracy: number;
  parameterCount: number;
  architecture: string;
  validationSamples: ShapeSample[];
  class_names: string[];
  runtime: { tensorflowjs_version: string; backend: string; seed: number };
}

declare const engine: {
  CLASS_NAMES: readonly string[];
  IMAGE_SIZE: number;
  makeShapeDataset(sampleCount?: number, seed?: number): ShapeSample[];
  buildCnn(filters1: number, filters2: number, seed: number): unknown;
  buildGapCnn(filters1: number, filters2: number, seed: number): unknown;
  gapArchitecture(filters1: number, filters2: number): string;
  computeTextbookGradCam(model: unknown, sample: ShapeSample, targetClass?: number): TextbookGradCamResult;
  trainCnn(
    config: CnnTrainConfig,
    emit?: (event: { type: string; [key: string]: unknown }) => void,
    shouldCancel?: () => false | boolean,
  ): Promise<CnnTrainingResult>;
  trainGapCnn(
    config: CnnTrainConfig,
    emit?: (event: { type: string; [key: string]: unknown }) => void,
    shouldCancel?: () => false | boolean,
  ): Promise<GapTrainingResult>;
};

export = engine;
