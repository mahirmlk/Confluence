export interface SegmentationSample {
  id: number;
  label: number;
  pixels: number[];
  mask: number[];
}

export interface SegmentationTrainConfig {
  sampleCount?: number;
  epochs?: number;
  batchSize?: number;
  learningRate?: number;
  filters1?: number;
  filters2?: number;
  seed?: number;
}

export interface SegmentationEpochSnapshot {
  epoch: number;
  train_loss: number;
  validation_loss: number;
  train_accuracy: number;
  validation_accuracy: number;
  validation_iou: number;
  validation_dice: number;
}

export interface SegmentationMetrics {
  pixelAccuracy: number;
  foregroundIoU: number;
  dice: number;
  tp: number;
  fp: number;
  fn: number;
}

export interface SegmentationTrainingResult {
  dataset: SegmentationSample[];
  train_count: number;
  validation_count: number;
  history: SegmentationEpochSnapshot[];
  final_metrics: SegmentationMetrics;
  parameterCount: number;
  architecture: string;
  selected_sample: SegmentationSample;
  predicted_mask: number[][];
  predicted_probabilities: number[][];
  runtime: { tensorflowjs_version: string; backend: string; seed: number };
}

declare const engine: {
  IMAGE_SIZE: number;
  makeSegmentationDataset(sampleCount?: number, seed?: number): SegmentationSample[];
  buildSegmentationModel(filters1: number, filters2: number, seed: number): unknown;
  segmentationMetrics(probabilities: number[][], masks: number[][]): SegmentationMetrics;
  trainSegmentation(
    config: SegmentationTrainConfig,
    emit?: (event: { type: string; [key: string]: unknown }) => void,
    shouldCancel?: () => boolean,
  ): Promise<SegmentationTrainingResult>;
};

export = engine;
