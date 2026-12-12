export interface SequenceSample {
  id: number;
  sequence: number[];
  label: 0 | 1;
}

export interface SequenceTrainConfig {
  cellType: string;
  units: number;
  epochs: number;
  batchSize: number;
  learningRate: number;
  optimizer: "adam" | "sgd";
  seed: number;
  sequenceLength?: number;
  sampleCount?: number;
}

export interface SequenceEpochSnapshot {
  epoch: number;
  train_loss: number;
  validation_loss: number;
  train_accuracy: number;
  validation_accuracy: number;
}

export interface SequenceTrainingResult {
  train_count: number;
  validation_count: number;
  history: SequenceEpochSnapshot[];
  selected_sample: SequenceSample;
  selected_probability: number;
  manual_probability: number | null;
  hidden_states: number[][] | null;
  input_gradient_norms: number[];
  runtime: { tensorflowjs_version: string; backend: string; seed: number };
}

declare const engine: {
  CELL_TYPES: readonly string[];
  makeSequenceDataset(sampleCount?: number, sequenceLength?: number, seed?: number): SequenceSample[];
  buildSequenceModel(cellType: string, units: number, seed: number): unknown;
  unrollSimpleRnn(
    weights: Array<{ name: string; weights: Array<{ shape: number[]; values: number[] }> }>,
    sequence: number[],
  ): { states: number[][]; logit: number; probability: number };
  trainSequence(
    config: SequenceTrainConfig,
    emit?: (event: { type: string; [key: string]: unknown }) => void,
    shouldCancel?: () => boolean,
  ): Promise<SequenceTrainingResult>;
};

export = engine;
