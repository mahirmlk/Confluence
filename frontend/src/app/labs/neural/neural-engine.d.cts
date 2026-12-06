type Sample = { x: number; y: number; label: 0 | 1; id: number };
type WeightTensor = { shape: number[]; values: number[] };
type LayerWeights = { name: string; weights: WeightTensor[] };
type EpochSnapshot = {
  epoch: number;
  train_loss: number;
  validation_loss: number;
  train_accuracy: number;
  validation_accuracy: number;
  weights: LayerWeights[];
};
type TrainConfig = {
  hiddenUnits: number;
  epochs: number;
  batchSize: number;
  learningRate: number;
  optimizer: "adam" | "sgd";
  seed: number;
  sampleCount?: number;
};
type EngineEvent =
  | { type: "dataset"; dataset: Sample[]; train_count: number; validation_count: number; training_ids: number[]; validation_ids: number[] }
  | { type: "epoch"; snapshot: EpochSnapshot; decision_grid?: Float32Array };
type TrainingResult = {
  train_count: number;
  validation_count: number;
  weights: LayerWeights[];
  selected_sample: Sample;
  selected_forward: {
    hiddenPreactivation: number[];
    hiddenActivation: number[];
    logit: number;
    probability: number;
    target: number;
    loss: number;
  };
  selected_gradient_norms: number[];
  runtime: { tensorflowjs_version: string; backend: string; seed: number };
};

declare const engine: {
  makeXorDataset(sampleCount?: number, seed?: number): Sample[];
  stratifiedSplit(samples: Sample[], seed: number, validationFraction?: number): { train: Sample[]; validation: Sample[] };
  forward(weights: LayerWeights[], sample: Sample): TrainingResult["selected_forward"];
  trainXor(config: TrainConfig, emit?: (event: EngineEvent) => void, shouldCancel?: () => boolean): Promise<TrainingResult>;
  probeRuntime(): Promise<{ backend: string; version: string; checksum: number }>;
};

export = engine;
