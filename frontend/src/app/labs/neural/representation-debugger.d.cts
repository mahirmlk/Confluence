type Sample = { id: number; x: number; y: number; label: 0 | 1; split?: "train" | "validation" | "unknown" };
type WeightTensor = { shape: number[]; values: number[] };
type LayerWeights = { name: string; weights: WeightTensor[] };
type AnalysisPoint = {
  id: number;
  label: 0 | 1;
  split: string;
  x: number;
  y: number;
  hidden_activation: number[];
  hidden_gradient: number[];
  probability: number;
  loss: number;
  gradient_norms: number[];
};
type UnitSummary = {
  unit: number;
  mean: number;
  standard_deviation: number;
  saturation_rate: number;
  low_response_rate: number;
  class_mean: (number | null)[];
  finite: boolean;
};
type Analysis = {
  sample_count: number;
  analyzed_count: number;
  class_counts?: number[];
  non_finite_weight_count: number;
  non_finite_activation_count?: number;
  non_finite_result_count?: number;
  invalid_samples: (number | null)[];
  units: UnitSummary[];
  points: AnalysisPoint[];
  gradient_rms_by_layer: { layer: number; label: string; rms: number; maximum: number; finite: boolean }[];
  class_separation: null | { centroid_distance: number; pooled_rms_radius: number; ratio: number | null; definition: string };
};
export function analyzeRepresentations(weights: LayerWeights[], samples: Sample[]): Analysis;
export function buildPyTorchReference(args: {
  weights: LayerWeights[];
  samples: Sample[];
  trainIds: number[];
  validationIds: number[];
  config: { hiddenUnits: number; epochs: number; batchSize: number; learningRate: number; optimizer: "adam" | "sgd"; seed: number; sampleCount: number };
  epoch: number;
  metrics: Record<string, number>;
  predictions: number[];
}): string;
export const MAX_SAMPLES: number;
