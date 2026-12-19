// Local-first type surface. The legacy FastAPI HTTP client was retired
// (see docs/update/FASTAPI_RETIREMENT_INVENTORY.md); the response/request
// shapes below are defined locally so consumers keep working without a
// generated-from-FastAPI types file.

export interface DatasetSample {
  X: number[][];
  y: number[];
}

interface PredictionRequestBase {
  algorithm: string;
  dataset_name: string;
  hyperparameters: Record<string, unknown>;
  resolution: number;
  noise: number;
  n_samples: number;
  session_id?: string | null;
}

export type PredictionRequest = Omit<PredictionRequestBase, "noise" | "n_samples"> & {
  noise?: number;
  n_samples?: number;
};

interface PredictionResponseBase {
  grid: number[][];
  contour_lines: number[][][];
  points: DatasetSample;
  algorithm: string;
  cache_hit: boolean;
  grid_bounds: Record<string, unknown>;
  viz_metadata?: Record<string, unknown> | null;
}

export type PredictionResponse = PredictionResponseBase & {
  grid_bounds: { x_min: number; x_max: number; y_min: number; y_max: number };
  viz_metadata?: {
    original_features: number;
    displayed_dimensions: number;
    scaled: boolean;
    pca_applied: boolean;
    explained_variance_ratio: number[] | null;
    total_variance_explained: number | null;
    class_names?: string[];
  };
};

interface ClassificationMetricsBase {
  accuracy: number;
  precision: number;
  recall: number;
  f1: number;
  confusion_matrix: number[][];
  roc_curve: Record<string, unknown>;
  log_loss?: number | null;
}

export type ClassificationMetrics = Omit<ClassificationMetricsBase, "roc_curve"> & {
  roc_curve: { fpr: number[]; tpr: number[] };
};

interface RegressionResponseBase {
  grid: number[][];
  uncertainty_grid?: number[][] | null;
  points: DatasetSample;
  algorithm: string;
  cache_hit: boolean;
  grid_bounds: Record<string, unknown>;
  viz_metadata?: Record<string, unknown> | null;
}

export type RegressionResponse = RegressionResponseBase & {
  grid_bounds: { x_min: number; x_max: number; y_min: number; y_max: number };
  viz_metadata?: {
    original_features: number;
    displayed_dimensions: number;
    scaled: boolean;
    pca_applied: boolean;
    explained_variance_ratio: number[] | null;
    total_variance_explained: number | null;
  };
};

interface ClusteringResponseBase {
  label_grid: number[][];
  points: DatasetSample;
  algorithm: string;
  metrics: Record<string, unknown>;
  cache_hit: boolean;
  grid_bounds: Record<string, unknown>;
  viz_metadata?: Record<string, unknown> | null;
}

export type ClusteringResponse = ClusteringResponseBase & {
  grid_bounds: { x_min: number; x_max: number; y_min: number; y_max: number };
  viz_metadata?: {
    original_features: number;
    displayed_dimensions: number;
    scaled: boolean;
    pca_applied: boolean;
    explained_variance_ratio: number[] | null;
    total_variance_explained: number | null;
  };
};

export interface DimReductionResponse {
  embedding: number[][];
  points: DatasetSample;
  algorithm: string;
  info: Record<string, unknown>;
  cache_hit: boolean;
}

export interface PermutationImportanceFeature {
  feature: string;
  feature_index: number;
  importance_mean: number;
  importance_repeat_std: number;
  importance_repeats: number[];
}

export interface PermutationImportanceResponse {
  scoring: string;
  baseline_score: number;
  n_repeats: number;
  random_state: number;
  test_fraction: number;
  split: string;
  n_train: number;
  n_test: number;
  features: PermutationImportanceFeature[];
  repeat_std_note: string;
  limitations: string[];
}

export interface RegressionMetricsResponse {
  r2: number;
  mse: number;
  rmse: number;
  mae: number;
  residuals: number[];
  predicted: number[];
  actual: number[];
}

export interface ClusteringElbowResponse {
  k_values: number[];
  inertias: number[];
  silhouettes: number[];
}

export interface ClassificationCrossValidationResponse {
  folds: { fold: number; accuracy: number; grid: number[][]; contour_lines: number[][][]; grid_bounds: { x_min: number; x_max: number; y_min: number; y_max: number } }[];
  mean_accuracy: number;
  std_accuracy: number;
}

export interface RegressionCrossValidationResponse {
  folds: { fold: number; r2: number; mse: number }[];
  mean_r2: number;
  std_r2: number;
}

export type CrossValidationResponse = ClassificationCrossValidationResponse | RegressionCrossValidationResponse;

export interface CoefficientResponse {
  coefficients: number[];
  intercept: number;
  feature_names: string[];
  model_type: string;
}

export interface LearningCurveResponse {
  train_sizes: number[];
  train_scores: number[];
  validation_scores: number[];
}

export interface SensitivityResponse {
  param1_values: number[];
  param2_values: number[];
  accuracy_grid: number[][];
}

export interface DecisionPathResponse {
  path: string[];
  prediction: number;
  model_type: string;
}

export interface ModelAutopsyRequest {
  algorithm: string;
  dataset_name: string;
  hyperparameters: Record<string, number>;
  noise: number;
  n_samples: number;
  test_fraction?: number;
  random_state?: number;
  max_cases?: number;
  neighbor_count?: number;
}

export interface ModelAutopsyFailure {
  sample_id: number;
  features: Array<{
    name: string;
    value: number;
    train_min: number;
    train_max: number;
    inside_train_range: boolean;
  }>;
  expected_class: number;
  predicted_class: number;
  predicted_probability: number | null;
  true_class_probability: number | null;
  margin: number | null;
  probabilities: Array<{ class_label: number; probability: number }>;
  neighbors: Array<{
    sample_id: number;
    label: number;
    distance: number;
    features: Array<{ name: string; value: number }>;
  }>;
  neighbor_distance_space: string;
  evidence: Array<{ kind: string; title: string; items: string[]; note: string }>;
  observations: Array<{ label: string; detail: string }>;
  hypotheses: Array<{
    statement: string;
    basis: string;
    evidence: string[];
    status: "possible explanation";
  }>;
  proposed_test: {
    id: string;
    description: string;
    parameter: string;
    baseline_value: number;
    candidate_value: number;
    candidate_hyperparameters: Record<string, number>;
    rationale: string;
    limitations: string[];
  } | null;
  proposed_test_unavailable_reason: string | null;
}

export interface ModelAutopsyCase {
  sample_id: number;
  expected_class: number;
  predicted_class: number;
  probabilities: Array<{ class_label: number; probability: number }> | null;
}

export interface ModelAutopsyResponse {
  schema_version: number;
  provenance: {
    engine: string;
    model_class: string;
    python_version: string;
    numpy_version: string;
    scikit_learn_version: string;
    computed_at: string;
  };
  config: {
    algorithm: string;
    dataset_name: string;
    hyperparameters: Record<string, number>;
    effective_hyperparameters: Record<string, number>;
    noise: number;
    n_samples: number;
    requested_n_samples: number;
    test_fraction: number;
    random_state: number;
  };
  split: {
    strategy: string;
    train_size: number;
    test_size: number;
    train_sample_ids: number[];
    holdout_sample_ids: number[];
    test_fraction: number;
    random_state: number;
    note: string;
  };
  feature_names: string[];
  metrics: {
    accuracy: number;
    balanced_accuracy: number;
    errors: number;
    total: number;
    per_class: Array<{
      class_label: number;
      precision: number;
      recall: number;
      f1: number;
      support: number;
    }>;
    confusion_matrix: number[][];
  };
  cases: ModelAutopsyCase[];
  failures: ModelAutopsyFailure[];
  failure_count: number;
  returned_failure_count: number;
  truncated: boolean;
  limitations: string[];
  /** Added only by local uploaded-CSV Pyodide runs; API responses omit this private source linkage. */
  local_source_identity?: {
    kind: "uploaded-csv";
    source_sha256: string;
    row_count: number;
    holdout_source_row_ids: string[];
  };
}
















// --- V2 Dataset APIs ---

export interface DatasetMetaV2 {
  name: string;
  display_name: string;
  description: string;
  story: string;
  source: string;
  family: string;
  category: string;
  target_column: string | null;
  n_rows: number;
  n_features: number;
  n_classes: number | null;
  feature_names: string[];
  feature_types: string[];
  missing_values: boolean;
  difficulty: string;
  recommended_algorithms: string[];
  tags: string[];
  license: string | null;
  provenance_status: "unverified" | "verified" | "restricted" | "not-applicable";
  source_url: string | null;
  publisher: string | null;
  source_version: string | null;
  retrieved_at: string | null;
  license_url: string | null;
  attribution: string | null;
  source_sha256: string | null;
  derived_sha256: string | null;
  preprocessing_notes: string | null;
}

export interface DatasetListV2Response {
  datasets: DatasetMetaV2[];
  total: number;
}

export interface DatasetDetailV2Response {
  metadata: DatasetMetaV2;
  sample: string[][];
}

export interface CategoryInfo {
  name: string;
  count: number;
  families: string[];
}





// --- Explain APIs ---

export interface ExplainPredictionResponse {
  prediction: number;
  probabilities: number[];
  explanation: {
    path?: Array<Record<string, unknown>>;
    contributions?: Array<Record<string, unknown>>;
    feature_importance?: Array<Record<string, unknown>>;
    neighbors?: Array<Record<string, unknown>>;
    model_type: string;
    [key: string]: unknown;
  };
}

export interface ExplainMetricResponse {
  metric: string;
  explanation: {
    value?: number;
    formula?: string;
    calculation?: string;
    explanation?: string;
    breakdown_by_class?: Array<Record<string, unknown>>;
    details?: Array<Record<string, unknown>>;
    [key: string]: unknown;
  };
}

export interface LearningTipResponse {
  tip: string;
  element: string;
  algorithm: string;
}




// --- Compare APIs ---

export interface HyperparamComparisonResult {
  config: Record<string, number>;
  config_label: string;
  grid: number[][];
  contour_lines: number[][][];
  train_accuracy: number;
  test_accuracy: number;
  gap: number;
}

export interface HyperparamComparisonResponse {
  results: HyperparamComparisonResult[];
  grid_bounds: { x_min: number; x_max: number; y_min: number; y_max: number };
}

export interface RaceResult {
  algorithm: string;
  grid: number[][];
  accuracy: number;
  train_time: number;
  pred_time: number;
  grid_bounds: { x_min: number; x_max: number; y_min: number; y_max: number };
}

export interface BenchmarkResult {
  algorithm: string;
  dataset: string;
  accuracy: number;
  train_time: number;
  pred_time: number;
  peak_memory_kb: number;
  n_samples: number;
  n_features: number;
  error?: string;
}



// --- Tools APIs ---

export interface PCAResponse {
  embedding: number[][];
  labels: number[];
  feature_names: string[];
  n_components: number;
  total_variance_explained: number;
  variance_per_component: number[];
  cumulative_variance: number[];
  all_variance: number[];
  feature_contributions: Array<{
    pc: number;
    variance_explained: number;
    contributions: Array<{ feature: string; loading: number; abs_loading: number }>;
  }>;
}

export interface CodeResponse {
  code: string;
  language: string;
}

export interface AssistantResponse {
  response: string;
  source: string;
}



