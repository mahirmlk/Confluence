import type { ClassificationCrossValidationResponse, ClassificationMetrics, ClusteringResponse, CoefficientResponse, DimReductionResponse, ModelAutopsyRequest, ModelAutopsyResponse, PermutationImportanceResponse, PredictionResponse, RegressionMetricsResponse, RegressionResponse } from "@confluence/api-core/client";
import type { LocalAlgorithmRaceClassifier, LocalAutopsyClassifier, LocalClassifierAlgorithm } from "./local-classifier-capabilities.ts";
import type { LocalBinarySyntheticClassificationDataset, LocalBuiltinClassificationDataset, LocalDimReductionDataset, LocalMulticlassSyntheticClassificationDataset, LocalSyntheticClassificationDataset } from "./local-dataset-capabilities.ts";
import { probeLocalRuntime } from "./local-runtime-probe.ts";
import { prepareRuntimeAssetCache } from "./runtime-asset-cache.ts";
import { isValidExperimentEventTransition, LOCAL_COMPUTE_PROTOCOL_VERSION, parseExperimentEvent, parseLocalWorkerEvent, type ExperimentEvent, type LocalRuntimeProvenance, type LocalWorkerEvent, type ReplayRuntimeProvenance } from "@confluence/schemas/worker-contract";
import { LOCAL_RESULT_CACHE_REVISION, LocalResultCache, localResultCacheKey } from "./local-result-cache.ts";

const LOCAL_RESULT_CACHE_SCOPE = `${LOCAL_RESULT_CACHE_REVISION}:protocol-${LOCAL_COMPUTE_PROTOCOL_VERSION}:pyodide-0.27.7:ml-core-522c4948b27199bfcdf3b7d374f6e292373fd016afeebd3bff3040bb20813c4c`;

export interface LocalLogisticRequest {
  algorithm: "logistic-regression";
  dataset_name: "blobs";
  hyperparameters: { C?: number };
  noise: number;
  n_samples: number;
  resolution: number;
}

export interface LocalClusteringRequest {
  operation: "clustering";
  algorithm: "kmeans" | "dbscan" | "agglomerative" | "gmm" | "spectral";
  dataset_name: LocalDimReductionDataset;
  hyperparameters: { n_clusters?: number; eps?: number; min_samples?: number };
  noise: number;
  n_samples: number;
  resolution: number;
}
export interface LocalLegacyKMeansRequest {
  algorithm: "kmeans";
  dataset_name: "blobs";
  hyperparameters: { n_clusters: number };
  noise: number;
  n_samples: number;
  resolution: number;
}

export interface LocalGaussianNBRequest {
  algorithm: "gaussian-nb";
  dataset_name: "blobs";
  hyperparameters: { var_smoothing?: number };
  noise: number;
  n_samples: number;
  resolution: number;
}

export interface LocalDecisionTreeRequest {
  algorithm: "decision-tree";
  dataset_name: "blobs";
  hyperparameters: { max_depth: number };
  noise: number;
  n_samples: number;
  resolution: number;
}

export interface LocalKNNRequest {
  algorithm: "knn";
  dataset_name: "blobs";
  hyperparameters: { n_neighbors: number };
  noise: number;
  n_samples: number;
  resolution: number;
}

export interface LocalRandomForestRequest {
  algorithm: "random-forest";
  dataset_name: "blobs";
  hyperparameters: { n_estimators: number };
  noise: number;
  n_samples: number;
  resolution: number;
}

export interface LocalSyntheticClassificationRequest {
  operation: "synthetic-classification";
  algorithm: LocalClassifierAlgorithm;
  dataset_name: LocalSyntheticClassificationDataset;
  hyperparameters: Record<string, number>;
  noise: number;
  n_samples: number;
  resolution: number;
}

/** The exact extracted built-in two-feature scikit-learn datasets (not generated synthetic data). */
export interface LocalBuiltinClassificationRequest {
  operation: "builtin-classification";
  algorithm: LocalClassifierAlgorithm;
  dataset_name: LocalBuiltinClassificationDataset;
  hyperparameters: Record<string, number>;
  noise: number;
  n_samples: number;
  resolution: number;
}

export interface LocalClassificationMetricsRequest {
  operation: "classification-metrics";
  algorithm: LocalAutopsyClassifier;
  dataset_name: LocalSyntheticClassificationDataset;
  hyperparameters: Record<string, number>;
  noise: number;
  n_samples: number;
}

export interface LocalClassificationLearningCurveRequest extends Omit<LocalClassificationMetricsRequest, "operation"> {
  operation: "classification-learning-curve";
}

export interface LocalClassificationCrossValidationRequest extends Omit<LocalClassificationMetricsRequest, "operation"> {
  operation: "classification-cross-validation";
  n_folds: number;
}

export interface LocalClassificationCoefficientsRequest {
  operation: "classification-coefficients";
  algorithm: LocalClassifierAlgorithm;
  dataset_name: LocalSyntheticClassificationDataset;
  hyperparameters: Record<string, number>;
  noise: number;
  n_samples: number;
}

export interface LocalRegressionRequest {
  operation: "regression";
  algorithm: "linear-regression" | "ridge" | "lasso" | "elastic-net" | "svr-linear" | "svr-rbf" | "svr-poly" | "decision-tree-regressor" | "knn-regressor" | "random-forest-regressor" | "gradient-boosting-regressor" | "gaussian-process-regressor" | "mlp-regressor";
  dataset_name: "sine" | "diabetes" | "diabetes-full";
  hyperparameters: { alpha?: number; l1_ratio?: number; C?: number; degree?: number; max_depth?: number; n_neighbors?: number; n_estimators?: number; hidden_layer_sizes?: number };
  noise: number;
  n_samples: number;
  resolution: number;
}

export interface LocalRegressionMetricsRequest {
  operation: "regression-metrics";
  algorithm: LocalRegressionRequest["algorithm"];
  dataset_name: LocalRegressionRequest["dataset_name"];
  hyperparameters: LocalRegressionRequest["hyperparameters"];
  noise: number;
  n_samples: number;
}

export interface LocalRegressionLearningCurveRequest extends Omit<LocalRegressionMetricsRequest, "operation"> {
  operation: "regression-learning-curve";
}

export interface LocalRegressionCrossValidationRequest extends Omit<LocalRegressionMetricsRequest, "operation"> {
  operation: "regression-cross-validation";
  n_folds: number;
}

export interface LocalLearningCurveResponse {
  train_sizes: number[];
  train_scores: number[];
  validation_scores: number[];
}
export type LocalRegressionLearningCurveResponse = LocalLearningCurveResponse;

export interface LocalRegressionCrossValidationResponse {
  folds: Array<{ fold: number; r2: number; mse: number }>;
  mean_r2: number;
  std_r2: number;
}

export interface LocalDimReductionRequest {
  operation: "dim-reduction";
  algorithm: "pca" | "tsne" | "umap" | "isomap" | "lda";
  dataset_name: string;
  hyperparameters: Record<string, number>;
  n_components: 2 | 3;
  noise: number;
  n_samples: number;
}

export interface LocalTrainingPlaygroundRequest {
  operation: "training-playground";
  algorithm: "logistic-regression" | "mlp" | "decision-tree" | "knn" | "adaboost" | "gradient-boosting" | "random-forest";
  dataset_name: LocalSyntheticClassificationDataset;
  hyperparameters: Record<string, number>;
  noise: number;
  n_samples: number;
  resolution: number;
}

export interface LocalTrainingPlaygroundResult {
  frames: Array<{
    type: "frame";
    grid: number[][];
    grid_kind: "probability" | "predicted-class";
    class_count: number;
    grid_bounds: { x_min: number; x_max: number; y_min: number; y_max: number };
    loss?: number;
    loss_history?: number[];
    train_accuracy?: number;
    weights?: Record<string, unknown>;
    epoch?: number;
    total_epochs?: number;
    depth?: number;
    max_depth?: number;
    k?: number;
    max_k?: number;
    n_trees?: number;
    total_trees?: number;
    n_leaves?: number;
    n_nodes?: number;
    tree?: Record<string, unknown>;
    accuracy_history?: number[];
  }>;
  resolution: number;
  seed: 42;
}

export interface LocalAlgorithmRaceRequest {
  operation: "algorithm-race";
  algorithms: LocalAlgorithmRaceClassifier[];
  dataset_name: LocalSyntheticClassificationDataset;
  noise: number;
  n_samples: number;
  resolution: number;
}

export interface LocalBenchmarkSuiteRequest {
  operation: "benchmark-suite";
  algorithms: string[];
  datasets: string[];
  noise: number;
  n_samples: number;
}
export interface LocalBenchmarkSuiteResult {
  results: Array<{
    algorithm: string;
    dataset: string;
    accuracy: number | null;
    train_time: number | null;
    pred_time: number | null;
    peak_memory_kb: null;
    n_samples: number;
    n_features: number;
    n_train: number;
    n_test: number;
    random_state: 42;
    error: string | null;
  }>;
  datasets: string[];
  n_samples: number;
  seed: 42;
}

export interface LocalHyperparameterComparisonRequest {
  operation: "hyperparameter-comparison";
  algorithm: string;
  dataset_name: string;
  configs: Record<string, number>[];
  noise: number;
  n_samples: number;
  resolution: number;
}
export interface LocalHyperparameterComparisonResult {
  results: Array<{
    config: Record<string, number>;
    config_label: string;
    grid: number[][];
    grid_kind: "probability" | "predicted-class";
    contour_lines: number[][][];
    train_accuracy: number;
    test_accuracy: number;
    gap: number;
    n_train: number;
    n_test: number;
    random_state: 42;
  }>;
  grid_bounds: { x_min: number; x_max: number; y_min: number; y_max: number };
  dataset_name: string;
  n_samples: number;
  resolution: number;
  seed: 42;
}

export interface LocalDatasetGeneratorRequest {
  operation: "dataset-generator-preview";
  generator: "spiral" | "xor" | "gaussian" | "swiss-roll" | "circles" | "moons" | "linearly-separable";
  n_samples: number;
  noise: number;
  n_classes: number;
}
export interface LocalDatasetGeneratorResult {
  X: number[][];
  y: number[];
  generator: LocalDatasetGeneratorRequest["generator"];
  n_samples: number;
  n_classes: number;
}

export interface LocalAlgorithmRaceResult {
  results: Array<{
    algorithm: LocalAlgorithmRaceClassifier;
    grid: number[][];
    grid_kind: "probability" | "predicted-class";
    class_count: number;
    accuracy: number;
    train_time: number;
    pred_time: number;
    grid_bounds: { x_min: number; x_max: number; y_min: number; y_max: number };
    n_train: number;
    n_test: number;
    random_state: 42;
  }>;
  dataset_name: LocalSyntheticClassificationDataset;
  n_samples: number;
  resolution: number;
  seed: 42;
}

export type LocalComputeRequest = LocalLogisticRequest | LocalGaussianNBRequest | LocalDecisionTreeRequest | LocalKNNRequest | LocalRandomForestRequest | LocalSyntheticClassificationRequest | LocalBuiltinClassificationRequest | LocalClusteringRequest | LocalLegacyKMeansRequest;
export interface LocalUploadedClassificationRequest {
  operation: "uploaded-classification";
  algorithm: LocalClassifierAlgorithm;
  hyperparameters: Record<string, number>;
  X: number[][];
  y: number[];
  feature_names: string[];
  class_names: string[];
  resolution: number;
}
export type LocalComputeResponse = PredictionResponse | ClusteringResponse | RegressionResponse;
export type LocalAutopsyRequest = Omit<ModelAutopsyRequest, "algorithm"> & { operation: "autopsy"; algorithm: LocalAutopsyClassifier };
export interface LocalUploadedAutopsyRequest {
  operation: "uploaded-autopsy";
  algorithm: LocalAutopsyClassifier;
  hyperparameters: Record<string, number>;
  X: number[][];
  y: number[];
  feature_names: string[];
  class_names: string[];
  source_sha256: string;
  row_ids: string[];
  test_fraction: number;
  random_state: 42;
  max_cases: number;
  neighbor_count: number;
}
export interface LocalUploadedPermutationImportanceRequest {
  operation: "uploaded-permutation";
  algorithm: LocalAutopsyClassifier;
  hyperparameters: Record<string, number>;
  X: number[][];
  y: number[];
  feature_names: string[];
  class_names: string[];
  source_sha256: string;
  row_ids: string[];
  scoring: "accuracy" | "balanced_accuracy" | "f1_macro";
  n_repeats: number;
  random_state: 42;
}
export interface LocalPermutationImportanceRequest {
  operation: "permutation";
  algorithm: LocalAutopsyClassifier;
  dataset_name: LocalSyntheticClassificationDataset;
  hyperparameters: Record<string, number>;
  noise: number;
  n_samples: number;
  scoring: "accuracy" | "balanced_accuracy" | "f1_macro";
  n_repeats: number;
  random_state: 42;
}
export interface LocalCounterfactualRequest {
  operation: "counterfactual";
  algorithm: LocalAutopsyClassifier;
  dataset_name: LocalBinarySyntheticClassificationDataset;
  hyperparameters: Record<string, number>;
  noise: number;
  n_samples: number;
  immutable_feature_index: number | null;
  random_state: 42;
}
export interface CounterfactualCandidate {
  changed_feature_index: number;
  changed_feature: string;
  from: number;
  to: number;
  normalized_distance: number;
  predicted_label: number;
  probability_desired_class: number | null;
  features: number[];
}
export interface CounterfactualResult {
  status: "found" | "no-single-feature-flip" | "no-misclassified-holdout-sample";
  found: boolean;
  test_fraction: number;
  split: string;
  n_train: number;
  n_test: number;
  n_misclassified: number;
  random_state: number;
  immutable_feature_index: number | null;
  sample: {
    holdout_position: number;
    original_index: number;
    features: number[];
    feature_names: string[];
    true_label: number;
    predicted_label: number;
    probability_true_class: number | null;
  } | null;
  counterfactual: CounterfactualCandidate | null;
  best_attempt: CounterfactualCandidate | null;
  limitations: string[];
}
export interface LocalPartialDependenceRequest {
  operation: "partial-dependence";
  algorithm: LocalAutopsyClassifier;
  dataset_name: LocalBinarySyntheticClassificationDataset;
  hyperparameters: Record<string, number>;
  noise: number;
  n_samples: number;
  feature_index: number;
  grid_points: number;
  random_state: 42;
}
export interface PartialDependenceResult {
  feature_index: number;
  feature: string;
  feature_names: string[];
  grid_values: number[];
  pdp_values: number[];
  ice_std: number[];
  ice_curves: number[][];
  score_semantics: "predicted_probability_class_1" | "decision_function";
  test_fraction: number;
  split: string;
  n_train: number;
  n_test: number;
  grid_source: string;
  random_state: number;
  limitations: string[];
}
export interface LocalImbalanceRequest {
  operation: "imbalance";
  algorithm: LocalAutopsyClassifier;
  dataset_name: LocalBinarySyntheticClassificationDataset;
  hyperparameters: Record<string, number>;
  noise: number;
  n_samples: number;
  target_prevalence: number;
  resampling: "none" | "undersample-majority" | "oversample-minority";
  class_weight: "balanced" | null;
  threshold: number;
  cost_false_positive: number;
  cost_false_negative: number;
  random_state: 42;
}
export interface ImbalanceMetrics {
  threshold: number;
  precision: number;
  recall: number;
  f1: number;
  balanced_accuracy: number;
  confusion_matrix: [[number, number], [number, number]];
  cost_total: number;
  cost_per_sample: number;
}
export interface ImbalanceResult {
  target_prevalence: number;
  original_train_prevalence: number;
  adjusted_train_prevalence: number;
  resampling: string;
  class_weight: string | null;
  threshold: number;
  score_semantics: string;
  n_train_original: number;
  n_train_adjusted: number;
  train_class_counts_adjusted: { "0": number; "1": number };
  n_test: number;
  test_prevalence: number;
  test_fraction: number;
  split: string;
  metrics_at_threshold: ImbalanceMetrics;
  threshold_sweep: ImbalanceMetrics[];
  pr_auc_average_precision: number | null;
  roc_auc: number | null;
  cost_matrix: { cost_false_positive: number; cost_false_negative: number; note: string };
  baseline: { description: string; score_semantics: string; metrics: ImbalanceMetrics };
  random_state: number;
  limitations: string[];
}
export interface LocalAnomalyRequest {
  operation: "anomaly";
  dataset_name: LocalSyntheticClassificationDataset;
  noise: number;
  n_samples: number;
  detector: "isolation-forest" | "lof" | "one-class-svm";
  contamination: number;
  n_anomalies: number;
  random_state: 42;
}
export interface AnomalyResult {
  detector: string;
  detector_description: string;
  contamination: number;
  threshold: number;
  score_semantics: string;
  n_train: number;
  n_holdout_normal: number;
  n_planted_anomalies: number;
  precision: number;
  recall: number;
  f1: number;
  roc_auc: number;
  average_precision: number;
  confusion: { tp: number; fp: number; fn: number; tn: number };
  rows: Array<{ index: number; planted_anomaly: boolean; score: number; predicted_anomaly: boolean }>;
  feature_names: string[];
}
export interface LocalActiveLearningRequest {
  operation: "active-learning";
  dataset_name: LocalBinarySyntheticClassificationDataset;
  noise: number;
  n_samples: number;
  initial_labeled: number;
  batch_size: number;
  rounds: number;
  random_state: 42;
}
export interface ActiveLearningCurvePoint {
  round: number;
  labeled_count: number;
  accuracy: number;
}
export interface ActiveLearningResult {
  strategies: string[];
  curves: Record<string, ActiveLearningCurvePoint[]>;
  initial_labeled: number;
  batch_size: number;
  rounds: number;
  n_pool: number;
  n_test: number;
  final_accuracy: Record<string, number>;
  score_semantics: string;
  feature_names: string[];
}
export interface LocalShapleyRequest {
  operation: "shapley";
  algorithm: LocalAutopsyClassifier;
  dataset_name: LocalBinarySyntheticClassificationDataset;
  hyperparameters: Record<string, number>;
  noise: number;
  n_samples: number;
  sample_index: number;
  background_size: number;
  random_state: 42;
}
export interface ShapleyContribution {
  feature: string;
  feature_index: number;
  sample_value: number;
  shapley_value: number;
  direction: string;
}
export interface ShapleyResult {
  method: string;
  method_description: string;
  output_semantics: string;
  base_value: number;
  sample_output: number;
  predicted_class: number;
  actual_class: number;
  sample_index: number;
  correct: boolean;
  contributions: ShapleyContribution[];
  background_size: number;
  n_train: number;
  n_test: number;
  efficiency_residual: number;
  limitations: string[];
  feature_names: string[];
}
export interface LocalMulticlassShapleyRequest {
  operation: "multiclass-shapley";
  algorithm: LocalAutopsyClassifier;
  dataset_name: LocalMulticlassSyntheticClassificationDataset;
  hyperparameters: Record<string, number>;
  noise: number;
  n_samples: number;
  sample_index: number;
  background_size: number;
  random_state: 42;
}
export interface MulticlassShapleyResult {
  method: string;
  method_description: string;
  output_semantics: string;
  classes: number[];
  base_values: number[];
  sample_outputs: number[];
  predicted_class: number;
  actual_class: number;
  sample_index: number;
  correct: boolean;
  per_class_contributions: ShapleyContribution[][];
  background_size: number;
  n_train: number;
  n_test: number;
  efficiency_residuals: number[];
  limitations: string[];
  feature_names: string[];
}
export interface LocalMulticlassPartialDependenceRequest {
  operation: "multiclass-partial-dependence";
  algorithm: LocalAutopsyClassifier;
  dataset_name: LocalMulticlassSyntheticClassificationDataset;
  hyperparameters: Record<string, number>;
  noise: number;
  n_samples: number;
  feature_index: number;
  grid_points: number;
  random_state: 42;
}
export interface MulticlassPartialDependenceClass {
  class_label: number;
  pdp_values: number[];
  ice_std: number[];
  ice_curves: number[][];
}
export interface MulticlassPartialDependenceResult {
  method: string;
  feature_index: number;
  feature: string;
  feature_names: string[];
  grid_values: number[];
  classes: number[];
  per_class: MulticlassPartialDependenceClass[];
  score_semantics: string;
  test_fraction: number;
  split: string;
  n_train: number;
  n_test: number;
  grid_source: string;
  random_state: number;
  limitations: string[];
}
export interface LocalMulticlassCounterfactualRequest {
  operation: "multiclass-counterfactual";
  algorithm: LocalAutopsyClassifier;
  dataset_name: LocalMulticlassSyntheticClassificationDataset;
  hyperparameters: Record<string, number>;
  noise: number;
  n_samples: number;
  immutable_feature_index: number | null;
  random_state: 42;
}
export interface MulticlassCounterfactualResult extends Omit<CounterfactualResult, "sample" | "counterfactual" | "best_attempt"> {
  classes: number[];
  n_classes: number;
  sample: (CounterfactualResult["sample"] & { true_label: number; predicted_label: number }) | null;
  counterfactual: CounterfactualCandidate | null;
  best_attempt: CounterfactualCandidate | null;
}
export interface LocalFittedCalibrationRequest {
  operation: "fitted-calibration";
  algorithm: LocalAutopsyClassifier;
  dataset_name: LocalBinarySyntheticClassificationDataset;
  hyperparameters: Record<string, number>;
  noise: number;
  n_samples: number;
  method: "sigmoid" | "isotonic";
  n_bins: number;
  random_state: 42;
}
export interface FittedCalibrationSide {
  ece: number;
  brier: number;
  log_loss: number;
  accuracy_at_0_5: number;
}
export interface FittedCalibrationBin {
  bin: number;
  lower: number;
  upper: number;
  count: number;
  mean_predicted: number | null;
  empirical_rate: number | null;
}
export interface FittedCalibrationResult {
  method: string;
  method_description: string;
  score_semantics: string;
  n_bins: number;
  n_train: number;
  n_calibration: number;
  n_test: number;
  raw: FittedCalibrationSide;
  fitted: FittedCalibrationSide;
  raw_bins: FittedCalibrationBin[];
  fitted_bins: FittedCalibrationBin[];
  ece_improvement: number;
  brier_improvement: number;
  feature_names: string[];
}
export interface LocalMulticlassTemperatureCalibrationRequest {
  operation: "multiclass-temperature-calibration";
  algorithm: LocalAutopsyClassifier;
  dataset_name: LocalMulticlassSyntheticClassificationDataset;
  hyperparameters: Record<string, number>;
  noise: number;
  n_samples: number;
  n_bins: number;
  random_state: 42;
}
export interface MulticlassCalibrationSide {
  log_loss: number;
  brier: number;
  accuracy: number;
  macro_ovr_ece: number;
  per_class_ece: number[];
}
export interface MulticlassCalibrationBin {
  bin: number;
  lower: number;
  upper: number;
  count: number;
  mean_predicted: number | null;
  empirical_rate: number | null;
}
export interface MulticlassTemperatureCalibrationResult {
  method: string;
  method_description: string;
  score_semantics: string;
  temperature: number;
  calibration_nll_raw: number;
  calibration_nll_fitted: number;
  n_bins: number;
  n_classes: number;
  classes: number[];
  n_train: number;
  n_calibration: number;
  n_test: number;
  raw: MulticlassCalibrationSide;
  fitted: MulticlassCalibrationSide;
  raw_per_class_bins: MulticlassCalibrationBin[][];
  fitted_per_class_bins: MulticlassCalibrationBin[][];
  log_loss_improvement: number;
  brier_improvement: number;
  feature_names: string[];
}
export interface LocalHyperparameterSearchRequest {
  operation: "hyperparameter-search";
  algorithm: LocalAutopsyClassifier;
  dataset_name: LocalSyntheticClassificationDataset;
  hyperparameters: Record<string, number>;
  noise: number;
  n_samples: number;
  param_name: string;
  param_values: number[];
  scoring: "accuracy" | "balanced_accuracy" | "f1_macro";
  random_state: 42;
}
export interface HyperparameterTrial {
  index: number;
  value: number;
  params: Record<string, number>;
  validation_score: number;
}
export interface HyperparameterSearchResult {
  param_name: string;
  param_values: number[];
  scoring: string;
  trials: HyperparameterTrial[];
  best_index: number;
  best_value: number;
  best_params: Record<string, number>;
  best_validation_score: number;
  test_metrics_refit: { accuracy: number; balanced_accuracy: number; f1_macro: number };
  n_train: number;
  n_validation: number;
  n_test: number;
  split: string;
  random_state: number;
  limitations: string[];
}
export interface LocalHyperparameterGridSearchRequest {
  operation: "hyperparameter-grid-search";
  algorithm: LocalAutopsyClassifier;
  dataset_name: LocalSyntheticClassificationDataset;
  hyperparameters: Record<string, number>;
  noise: number;
  n_samples: number;
  param_grid: Record<string, number[]>;
  scoring: "accuracy" | "balanced_accuracy" | "f1_macro";
  random_state: 42;
}
export interface HyperparameterGridTrial {
  index: number;
  params: Record<string, number>;
  validation_score: number;
}
export interface HyperparameterGridResult {
  param_names: string[];
  param_values: Record<string, number[]>;
  scoring: string;
  trials: HyperparameterGridTrial[];
  best_index: number;
  best_params: Record<string, number>;
  best_validation_score: number;
  test_metrics_refit: { accuracy: number; balanced_accuracy: number; f1_macro: number };
  n_train: number;
  n_validation: number;
  n_test: number;
  split: string;
  random_state: number;
  limitations: string[];
}
export interface LocalBiasVarianceRequest {
  operation: "bias-variance";
  algorithm: LocalAutopsyClassifier;
  dataset_name: LocalSyntheticClassificationDataset;
  hyperparameters: Record<string, number>;
  noise: number;
  n_samples: number;
  n_bootstrap: number;
  random_state: 42;
}
export interface BiasVarianceResult {
  positive_class: number;
  n_bootstrap: number;
  trials: { index: number; test_brier: number; train_rows: number }[];
  mean_prediction_brier: number;
  mean_refit_brier: number;
  bias2: number;
  variance: number;
  residual: number;
  bias2_points: number[];
  variance_points: number[];
  mean_prediction: number[];
  n_train: number;
  n_test: number;
  split: string;
  random_state: number;
  limitations: string[];
}
export interface LocalCalibrationRequest {
  operation: "calibration";
  algorithm: LocalAutopsyClassifier;
  dataset_name: LocalBinarySyntheticClassificationDataset;
  hyperparameters: Record<string, number>;
  noise: number;
  n_samples: number;
  n_bins: number;
  random_state: 42;
}
export interface LocalUploadedCalibrationRequest {
  operation: "uploaded-calibration";
  algorithm: LocalAutopsyClassifier;
  hyperparameters: Record<string, number>;
  X: number[][];
  y: number[];
  feature_names: string[];
  class_names: string[];
  source_sha256: string;
  row_ids: string[];
  n_bins: number;
  random_state: 42;
}
export interface LocalUploadedMulticlassTemperatureCalibrationRequest {
  operation: "uploaded-multiclass-temperature-calibration";
  algorithm: LocalAutopsyClassifier;
  hyperparameters: Record<string, number>;
  X: number[][];
  y: number[];
  feature_names: string[];
  class_names: string[];
  source_sha256: string;
  row_ids: string[];
  n_bins: number;
  random_state: 42;
}
export interface LocalUploadedMulticlassShapleyRequest {
  operation: "uploaded-multiclass-shapley";
  algorithm: LocalAutopsyClassifier;
  hyperparameters: Record<string, number>;
  X: number[][];
  y: number[];
  feature_names: string[];
  class_names: string[];
  source_sha256: string;
  row_ids: string[];
  sample_index: number;
  background_size: number;
  random_state: 42;
}
export interface LocalUploadedMulticlassPartialDependenceRequest {
  operation: "uploaded-multiclass-partial-dependence";
  algorithm: LocalAutopsyClassifier;
  hyperparameters: Record<string, number>;
  X: number[][];
  y: number[];
  feature_names: string[];
  class_names: string[];
  source_sha256: string;
  row_ids: string[];
  feature_index: number;
  grid_points: number;
  random_state: 42;
}
export interface LocalUploadedMulticlassCounterfactualRequest {
  operation: "uploaded-multiclass-counterfactual";
  algorithm: LocalAutopsyClassifier;
  hyperparameters: Record<string, number>;
  X: number[][];
  y: number[];
  feature_names: string[];
  class_names: string[];
  source_sha256: string;
  row_ids: string[];
  immutable_feature_index: number | null;
  random_state: 42;
}
export interface LocalCalibrationBin {
  lower: number;
  upper: number;
  count: number;
  mean_confidence: number | null;
  observed_positive_rate: number | null;
}
export interface LocalCalibrationHoldoutScore {
  probability: number;
  is_positive: boolean;
}
export interface LocalCalibrationResult {
  schema_version: 1;
  positive_class: number;
  n_train: number;
  n_test: number;
  test_fraction: number;
  random_state: number;
  n_bins: number;
  brier_score: number;
  log_loss: number;
  bins: LocalCalibrationBin[];
  score_semantics: "raw_model_probabilities_uncalibrated";
  calibrator_fitted: false;
  holdout_scores: LocalCalibrationHoldoutScore[];
  limitations: string[];
}
export interface LocalFairnessRequest {
  operation: "fairness";
  algorithm: LocalAutopsyClassifier;
  dataset_name: LocalBinarySyntheticClassificationDataset;
  hyperparameters: Record<string, number>;
  noise: number;
  n_samples: number;
  group_feature: "feature-1" | "feature-2";
  group_quantile: number;
  random_state: 42;
}
export interface LocalUploadedFairnessRequest {
  operation: "uploaded-fairness";
  algorithm: LocalAutopsyClassifier;
  hyperparameters: Record<string, number>;
  X: number[][];
  y: number[];
  feature_names: string[];
  class_names: string[];
  source_sha256: string;
  row_ids: string[];
  group_feature_index: number;
  group_quantile: number;
  random_state: 42;
}
export interface LocalFairnessHoldoutScore {
  probability: number;
  is_positive: boolean;
  group_code: 0 | 1;
}
export interface LocalFairnessResult {
  schema_version: 1;
  positive_class: number;
  n_train: number;
  n_test: number;
  test_fraction: number;
  random_state: number;
  group_feature_index: number;
  group_feature: string;
  group_quantile: number;
  group_cutoff: number;
  group_labels: [string, string];
  group_train_counts: [number, number];
  holdout_scores: LocalFairnessHoldoutScore[];
  limitations: string[];
}
export interface LocalRobustnessRequest {
  operation: "robustness";
  algorithm: LocalAutopsyClassifier;
  dataset_name: LocalBinarySyntheticClassificationDataset;
  hyperparameters: Record<string, number>;
  noise: number;
  n_samples: number;
  shift_kind: "covariate" | "label";
  shift_feature: "feature-1" | "feature-2";
  shift_value: number;
  positive_prevalence: number;
  random_state: 42;
}
export interface LocalUploadedRobustnessRequest {
  operation: "uploaded-robustness";
  algorithm: LocalAutopsyClassifier;
  hyperparameters: Record<string, number>;
  X: number[][];
  y: number[];
  feature_names: string[];
  class_names: string[];
  source_sha256: string;
  row_ids: string[];
  shift_kind: "covariate" | "label";
  shift_feature_index: number;
  shift_value: number;
  positive_prevalence: number;
  random_state: 42;
}
export interface LocalShiftHoldoutScore {
  probability: number;
  is_positive: boolean;
}
export interface LocalFeatureDistribution {
  feature: string;
  feature_index: number;
  training_quantile_edges: number[];
  baseline_counts: number[];
  shifted_counts: number[];
  psi: number;
  ks_statistic: number;
  wasserstein1: number;
  wasserstein1_over_training_std: number | null;
  pseudocount: number;
}
export interface LocalRobustnessResult {
  schema_version: 1;
  positive_class: number;
  n_train: number;
  n_baseline: number;
  n_shifted: number;
  test_fraction: number;
  random_state: number;
  shift_kind: "covariate" | "label";
  shift_feature_index: number;
  shift_feature: string;
  shift_value: number | null;
  shift_scale: number | null;
  applied_shift: number | null;
  requested_positive_prevalence: number | null;
  baseline_positive_prevalence: number;
  shifted_positive_prevalence: number;
  baseline_scores: LocalShiftHoldoutScore[];
  shifted_scores: LocalShiftHoldoutScore[];
  baseline_row_ids: string[];
  shifted_row_ids: string[];
  feature_distributions: LocalFeatureDistribution[];
  limitations: string[];
}
export interface LocalPipelineRequest {
  operation: "pipeline";
  dataset_kind: "signal" | "null";
  n_samples: number;
  n_features: number;
  scaler: "standard" | "robust" | "minmax";
  select_features: number;
  pca_components: number;
  classifier: "logistic-regression" | "decision-tree" | "random-forest";
  hyperparameters: Record<string, number>;
  leakage: boolean;
  random_state: 42;
}
export interface LocalUploadedPipelineRequest {
  operation: "uploaded-pipeline";
  source_format: "csv" | "tsv" | "txt" | "json";
  X: Array<Array<number | null>>;
  y: number[];
  feature_names: string[];
  target_name: string;
  class_names: string[];
  source_sha256: string;
  row_ids: string[];
  source_row_count: number;
  excluded_row_count: number;
  excluded_blank_target_count: number;
  excluded_invalid_feature_row_count: number;
  missing_feature_cell_count: number;
  scaler: "standard" | "robust" | "minmax";
  select_features: number;
  pca_components: number;
  classifier: "logistic-regression" | "decision-tree" | "random-forest";
  hyperparameters: Record<string, number>;
  random_state: 42;
}
export interface LocalPipelineMetrics {
  accuracy: number;
  balanced_accuracy: number;
  confusion_matrix: number[][];
  scores: LocalShiftHoldoutScore[];
}
export interface LocalPipelineNode {
  id: string;
  label: string;
  status: "measured" | "fit" | "disabled";
  fit_scope: string;
  fit_rows: number;
  input_columns: string[];
  output_columns: string[];
  output_rows: number;
}
export interface LocalPipelineDistribution {
  count: number;
  mean: number;
  std: number;
  edges: number[];
  counts: number[];
}
export interface LocalPipelineResult {
  schema_version: 1;
  config: { dataset_kind: "signal" | "null" | "mapped-csv"; n_samples: number; n_features: number; scaler: "standard" | "robust" | "minmax"; select_features: number; pca_components: number; classifier: "logistic-regression" | "decision-tree" | "random-forest"; hyperparameters: Record<string, number>; leakage: boolean; random_state: number };
  split: { strategy: string; n_train: number; n_test: number; test_fraction: number; random_state: number; train_indices: number[]; test_indices: number[]; train_row_ids?: string[]; test_row_ids?: string[] };
  input_schema: { feature_names: string[]; numeric_features: number[]; categorical_features: number[]; target_name: string; class_names: string[]; class_counts: number[]; missing_cells: number; all_missing_fit_features: string[]; all_missing_fit_value: 0 };
  dataset?: { source_sha256: string; source_format: "csv" | "tsv" | "txt" | "json"; feature_names: string[]; target_name: string; class_names: string[]; source_row_count: number; included_row_count: number; excluded_row_count: number; excluded_blank_target_count: number; excluded_invalid_feature_row_count: number; missing_feature_cell_count: number } | null;
  nodes: LocalPipelineNode[];
  selected_features: string[];
  model_features: string[];
  preprocess_distribution: { feature: string; before: LocalPipelineDistribution; after: LocalPipelineDistribution };
  raw_preview_columns: string[];
  raw_preview: (string | number | null)[][];
  preprocessed_preview_columns: string[];
  preprocessed_preview: number[][];
  final_preview_columns: string[];
  final_preview: number[][];
  train_metrics: LocalPipelineMetrics;
  test_metrics: LocalPipelineMetrics;
  evaluation_version?: "binary-classification-v1" | null;
  holdout_score_order?: [0, 1] | null;
  holdout_positive_class_id?: 1 | null;
  holdout_cases?: Array<{ row_id: string; status: "evaluated"; expected_class: number; predicted_class: number; class_scores: [number, number] }> | null;
  leakage_warning: string | null;
  python_example: string;
  provenance: { engine: string; seed: number; class_order: number[] };
  limitations: string[];
}
export const LOCAL_WORKER_PROTOCOL_VERSION = LOCAL_COMPUTE_PROTOCOL_VERSION;
export type { LocalRuntimeProvenance } from "@confluence/schemas/worker-contract";

interface PendingRun {
  resolve: (result: { result: unknown; provenance: LocalRuntimeProvenance }) => void;
  reject: (error: Error) => void;
  onProgress: (message: string) => void;
  lastSequence: number;
  lastEventType: LocalWorkerEvent["type"] | null;
  cacheKey: string | null;
  runId: string;
  attemptId: string;
  phase: "preparing" | "submitted" | "queued" | "running";
  cancelRequested: boolean;
  onEvent?: (event: ExperimentEvent) => void;
}

export interface LocalExperimentIdentity {
  runId: string;
  attemptId: string;
}

function experimentIdentity(prefix: string): string {
  const random = typeof crypto !== "undefined" && typeof crypto.randomUUID === "function"
    ? crypto.randomUUID()
    : `${Date.now().toString(36)}-${Math.random().toString(36).slice(2, 14)}`;
  return `${prefix}-${random}`;
}

/** Reuses one lazily-created Pyodide worker for the lifetime of the page. */
export class LocalMlWorkerClient {
  private worker: Worker | null = null;
  private nextRequestId = 1;
  private pending = new Map<number, PendingRun>();
  private warmPromise: Promise<void> | null = null;
  private warmResolve: (() => void) | null = null;
  private resultCache = new LocalResultCache<{ result: Record<string, unknown>; provenance: LocalRuntimeProvenance; source_run_id: string }>();

  run(
    request: LocalComputeRequest,
    onProgress: (message: string) => void,
  ): { requestId: number; promise: Promise<{ result: LocalComputeResponse; provenance: LocalRuntimeProvenance }> } {
    const run = this.runRequest(request, onProgress);
    return {
      requestId: run.requestId,
      promise: run.promise as Promise<{ result: LocalComputeResponse; provenance: LocalRuntimeProvenance }>,
    };
  }

  /** Pre-load the pinned Pyodide runtime and scientific packages during idle time so the first local run starts instantly. Best-effort: never rejects. */
  warm(): Promise<void> {
    if (this.warmPromise) return this.warmPromise;
    try {
      const worker = this.getWorker();
      this.warmPromise = new Promise<void>((resolve) => { this.warmResolve = resolve; });
      worker.postMessage({ type: "warm" });
    } catch {
      this.warmPromise = Promise.resolve();
    }
    return this.warmPromise;
  }

  private finishWarm(): void {
    this.warmResolve?.();
    this.warmResolve = null;
  }

  private clearWarm(): void {
    this.finishWarm();
    this.warmPromise = null;
  }

  /** Run a fixed worker command through the shared event protocol. This is the adapter entry point for the common engine contract. */
  runExperiment<T extends Record<string, unknown>>(
    request: unknown,
    onEvent: (event: ExperimentEvent) => void,
    identity?: LocalExperimentIdentity,
  ): { requestId: number; promise: Promise<{ result: T; provenance: LocalRuntimeProvenance }> } {
    const run = this.runRequest(request, () => undefined, onEvent, identity);
    return {
      requestId: run.requestId,
      promise: run.promise as Promise<{ result: T; provenance: LocalRuntimeProvenance }>,
    };
  }

  runUploadedClassification(
    request: LocalUploadedClassificationRequest,
    onProgress: (message: string) => void,
  ): { requestId: number; promise: Promise<{ result: PredictionResponse; provenance: LocalRuntimeProvenance }> } {
    const run = this.runRequest(request, onProgress);
    return {
      requestId: run.requestId,
      promise: run.promise as Promise<{ result: PredictionResponse; provenance: LocalRuntimeProvenance }> ,
    };
  }

  runAutopsy(
    request: LocalAutopsyRequest | LocalUploadedAutopsyRequest,
    onProgress: (message: string) => void,
  ): { requestId: number; promise: Promise<{ result: ModelAutopsyResponse; provenance: LocalRuntimeProvenance }> } {
    const run = this.runRequest(request, onProgress);
    return {
      requestId: run.requestId,
      promise: run.promise as Promise<{ result: ModelAutopsyResponse; provenance: LocalRuntimeProvenance }>,
    };
  }

  runPermutationImportance(
    request: LocalPermutationImportanceRequest | LocalUploadedPermutationImportanceRequest,
    onProgress: (message: string) => void,
  ): { requestId: number; promise: Promise<{ result: PermutationImportanceResponse; provenance: LocalRuntimeProvenance }> } {
    const run = this.runRequest(request, onProgress);
    return {
      requestId: run.requestId,
      promise: run.promise as Promise<{ result: PermutationImportanceResponse; provenance: LocalRuntimeProvenance }>,
    };
  }

  runCounterfactual(
    request: LocalCounterfactualRequest,
    onProgress: (message: string) => void,
  ): { requestId: number; promise: Promise<{ result: CounterfactualResult; provenance: LocalRuntimeProvenance }> } {
    const run = this.runRequest(request, onProgress);
    return {
      requestId: run.requestId,
      promise: run.promise as Promise<{ result: CounterfactualResult; provenance: LocalRuntimeProvenance }>,
    };
  }

  runPartialDependence(
    request: LocalPartialDependenceRequest,
    onProgress: (message: string) => void,
  ): { requestId: number; promise: Promise<{ result: PartialDependenceResult; provenance: LocalRuntimeProvenance }> } {
    const run = this.runRequest(request, onProgress);
    return {
      requestId: run.requestId,
      promise: run.promise as Promise<{ result: PartialDependenceResult; provenance: LocalRuntimeProvenance }>,
    };
  }

  runImbalance(
    request: LocalImbalanceRequest,
    onProgress: (message: string) => void,
  ): { requestId: number; promise: Promise<{ result: ImbalanceResult; provenance: LocalRuntimeProvenance }> } {
    const run = this.runRequest(request, onProgress);
    return {
      requestId: run.requestId,
      promise: run.promise as Promise<{ result: ImbalanceResult; provenance: LocalRuntimeProvenance }>,
    };
  }

  runHyperparameterSearch(
    request: LocalHyperparameterSearchRequest,
    onProgress: (message: string) => void,
  ): { requestId: number; promise: Promise<{ result: HyperparameterSearchResult; provenance: LocalRuntimeProvenance }> } {
    const run = this.runRequest(request, onProgress);
    return {
      requestId: run.requestId,
      promise: run.promise as Promise<{ result: HyperparameterSearchResult; provenance: LocalRuntimeProvenance }>,
    };
  }

  runHyperparameterGridSearch(
    request: LocalHyperparameterGridSearchRequest,
    onProgress: (message: string) => void,
  ): { requestId: number; promise: Promise<{ result: HyperparameterGridResult; provenance: LocalRuntimeProvenance }> } {
    const run = this.runRequest(request, onProgress);
    return {
      requestId: run.requestId,
      promise: run.promise as Promise<{ result: HyperparameterGridResult; provenance: LocalRuntimeProvenance }>,
    };
  }

  runBiasVariance(
    request: LocalBiasVarianceRequest,
    onProgress: (message: string) => void,
  ): { requestId: number; promise: Promise<{ result: BiasVarianceResult; provenance: LocalRuntimeProvenance }> } {
    const run = this.runRequest(request, onProgress);
    return {
      requestId: run.requestId,
      promise: run.promise as Promise<{ result: BiasVarianceResult; provenance: LocalRuntimeProvenance }>,
    };
  }

  runAnomaly(
    request: LocalAnomalyRequest,
    onProgress: (message: string) => void,
  ): { requestId: number; promise: Promise<{ result: AnomalyResult; provenance: LocalRuntimeProvenance }> } {
    const run = this.runRequest(request, onProgress);
    return {
      requestId: run.requestId,
      promise: run.promise as Promise<{ result: AnomalyResult; provenance: LocalRuntimeProvenance }>,
    };
  }

  runActiveLearning(
    request: LocalActiveLearningRequest,
    onProgress: (message: string) => void,
  ): { requestId: number; promise: Promise<{ result: ActiveLearningResult; provenance: LocalRuntimeProvenance }> } {
    const run = this.runRequest(request, onProgress);
    return {
      requestId: run.requestId,
      promise: run.promise as Promise<{ result: ActiveLearningResult; provenance: LocalRuntimeProvenance }>,
    };
  }

  runShapley(
    request: LocalShapleyRequest,
    onProgress: (message: string) => void,
  ): { requestId: number; promise: Promise<{ result: ShapleyResult; provenance: LocalRuntimeProvenance }> } {
    const run = this.runRequest(request, onProgress);
    return {
      requestId: run.requestId,
      promise: run.promise as Promise<{ result: ShapleyResult; provenance: LocalRuntimeProvenance }>,
    };
  }

  runMulticlassShapley(
    request: LocalMulticlassShapleyRequest,
    onProgress: (message: string) => void,
  ): { requestId: number; promise: Promise<{ result: MulticlassShapleyResult; provenance: LocalRuntimeProvenance }> } {
    const run = this.runRequest(request, onProgress);
    return {
      requestId: run.requestId,
      promise: run.promise as Promise<{ result: MulticlassShapleyResult; provenance: LocalRuntimeProvenance }>,
    };
  }

  runMulticlassPartialDependence(
    request: LocalMulticlassPartialDependenceRequest,
    onProgress: (message: string) => void,
  ): { requestId: number; promise: Promise<{ result: MulticlassPartialDependenceResult; provenance: LocalRuntimeProvenance }> } {
    const run = this.runRequest(request, onProgress);
    return {
      requestId: run.requestId,
      promise: run.promise as Promise<{ result: MulticlassPartialDependenceResult; provenance: LocalRuntimeProvenance }>,
    };
  }

  runMulticlassCounterfactual(
    request: LocalMulticlassCounterfactualRequest,
    onProgress: (message: string) => void,
  ): { requestId: number; promise: Promise<{ result: MulticlassCounterfactualResult; provenance: LocalRuntimeProvenance }> } {
    const run = this.runRequest(request, onProgress);
    return {
      requestId: run.requestId,
      promise: run.promise as Promise<{ result: MulticlassCounterfactualResult; provenance: LocalRuntimeProvenance }>,
    };
  }

  runFittedCalibration(
    request: LocalFittedCalibrationRequest,
    onProgress: (message: string) => void,
  ): { requestId: number; promise: Promise<{ result: FittedCalibrationResult; provenance: LocalRuntimeProvenance }> } {
    const run = this.runRequest(request, onProgress);
    return {
      requestId: run.requestId,
      promise: run.promise as Promise<{ result: FittedCalibrationResult; provenance: LocalRuntimeProvenance }>,
    };
  }

  runMulticlassTemperatureCalibration(
    request: LocalMulticlassTemperatureCalibrationRequest,
    onProgress: (message: string) => void,
  ): { requestId: number; promise: Promise<{ result: MulticlassTemperatureCalibrationResult; provenance: LocalRuntimeProvenance }> } {
    const run = this.runRequest(request, onProgress);
    return {
      requestId: run.requestId,
      promise: run.promise as Promise<{ result: MulticlassTemperatureCalibrationResult; provenance: LocalRuntimeProvenance }>,
    };
  }

  runUploadedMulticlassTemperatureCalibration(
    request: LocalUploadedMulticlassTemperatureCalibrationRequest,
    onProgress: (message: string) => void,
  ): { requestId: number; promise: Promise<{ result: MulticlassTemperatureCalibrationResult; provenance: LocalRuntimeProvenance }> } {
    const run = this.runRequest(request, onProgress);
    return {
      requestId: run.requestId,
      promise: run.promise as Promise<{ result: MulticlassTemperatureCalibrationResult; provenance: LocalRuntimeProvenance }>,
    };
  }

  runUploadedMulticlassShapley(
    request: LocalUploadedMulticlassShapleyRequest,
    onProgress: (message: string) => void,
  ): { requestId: number; promise: Promise<{ result: MulticlassShapleyResult; provenance: LocalRuntimeProvenance }> } {
    const run = this.runRequest(request, onProgress);
    return {
      requestId: run.requestId,
      promise: run.promise as Promise<{ result: MulticlassShapleyResult; provenance: LocalRuntimeProvenance }>,
    };
  }

  runUploadedMulticlassPartialDependence(
    request: LocalUploadedMulticlassPartialDependenceRequest,
    onProgress: (message: string) => void,
  ): { requestId: number; promise: Promise<{ result: MulticlassPartialDependenceResult; provenance: LocalRuntimeProvenance }> } {
    const run = this.runRequest(request, onProgress);
    return {
      requestId: run.requestId,
      promise: run.promise as Promise<{ result: MulticlassPartialDependenceResult; provenance: LocalRuntimeProvenance }>,
    };
  }

  runUploadedMulticlassCounterfactual(
    request: LocalUploadedMulticlassCounterfactualRequest,
    onProgress: (message: string) => void,
  ): { requestId: number; promise: Promise<{ result: MulticlassCounterfactualResult; provenance: LocalRuntimeProvenance }> } {
    const run = this.runRequest(request, onProgress);
    return {
      requestId: run.requestId,
      promise: run.promise as Promise<{ result: MulticlassCounterfactualResult; provenance: LocalRuntimeProvenance }>,
    };
  }

  runCalibration(
    request: LocalCalibrationRequest | LocalUploadedCalibrationRequest,
    onProgress: (message: string) => void,
  ): { requestId: number; promise: Promise<{ result: LocalCalibrationResult; provenance: LocalRuntimeProvenance }> } {
    const run = this.runRequest(request, onProgress);
    return {
      requestId: run.requestId,
      promise: run.promise as Promise<{ result: LocalCalibrationResult; provenance: LocalRuntimeProvenance }>,
    };
  }

  runFairness(
    request: LocalFairnessRequest | LocalUploadedFairnessRequest,
    onProgress: (message: string) => void,
  ): { requestId: number; promise: Promise<{ result: LocalFairnessResult; provenance: LocalRuntimeProvenance }> } {
    const run = this.runRequest(request, onProgress);
    return {
      requestId: run.requestId,
      promise: run.promise as Promise<{ result: LocalFairnessResult; provenance: LocalRuntimeProvenance }>,
    };
  }

  runRobustness(
    request: LocalRobustnessRequest | LocalUploadedRobustnessRequest,
    onProgress: (message: string) => void,
  ): { requestId: number; promise: Promise<{ result: LocalRobustnessResult; provenance: LocalRuntimeProvenance }> } {
    const run = this.runRequest(request, onProgress);
    return {
      requestId: run.requestId,
      promise: run.promise as Promise<{ result: LocalRobustnessResult; provenance: LocalRuntimeProvenance }>,
    };
  }

  runPipeline(
    request: LocalPipelineRequest | LocalUploadedPipelineRequest,
    onProgress: (message: string) => void,
  ): { requestId: number; promise: Promise<{ result: LocalPipelineResult; provenance: LocalRuntimeProvenance }> } {
    const run = this.runRequest(request, onProgress);
    return {
      requestId: run.requestId,
      promise: run.promise as Promise<{ result: LocalPipelineResult; provenance: LocalRuntimeProvenance }> ,
    };
  }

  runRegression(
    request: LocalRegressionRequest,
    onProgress: (message: string) => void,
  ): { requestId: number; promise: Promise<{ result: RegressionResponse; provenance: LocalRuntimeProvenance }> } {
    const run = this.runRequest(request, onProgress);
    return {
      requestId: run.requestId,
      promise: run.promise as Promise<{ result: RegressionResponse; provenance: LocalRuntimeProvenance }>,
    };
  }

  runRegressionMetrics(
    request: LocalRegressionMetricsRequest,
    onProgress: (message: string) => void,
  ): { requestId: number; promise: Promise<{ result: RegressionMetricsResponse; provenance: LocalRuntimeProvenance }> } {
    const run = this.runRequest(request, onProgress);
    return {
      requestId: run.requestId,
      promise: run.promise as Promise<{ result: RegressionMetricsResponse; provenance: LocalRuntimeProvenance }>,
    };
  }

  runRegressionLearningCurve(
    request: LocalRegressionLearningCurveRequest,
    onProgress: (message: string) => void,
  ): { requestId: number; promise: Promise<{ result: LocalLearningCurveResponse; provenance: LocalRuntimeProvenance }> } {
    const run = this.runRequest(request, onProgress);
    return { requestId: run.requestId, promise: run.promise as Promise<{ result: LocalLearningCurveResponse; provenance: LocalRuntimeProvenance }> };
  }

  runRegressionCrossValidation(
    request: LocalRegressionCrossValidationRequest,
    onProgress: (message: string) => void,
  ): { requestId: number; promise: Promise<{ result: LocalRegressionCrossValidationResponse; provenance: LocalRuntimeProvenance }> } {
    const run = this.runRequest(request, onProgress);
    return { requestId: run.requestId, promise: run.promise as Promise<{ result: LocalRegressionCrossValidationResponse; provenance: LocalRuntimeProvenance }> };
  }

  runClassificationMetrics(
    request: LocalClassificationMetricsRequest,
    onProgress: (message: string) => void,
  ): { requestId: number; promise: Promise<{ result: ClassificationMetrics; provenance: LocalRuntimeProvenance }> } {
    const run = this.runRequest(request, onProgress);
    return {
      requestId: run.requestId,
      promise: run.promise as Promise<{ result: ClassificationMetrics; provenance: LocalRuntimeProvenance }> ,
    };
  }

  runClassificationLearningCurve(
    request: LocalClassificationLearningCurveRequest,
    onProgress: (message: string) => void,
  ): { requestId: number; promise: Promise<{ result: LocalLearningCurveResponse; provenance: LocalRuntimeProvenance }> } {
    const run = this.runRequest(request, onProgress);
    return { requestId: run.requestId, promise: run.promise as Promise<{ result: LocalLearningCurveResponse; provenance: LocalRuntimeProvenance }> };
  }

  runClassificationCrossValidation(
    request: LocalClassificationCrossValidationRequest,
    onProgress: (message: string) => void,
  ): { requestId: number; promise: Promise<{ result: ClassificationCrossValidationResponse; provenance: LocalRuntimeProvenance }> } {
    const run = this.runRequest(request, onProgress);
    return { requestId: run.requestId, promise: run.promise as Promise<{ result: ClassificationCrossValidationResponse; provenance: LocalRuntimeProvenance }> };
  }

  runClassificationCoefficients(
    request: LocalClassificationCoefficientsRequest,
    onProgress: (message: string) => void,
  ): { requestId: number; promise: Promise<{ result: CoefficientResponse; provenance: LocalRuntimeProvenance }> } {
    const run = this.runRequest(request, onProgress);
    return { requestId: run.requestId, promise: run.promise as Promise<{ result: CoefficientResponse; provenance: LocalRuntimeProvenance }> };
  }

  runDimReduction(
    request: LocalDimReductionRequest,
    onProgress: (message: string) => void,
  ): { requestId: number; promise: Promise<{ result: DimReductionResponse; provenance: LocalRuntimeProvenance }> } {
    const run = this.runRequest(request, onProgress);
    return {
      requestId: run.requestId,
      promise: run.promise as Promise<{ result: DimReductionResponse; provenance: LocalRuntimeProvenance }> ,
    };
  }

  private runRequest(
    request: unknown,
    onProgress: (message: string) => void,
    onEvent?: (event: ExperimentEvent) => void,
    identity?: LocalExperimentIdentity,
  ): { requestId: number; promise: Promise<{ result: unknown; provenance: LocalRuntimeProvenance }> } {
    const requestId = this.nextRequestId++;
    const runId = identity?.runId ?? experimentIdentity("run");
    const attemptId = identity?.attemptId ?? experimentIdentity("attempt");
    if (!/^[A-Za-z0-9._:-]{1,96}$/.test(runId) || !/^[A-Za-z0-9._:-]{1,96}$/.test(attemptId)) {
      throw new TypeError("Local experiment identifiers must be 1–96 safe ASCII characters.");
    }
    let rejectRun!: (error: Error) => void;
    const promise = new Promise<{
      result: unknown;
      provenance: LocalRuntimeProvenance;
    }>((resolve, reject) => {
      rejectRun = reject;
      this.pending.set(requestId, {
        resolve, reject, onProgress, lastSequence: 0, lastEventType: null,
        cacheKey: null, runId, attemptId, phase: "preparing", cancelRequested: false, onEvent,
      });
    });

    void (async () => {
      try {
        const cacheKey = await localResultCacheKey(request, LOCAL_RESULT_CACHE_SCOPE);
        const pending = this.pending.get(requestId);
        if (!pending) return;
        pending.cacheKey = cacheKey;
        const cached = cacheKey ? this.resultCache.get(cacheKey) : null;
        if (cached && cached.result.cache_hit === false) {
          const replayResult = { ...cached.result, cache_hit: true };
          const replayRuntimeProvenance = { ...cached.provenance, cache_hit: true };
          onProgress("Reused an exact-request result cached in this tab. No new worker computation was started.");
          const replayProvenance: ReplayRuntimeProvenance = {
            engine: "ReplayEngine",
            source_engine: "Pyodide Web Worker",
            source_run_id: cached.source_run_id,
            replayed_at: new Date().toISOString(),
            source_provenance: { ...cached.provenance, cache_hit: false },
          };
          const replay = parseExperimentEvent({
            schema_version: 1,
            protocol_version: LOCAL_COMPUTE_PROTOCOL_VERSION,
            run_id: runId,
            attempt_id: attemptId,
            request_id: requestId,
            sequence: 1,
            timestamp: replayProvenance.replayed_at,
            source: "ReplayEngine",
            type: "result",
            result: replayResult,
            provenance: replayProvenance,
          });
          if (!replay || replay.type !== "result") {
            this.pending.delete(requestId);
            rejectRun(new Error("The cached local result did not satisfy the replay event contract."));
            return;
          }
          pending.onEvent?.(replay);
          pending.resolve({ result: replayResult, provenance: replayRuntimeProvenance });
          this.pending.delete(requestId);
          return;
        }

        onProgress("Checking browser worker and WebAssembly support…");
        const probe = await probeLocalRuntime();
        if (!this.pending.has(requestId)) return;
        onProgress(`Local worker ready; the fixed startup canary took ${probe.elapsedMs} ms (not a performance benchmark). Checking browser-managed runtime caching…`);
        const offlineCacheReady = await prepareRuntimeAssetCache();
        if (!this.pending.has(requestId)) return;
        onProgress(offlineCacheReady
          ? "Browser-managed runtime cache is ready; cached assets may support offline startup after the full runtime has been fetched."
          : "Browser-managed runtime cache is unavailable; local computation may need network access to fetch pinned runtime assets.");
        this.getWorker().postMessage({
          protocol_version: LOCAL_WORKER_PROTOCOL_VERSION,
          type: "run",
          request_id: requestId,
          run_id: runId,
          attempt_id: attemptId,
          sequence: 0,
          request,
        });
        const submitted = this.pending.get(requestId);
        if (submitted) submitted.phase = "submitted";
      } catch (error) {
        if (!this.pending.has(requestId)) return;
        this.pending.delete(requestId);
        rejectRun(error instanceof Error ? error : new Error(String(error)));
      }
    })();
    return { requestId, promise };
  }

  cancel(requestId: number): void {
    const pending = this.pending.get(requestId);
    if (!pending) return;

    pending.cancelRequested = true;
    pending.onProgress("Cancellation requested; stopping the local worker safely.");
    if (pending.phase === "preparing") {
      this.pending.delete(requestId);
      pending.reject(new DOMException("Local computation canceled", "AbortError"));
      return;
    }

    this.worker?.postMessage({
      protocol_version: LOCAL_WORKER_PROTOCOL_VERSION,
      type: "cancel",
      request_id: requestId,
      run_id: pending.runId,
      attempt_id: pending.attemptId,
      sequence: 0,
    });

    if (pending.phase === "submitted" || pending.phase === "queued") return;

    // Synchronous sklearn work cannot process cancellation mid-call. Hard
    // cancellation is still the only safe boundary once this attempt starts.
    this.worker?.terminate();
    this.worker = null;
    this.clearWarm();
    this.pending.delete(requestId);
    pending.reject(new DOMException("Local computation canceled", "AbortError"));
    for (const [otherId, other] of this.pending) {
      this.pending.delete(otherId);
      other.reject(new DOMException("Local worker stopped", "AbortError"));
    }
  }

  dispose(): void {
    this.worker?.terminate();
    this.worker = null;
    this.clearWarm();
    for (const pending of this.pending.values()) {
      pending.reject(new DOMException("Local worker disposed", "AbortError"));
    }
    this.pending.clear();
    this.resultCache.clear();
  }

  private getWorker(): Worker {
    if (!this.worker) {
      const worker = new Worker("/workers/ml-core.worker.js", { name: "confluence-ml-core" });
      worker.onmessage = (event: MessageEvent<unknown>) => {
        const rawMessage = event.data;
        if (typeof rawMessage !== "object" || rawMessage === null || Array.isArray(rawMessage)) return;
        if ((rawMessage as { type?: unknown }).type === "warm-result") {
          this.finishWarm();
          return;
        }
        const requestId = (rawMessage as { request_id?: unknown }).request_id;
        if (!Number.isInteger(requestId)) return;
        const pending = this.pending.get(requestId as number);
        if (!pending) return;

        const message: LocalWorkerEvent | null = parseLocalWorkerEvent(rawMessage);
        if (!message) {
          this.failProtocol(new Error("The local worker sent a malformed event or provenance record."));
          return;
        }
        if (message.run_id !== pending.runId || message.attempt_id !== pending.attemptId) {
          this.failProtocol(new Error("The local worker event does not match the active run attempt."));
          return;
        }
        if (!Number.isInteger(message.sequence) || message.sequence <= pending.lastSequence) return;
        if (message.sequence !== pending.lastSequence + 1) {
          this.failProtocol(new Error("The local worker event sequence contains a gap."));
          return;
        }
        if (!isValidExperimentEventTransition(pending.lastEventType, message.type, message.source)) {
          this.failProtocol(new Error(`The local worker sent an invalid ${pending.lastEventType ?? "initial"} → ${message.type} transition.`));
          return;
        }
        pending.lastSequence = message.sequence;
        pending.lastEventType = message.type;
        pending.onEvent?.(message);

        if (message.type === "queued") {
          pending.phase = "queued";
          pending.onProgress(message.message);
        } else if (message.type === "started") {
          pending.phase = "running";
          pending.onProgress("Local experiment started in the Pyodide worker.");
        } else if (message.type === "cancel_requested") {
          pending.onProgress("Cancellation requested; stopping the local worker safely.");
        } else if (message.type === "progress") {
          pending.onProgress(message.message);
        } else if (message.type === "result") {
          if (pending.cancelRequested) {
            this.pending.delete(message.request_id);
            pending.reject(new DOMException("Local computation canceled", "AbortError"));
            return;
          }
          if (pending.cacheKey && message.result.cache_hit === false) {
            this.resultCache.set(pending.cacheKey, { result: message.result, provenance: message.provenance, source_run_id: message.run_id });
          }
          this.pending.delete(message.request_id);
          pending.resolve({ result: message.result, provenance: message.provenance });
        } else if (message.type === "error") {
          this.pending.delete(message.request_id);
          pending.reject(pending.cancelRequested
            ? new DOMException("Local computation canceled", "AbortError")
            : new Error(message.message));
        } else if (message.type === "canceled") {
          this.pending.delete(message.request_id);
          pending.reject(new DOMException("Local computation canceled", "AbortError"));
        } else {
          this.failProtocol(new Error("The local worker sent an unknown event type."));
        }
      };
      worker.onerror = (event) => {
        const error = new Error(event.message || "The local compute worker failed.");
        for (const pending of this.pending.values()) pending.reject(error);
        this.pending.clear();
        worker.terminate();
        this.worker = null;
        this.clearWarm();
      };
      worker.onmessageerror = () => {
        this.failProtocol(new Error("The local compute worker returned an unreadable structured-clone message."));
      };
      this.worker = worker;
    }
    return this.worker;
  }

  private failProtocol(error: Error): void {
    for (const pending of this.pending.values()) pending.reject(error);
    this.pending.clear();
    this.worker?.terminate();
    this.worker = null;
  }
}
