import type { ClusteringResponse, ModelAutopsyRequest, ModelAutopsyResponse, PermutationImportanceResponse, PredictionResponse, RegressionResponse } from "@/lib/api/client";

export interface LocalLogisticRequest {
  algorithm: "logistic-regression";
  dataset_name: "blobs";
  hyperparameters: { C?: number };
  noise: number;
  n_samples: number;
  resolution: number;
}

export interface LocalKMeansRequest {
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

export interface LocalRegressionRequest {
  operation: "regression";
  algorithm: "linear-regression" | "ridge" | "lasso" | "elastic-net" | "svr-linear" | "svr-rbf" | "svr-poly" | "decision-tree-regressor";
  dataset_name: "sine";
  hyperparameters: { alpha?: number; l1_ratio?: number; C?: number; degree?: number; max_depth?: number };
  noise: number;
  n_samples: number;
  resolution: number;
}

export type LocalComputeRequest = LocalLogisticRequest | LocalGaussianNBRequest | LocalDecisionTreeRequest | LocalKNNRequest | LocalRandomForestRequest | LocalKMeansRequest;
export interface LocalUploadedClassificationRequest {
  operation: "uploaded-classification";
  algorithm: "logistic-regression" | "gaussian-nb" | "decision-tree" | "knn" | "random-forest";
  hyperparameters: Record<string, number>;
  X: number[][];
  y: number[];
  class_names: string[];
  resolution: number;
}
export type LocalComputeResponse = PredictionResponse | ClusteringResponse | RegressionResponse;
export type LocalAutopsyRequest = ModelAutopsyRequest & { operation: "autopsy" };
export interface LocalPermutationImportanceRequest {
  operation: "permutation";
  algorithm: "logistic-regression" | "gaussian-nb" | "decision-tree" | "knn" | "random-forest";
  dataset_name: "blobs";
  hyperparameters: Record<string, number>;
  noise: number;
  n_samples: number;
  scoring: "accuracy" | "balanced_accuracy" | "f1_macro";
  n_repeats: number;
  random_state: 42;
}
export interface LocalCalibrationRequest {
  operation: "calibration";
  algorithm: "logistic-regression" | "gaussian-nb" | "decision-tree" | "knn" | "random-forest";
  dataset_name: "blobs";
  hyperparameters: Record<string, number>;
  noise: number;
  n_samples: number;
  n_bins: number;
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
  algorithm: "logistic-regression" | "gaussian-nb" | "decision-tree" | "knn" | "random-forest";
  dataset_name: "blobs";
  hyperparameters: Record<string, number>;
  noise: number;
  n_samples: number;
  group_feature: "feature-1" | "feature-2";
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
  algorithm: "logistic-regression" | "gaussian-nb" | "decision-tree" | "knn" | "random-forest";
  dataset_name: "blobs";
  hyperparameters: Record<string, number>;
  noise: number;
  n_samples: number;
  shift_kind: "covariate" | "label";
  shift_feature: "feature-1" | "feature-2";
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
  requested_positive_prevalence: number | null;
  baseline_positive_prevalence: number;
  shifted_positive_prevalence: number;
  baseline_scores: LocalShiftHoldoutScore[];
  shifted_scores: LocalShiftHoldoutScore[];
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
  config: Omit<LocalPipelineRequest, "operation" | "random_state"> & { random_state: number };
  split: { strategy: string; n_train: number; n_test: number; test_fraction: number; random_state: number; train_indices: number[]; test_indices: number[] };
  input_schema: { feature_names: string[]; numeric_features: number[]; categorical_features: number[]; target_name: string; class_counts: number[]; missing_cells: number };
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
  leakage_warning: string | null;
  python_example: string;
  provenance: { engine: string; seed: number; class_order: number[] };
  limitations: string[];
}
export const LOCAL_WORKER_PROTOCOL_VERSION = 1;

export interface LocalRuntimeProvenance {
  engine: "Pyodide Web Worker";
  pyodide_version: string;
  python_version: string;
  scikit_learn_version: string;
  scikit_image_version: string | null;
  numpy_version: string;
  seed: number;
  ml_core_sha256: string;
}

type WorkerMessage =
  | { protocol_version: number; sequence: number; type: "progress"; request_id: number; message: string }
  | {
      protocol_version: number;
      sequence: number;
      type: "result";
      request_id: number;
      result: unknown;
      provenance: LocalRuntimeProvenance;
    }
  | { protocol_version: number; sequence: number; type: "error"; request_id: number; message: string }
  | { protocol_version: number; sequence: number; type: "canceled"; request_id: number };

interface PendingRun {
  resolve: (result: { result: unknown; provenance: LocalRuntimeProvenance }) => void;
  reject: (error: Error) => void;
  onProgress: (message: string) => void;
  lastSequence: number;
}

/** Reuses one lazily-created Pyodide worker for the lifetime of the page. */
export class LocalMlWorkerClient {
  private worker: Worker | null = null;
  private nextRequestId = 1;
  private pending = new Map<number, PendingRun>();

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
    request: LocalAutopsyRequest,
    onProgress: (message: string) => void,
  ): { requestId: number; promise: Promise<{ result: ModelAutopsyResponse; provenance: LocalRuntimeProvenance }> } {
    const run = this.runRequest(request, onProgress);
    return {
      requestId: run.requestId,
      promise: run.promise as Promise<{ result: ModelAutopsyResponse; provenance: LocalRuntimeProvenance }>,
    };
  }

  runPermutationImportance(
    request: LocalPermutationImportanceRequest,
    onProgress: (message: string) => void,
  ): { requestId: number; promise: Promise<{ result: PermutationImportanceResponse; provenance: LocalRuntimeProvenance }> } {
    const run = this.runRequest(request, onProgress);
    return {
      requestId: run.requestId,
      promise: run.promise as Promise<{ result: PermutationImportanceResponse; provenance: LocalRuntimeProvenance }>,
    };
  }

  runCalibration(
    request: LocalCalibrationRequest,
    onProgress: (message: string) => void,
  ): { requestId: number; promise: Promise<{ result: LocalCalibrationResult; provenance: LocalRuntimeProvenance }> } {
    const run = this.runRequest(request, onProgress);
    return {
      requestId: run.requestId,
      promise: run.promise as Promise<{ result: LocalCalibrationResult; provenance: LocalRuntimeProvenance }>,
    };
  }

  runFairness(
    request: LocalFairnessRequest,
    onProgress: (message: string) => void,
  ): { requestId: number; promise: Promise<{ result: LocalFairnessResult; provenance: LocalRuntimeProvenance }> } {
    const run = this.runRequest(request, onProgress);
    return {
      requestId: run.requestId,
      promise: run.promise as Promise<{ result: LocalFairnessResult; provenance: LocalRuntimeProvenance }>,
    };
  }

  runRobustness(
    request: LocalRobustnessRequest,
    onProgress: (message: string) => void,
  ): { requestId: number; promise: Promise<{ result: LocalRobustnessResult; provenance: LocalRuntimeProvenance }> } {
    const run = this.runRequest(request, onProgress);
    return {
      requestId: run.requestId,
      promise: run.promise as Promise<{ result: LocalRobustnessResult; provenance: LocalRuntimeProvenance }>,
    };
  }

  runPipeline(
    request: LocalPipelineRequest,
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

  private runRequest(
    request: unknown,
    onProgress: (message: string) => void,
  ): { requestId: number; promise: Promise<{ result: unknown; provenance: LocalRuntimeProvenance }> } {
    const requestId = this.nextRequestId++;
    let rejectRun!: (error: Error) => void;
    const promise = new Promise<{
      result: unknown;
      provenance: LocalRuntimeProvenance;
    }>((resolve, reject) => {
      rejectRun = reject;
      this.pending.set(requestId, { resolve, reject, onProgress, lastSequence: 0 });
    });

    try {
      this.getWorker().postMessage({
        protocol_version: LOCAL_WORKER_PROTOCOL_VERSION,
        type: "run",
        request_id: requestId,
        sequence: 0,
        request,
      });
    } catch (error) {
      this.pending.delete(requestId);
      rejectRun(error instanceof Error ? error : new Error(String(error)));
    }
    return { requestId, promise };
  }

  cancel(requestId: number): void {
    const pending = this.pending.get(requestId);
    if (!pending) return;

    // A synchronous sklearn fit cannot process a cancel message mid-call.
    // Terminating the worker is the supported hard-cancel boundary.
    this.worker?.postMessage({
      protocol_version: LOCAL_WORKER_PROTOCOL_VERSION,
      type: "cancel",
      request_id: requestId,
      sequence: 0,
    });
    this.worker?.terminate();
    this.worker = null;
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
    for (const pending of this.pending.values()) {
      pending.reject(new DOMException("Local worker disposed", "AbortError"));
    }
    this.pending.clear();
  }

  private getWorker(): Worker {
    if (!this.worker) {
      const worker = new Worker("/workers/ml-core.worker.js", { name: "confluence-ml-core" });
      worker.onmessage = (event: MessageEvent<WorkerMessage>) => {
        const message = event.data;
        if (!message || !Number.isInteger(message.request_id)) return;
        const pending = this.pending.get(message.request_id);
        if (!pending) return;

        if (message.protocol_version !== LOCAL_WORKER_PROTOCOL_VERSION) {
          this.failProtocol(new Error(`Unsupported local worker protocol version: ${String(message.protocol_version)}.`));
          return;
        }
        if (!Number.isInteger(message.sequence) || message.sequence <= pending.lastSequence) return;
        if (message.sequence !== pending.lastSequence + 1) {
          this.failProtocol(new Error("The local worker event sequence contains a gap."));
          return;
        }
        pending.lastSequence = message.sequence;

        if (message.type === "progress") {
          pending.onProgress(message.message);
        } else if (message.type === "result") {
          this.pending.delete(message.request_id);
          pending.resolve({ result: message.result, provenance: message.provenance });
        } else if (message.type === "error") {
          this.pending.delete(message.request_id);
          pending.reject(new Error(message.message));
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
