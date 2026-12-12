
import { LOCAL_CLASSIFIER_ALGORITHMS, localClassifierBudget as getLocalClassifierBudget, localClassifierParameterError, localClassifierParameterKeys } from "../../compute-core/src/local-classifier-capabilities.ts";
import { isLocalBuiltinClassificationDataset, isLocalDimReductionDataset, isLocalSyntheticClassificationDataset, localBuiltin2dDatasetCapability, localBuiltinClassificationCapability, localSyntheticClassificationClassCount, localSyntheticClassificationMinimumRows, supportsLocalLdaDataset, type LocalBuiltinClassificationDataset, type LocalDimReductionDataset, type LocalSyntheticClassificationDataset } from "../../compute-core/src/local-dataset-capabilities.ts";
import { validateGuestLabRunArtifact, type GuestLabArtifactModule } from "../../compute-core/src/lab-artifact-contract.ts";
import type { RunArtifactEnvelope } from "../../schemas/src/run-artifact-envelope.ts";
import { clearCsvHandoff } from "../../datasets-core/src/csv-handoff.ts";
import { actionableGuestStorageError, actionableGuestTransactionError } from "./storage-errors.ts";

export const GUEST_RUN_SCHEMA_VERSION = 1;
export const GUEST_RUN_DRAFT_SCHEMA_VERSION = 2;
/** Config identity for the classical local run workspace. Keep aligned with the module registry. */
export const GUEST_RUN_CONFIG_MODULE_ID = "classical-ml-workspace";
export const GUEST_RUN_CONFIG_SCHEMA_VERSION = 1;
export const GUEST_RUN_LIMIT = 25;
export const GUEST_DRAFT_LIMIT = 25;
export const GUEST_RUN_BYTES_LIMIT = 2 * 1024 * 1024;
export const GUEST_WORKSPACE_BYTES_LIMIT = 10 * 1024 * 1024;
export const GUEST_SYNC_OUTBOX_BYTES_LIMIT = 32 * 1024;
export const GUEST_LAB_ARTIFACT_LIMIT = 25;
export const GUEST_LAB_ARTIFACT_BYTES_LIMIT = GUEST_RUN_BYTES_LIMIT;
export const GUEST_UPLOADED_CLASSIFIERS = LOCAL_CLASSIFIER_ALGORITHMS;
type GuestUploadedClassifier = typeof GUEST_UPLOADED_CLASSIFIERS[number];
const GUEST_SYNTHETIC_CLASSIFIERS = GUEST_UPLOADED_CLASSIFIERS;

const DB_NAME = "confluence-guest-workspace";
const STORE_NAME = "runs";
const ANNOTATION_STORE_NAME = "annotations";
const WORKSPACE_STORE_NAME = "workspace";
const PROJECT_STORE_NAME = "projects";
const LINEAGE_STORE_NAME = "lineage";
const DRAFT_STORE_NAME = "drafts";
const SYNC_OUTBOX_STORE_NAME = "sync_outbox";
const EXPERIMENT_STORE_NAME = "experiments";
const LAB_ARTIFACT_STORE_NAME = "lab_artifacts";
const DB_VERSION = 9;
export const DEFAULT_GUEST_PROJECT_ID = "default";
export const DEFAULT_GUEST_PROJECT_NAME = "My experiments";

export interface GuestClassificationRunConfig {
  family: "classification";
  algorithm: GuestUploadedClassifier;
  dataset_name: LocalSyntheticClassificationDataset | LocalBuiltinClassificationDataset;
  hyperparameters: { C?: number; var_smoothing?: number; max_depth?: number; n_neighbors?: number; n_estimators?: number; degree?: number; reg_param?: number; length_scale?: number; alpha?: number; hidden_layer_sizes?: number };
  noise: number;
  n_samples: number;
  resolution: number;
  seed: number;
}

export interface GuestUploadedClassificationRunConfig {
  family: "classification";
  algorithm: GuestUploadedClassifier;
  dataset_name: "uploaded-csv";
  hyperparameters: GuestClassificationRunConfig["hyperparameters"] & { degree?: number; reg_param?: number; length_scale?: number; alpha?: number; hidden_layer_sizes?: number };
  noise: 0;
  n_samples: number;
  resolution: number;
  seed: 42;
  source_sha256: string;
  feature_names: string[];
  target_name: string;
  class_names: string[];
  source_row_count: number;
  excluded_row_count: number;
}

export interface GuestCustomPointsClassificationRunConfig {
  family: "classification";
  algorithm: GuestUploadedClassifier;
  dataset_name: "custom-points";
  hyperparameters: GuestClassificationRunConfig["hyperparameters"];
  noise: 0;
  n_samples: number;
  resolution: number;
  seed: 42;
  source_X: number[][];
  source_y: number[];
  feature_names: ["Feature 1", "Feature 2"];
  class_names: ["Blue class", "Red class"];
}

export interface GuestRegressionRunConfig {
  family: "regression";
  algorithm: "linear-regression" | "ridge" | "lasso" | "elastic-net" | "svr-linear" | "svr-rbf" | "svr-poly" | "decision-tree-regressor" | "knn-regressor" | "random-forest-regressor" | "gradient-boosting-regressor" | "gaussian-process-regressor" | "mlp-regressor";
  dataset_name: "sine" | "diabetes" | "diabetes-full";
  hyperparameters: { alpha?: number; l1_ratio?: number; C?: number; degree?: number; max_depth?: number; n_neighbors?: number; n_estimators?: number; hidden_layer_sizes?: number };
  noise: number;
  n_samples: number;
  resolution: number;
  seed: number;
}

export interface GuestDimReductionRunConfig {
  family: "dim-reduction";
  algorithm: "pca" | "tsne" | "umap" | "isomap" | "lda";
  dataset_name: LocalDimReductionDataset;
  hyperparameters: { perplexity?: number; n_neighbors?: number };
  n_components: 2;
  noise: number;
  n_samples: number;
  resolution: number;
  seed: 42;
}

export interface GuestClusteringRunConfig {
  family: "clustering";
  algorithm: "kmeans" | "dbscan" | "agglomerative" | "gmm" | "spectral";
  dataset_name: LocalDimReductionDataset;
  hyperparameters: { n_clusters?: number; eps?: number; min_samples?: number };
  noise: number;
  n_samples: number;
  resolution: number;
  seed: 42;
}

export type GuestRunConfig = GuestClassificationRunConfig | GuestUploadedClassificationRunConfig | GuestCustomPointsClassificationRunConfig | GuestRegressionRunConfig | GuestDimReductionRunConfig | GuestClusteringRunConfig;

export interface GuestCsvSourceData {
  X: number[][];
  y: number[];
  row_ids: string[];
}

interface GuestRunResultBase {
  grid: number[][];
  algorithm: string;
  cache_hit: boolean;
  points: { X: number[][]; y: number[] };
  grid_bounds: { x_min: number; x_max: number; y_min: number; y_max: number };
  viz_metadata?: {
    original_features: number;
    displayed_dimensions: number;
    scaled: boolean;
    pca_applied: boolean;
    explained_variance_ratio: number[] | null;
    total_variance_explained: number | null;
    feature_names?: string[];
    class_names?: string[];
  } | null;
}

export interface GuestClassificationRunResult extends GuestRunResultBase {
  contour_lines: number[][][];
}

export interface GuestRegressionRunResult extends GuestRunResultBase {
  uncertainty_grid?: number[][] | null;
}

export interface GuestDimReductionRunResult {
  embedding: number[][];
  algorithm: string;
  cache_hit: boolean;
  points: { X: number[][]; y: number[] };
  info: Record<string, unknown>;
}

export interface GuestClusteringRunResult {
  label_grid: number[][];
  algorithm: GuestClusteringRunConfig["algorithm"];
  cache_hit: boolean;
  points: { X: number[][]; y: number[] };
  metrics: {
    grid_assignment: "estimator predict()" | "5-nearest-neighbor surrogate; DBSCAN noise is treated as a label" | "5-nearest-neighbor surrogate for a model without predict()";
    sample_cluster_labels: number[];
    silhouette?: number;
    davies_bouldin?: number;
    calinski_harabasz?: number;
    inertia?: number;
  };
  grid_bounds: { x_min: number; x_max: number; y_min: number; y_max: number };
  viz_metadata: {
    original_features: 2;
    displayed_dimensions: 2;
    scaled: boolean;
    pca_applied: false;
    explained_variance_ratio: null;
    total_variance_explained: null;
    class_names?: string[];
  };
}

export type GuestRunResult = GuestClassificationRunResult | GuestRegressionRunResult | GuestDimReductionRunResult | GuestClusteringRunResult;

export interface GuestRunProvenance {
  engine: "Pyodide Web Worker";
  pyodide_version: string;
  python_version: string;
  scikit_learn_version: string;
  scikit_image_version: string | null;
  numpy_version: string;
  seed: number;
  ml_core_sha256: string;
  /** Measured worker wall time; includes cold runtime/package loading when applicable. */
  worker_elapsed_ms?: number;
  cache_hit?: boolean;
}

interface GuestRunSnapshotBase {
  schema_version: typeof GUEST_RUN_SCHEMA_VERSION;
  id: string;
  created_at: string;
  title: string;
  provenance: GuestRunProvenance;
  source_data?: GuestCsvSourceData;
  byte_length: number;
}

export type GuestRunSnapshot = GuestRunSnapshotBase & (
  | { config: GuestClassificationRunConfig; result: GuestClassificationRunResult }
  | { config: GuestUploadedClassificationRunConfig; result: GuestClassificationRunResult }
  | { config: GuestCustomPointsClassificationRunConfig; result: GuestClassificationRunResult }
  | { config: GuestRegressionRunConfig; result: GuestRegressionRunResult }
  | { config: GuestDimReductionRunConfig; result: GuestDimReductionRunResult }
  | { config: GuestClusteringRunConfig; result: GuestClusteringRunResult }
);

export interface GuestRunAnnotation {
  schema_version: 1;
  run_id: string;
  notes: string;
  tags: string[];
  project_id: string;
  experiment_id?: string;
  updated_at: string;
}

/** Mutable experiment metadata stays separate from immutable scientific snapshots. */
export interface GuestExperiment {
  schema_version: 1;
  id: string;
  project_id: string;
  module_id: typeof GUEST_RUN_CONFIG_MODULE_ID;
  title: string;
  notes: string;
  tags: string[];
  baseline_run_id: string | null;
  parent_experiment_id: string | null;
  created_at: string;
  updated_at: string;
  /** Last server revision confirmed; preserve it on edits for optimistic updates. */
  cloud_revision?: number;
  /** Local updated_at acknowledged by cloud_revision; a mismatch means local metadata has pending edits. */
  cloud_synced_updated_at?: string;
}

/** Bounded metadata returned by the optional account workspace sync API. It never includes run payloads. */
export interface RemoteGuestExperiment {
  schema_version: 1;
  id: string;
  project_id: string;
  module_id: typeof GUEST_RUN_CONFIG_MODULE_ID;
  title: string;
  notes: string;
  tags: string[];
  baseline_run_id: string | null;
  parent_experiment_id: string | null;
  created_at: string;
  updated_at: string;
  revision: number;
}

export interface GuestExperimentImportResult {
  status: "imported" | "updated" | "unchanged";
  experiment: GuestExperiment;
}

export interface GuestExperimentManifest {
  schema_version: 1;
  artifact_type: "confluence-experiment-manifest";
  exported_at: string;
  experiment: Pick<GuestExperiment, "id" | "project_id" | "baseline_run_id" | "parent_experiment_id" | "created_at" | "updated_at">;
  runs: Array<{
    run_id: string;
    created_at: string;
    config: {
      family: GuestRunConfig["family"];
      algorithm: string;
      dataset_name: string;
      hyperparameters: GuestRunConfig["hyperparameters"];
      noise: number;
      n_samples: number;
      resolution: number;
      seed: number;
      n_components?: number;
    };
    provenance: GuestRunProvenance;
    parent_run_id: string | null;
    output: { kind: "grid" | "cluster-label-grid" | "embedding"; shape: number[] };
    snapshot_bytes: number;
  }>;
}

export interface GuestProject {
  schema_version: 1;
  id: string;
  name: string;
  created_at: string;
}

export interface GuestLabArtifactRecord {
  schema_version: 1;
  id: string;
  project_id: string;
  title: string;
  module_id: GuestLabArtifactModule;
  created_at: string;
  byte_length: number;
  envelope: RunArtifactEnvelope;
}

export const GUEST_LAB_ARTIFACTS_CHANGED_EVENT = "confluence:guest-lab-artifacts-changed";
function notifyGuestLabArtifactsChanged(): void {
  if (typeof window !== "undefined") window.dispatchEvent(new CustomEvent(GUEST_LAB_ARTIFACTS_CHANGED_EVENT));
}

export interface GuestSyncOutboxEntry {
  schema_version: 1;
  project_id: string;
  project_name: string;
  run_ids: string[];
  queued_at: string;
}

export function createGuestSyncOutboxEntry(project: GuestProject, runIds: string[]): GuestSyncOutboxEntry {
  const uniqueIds = [...new Set(runIds)];
  if ((project.id !== DEFAULT_GUEST_PROJECT_ID && !/^[0-9a-f-]{36}$/i.test(project.id))
    || !project.name.trim() || project.name.length > 60 || /[\u0000-\u001f\u007f]/.test(project.name)
    || uniqueIds.length < 1 || uniqueIds.length > GUEST_RUN_LIMIT
    || uniqueIds.some((id) => !/^[0-9a-f-]{36}$/i.test(id))) {
    throw new Error("The selected project or run list is outside the local sync contract.");
  }
  return {
    schema_version: 1, project_id: project.id, project_name: project.name.trim(), run_ids: uniqueIds, queued_at: new Date().toISOString(),
  };
}

export interface GuestRunLineage {
  schema_version: 1;
  run_id: string;
  parent_run_id: string | null;
  created_at: string;
}

export interface GuestRunDraft {
  schema_version: typeof GUEST_RUN_DRAFT_SCHEMA_VERSION;
  module_id: typeof GUEST_RUN_CONFIG_MODULE_ID;
  config_schema_version: typeof GUEST_RUN_CONFIG_SCHEMA_VERSION;
  id: string;
  project_id: string;
  parent_run_id: string;
  title: string;
  config: GuestRunConfig;
  created_at: string;
  updated_at: string;
}

export interface GuestRunDraftRecoveryRecord {
  id: string | null;
  title: string | null;
  reason: string;
  /** Original IndexedDB payload. Callers can offer it as a JSON recovery download. */
  raw: unknown;
}

export type GuestRunDraftMigrationResult =
  | { status: "ready"; draft: GuestRunDraft; migrated: boolean }
  | { status: "unsupported"; recovery: GuestRunDraftRecoveryRecord };

interface CreateGuestRunInputBase {
  title?: string;
  provenance: GuestRunProvenance;
  source_data?: GuestCsvSourceData;
}

export type CreateGuestRunInput = CreateGuestRunInputBase & (
  | { config: GuestClassificationRunConfig; result: GuestClassificationRunResult }
  | { config: GuestUploadedClassificationRunConfig; result: GuestClassificationRunResult }
  | { config: GuestCustomPointsClassificationRunConfig; result: GuestClassificationRunResult }
  | { config: GuestRegressionRunConfig; result: GuestRegressionRunResult }
  | { config: GuestDimReductionRunConfig; result: GuestDimReductionRunResult }
  | { config: GuestClusteringRunConfig; result: GuestClusteringRunResult }
);

export interface GuestRunAnnotationInput {
  notes: string;
  tags: string[];
  project_id?: string;
  experiment_id?: string;
}

interface GuestWorkspaceSettings {
  key: string;
  schema_version: 1;
  baseline_run_id: string;
  project_id?: string;
  updated_at: string;
}

export function createGuestWorkspaceSettings(baselineRunId: string, projectId = DEFAULT_GUEST_PROJECT_ID): GuestWorkspaceSettings {
  if (!/^[0-9a-f-]{36}$/i.test(baselineRunId) || (projectId !== DEFAULT_GUEST_PROJECT_ID && !/^[0-9a-f-]{36}$/i.test(projectId))) throw new Error("Select a valid saved run as the baseline.");
  return {
    key: `baseline:${projectId}`,
    schema_version: 1,
    baseline_run_id: baselineRunId,
    project_id: projectId,
    updated_at: new Date().toISOString(),
  };
}

export function createGuestProject(name: string): GuestProject {
  if (typeof name !== "string") throw new Error("Project names must contain 1–60 readable characters.");
  const normalizedName = name.trim();
  if (!normalizedName || normalizedName.length > 60 || /[\u0000-\u001F\u007F]/.test(normalizedName)) {
    throw new Error("Project names must contain 1–60 readable characters.");
  }
  return { schema_version: 1, id: crypto.randomUUID(), name: normalizedName, created_at: new Date().toISOString() };
}

function validateGuestRunConfig(config: GuestRunConfig): void {
  const isUploadedCsvConfig = config.family === "classification" && config.dataset_name === "uploaded-csv";
  const isCustomPointsConfig = config.family === "classification" && config.dataset_name === "custom-points";
  const isDimReductionConfig = config.family === "dim-reduction";
  const isClusteringConfig = config.family === "clustering";
  const supportedConfig = isDimReductionConfig
    ? ("pca tsne umap isomap lda".split(" ").includes(config.algorithm)
      && isLocalDimReductionDataset(config.dataset_name))
    : isClusteringConfig
      ? ["kmeans", "dbscan", "agglomerative", "gmm", "spectral"].includes(config.algorithm) && isLocalDimReductionDataset(config.dataset_name)
      : config.family === "classification"
    ? isUploadedCsvConfig
      ? (GUEST_UPLOADED_CLASSIFIERS as readonly string[]).includes(config.algorithm)
      : isCustomPointsConfig
        ? (GUEST_UPLOADED_CLASSIFIERS as readonly string[]).includes(config.algorithm)
      : (isLocalSyntheticClassificationDataset(config.dataset_name) || isLocalBuiltinClassificationDataset(config.dataset_name)) && (GUEST_SYNTHETIC_CLASSIFIERS as readonly string[]).includes(config.algorithm)
    : ["sine", "diabetes", "diabetes-full"].includes(config.dataset_name) && (["linear-regression", "ridge", "lasso", "elastic-net", "svr-linear", "svr-rbf", "svr-poly", "decision-tree-regressor", "knn-regressor", "random-forest-regressor", "gradient-boosting-regressor", "gaussian-process-regressor", "mlp-regressor"] as const).includes(config.algorithm);
  if (!supportedConfig) {
    throw new Error("This guest workspace configuration is outside the supported local preview contract.");
  }
  if (config.family === "classification" && !isUploadedCsvConfig && !isCustomPointsConfig && isLocalSyntheticClassificationDataset(config.dataset_name)
    && config.n_samples < (localSyntheticClassificationMinimumRows(config.dataset_name) ?? Infinity)) {
    throw new Error("The synthetic classifier run does not contain enough examples for every class.");
  }
  if (config.family === "classification" && isLocalBuiltinClassificationDataset(config.dataset_name)
    && (config.noise !== 0 || config.n_samples < 10 || config.n_samples > localBuiltinClassificationCapability(config.dataset_name)!.rows)) {
    throw new Error("The bundled scikit-learn preview must use 10 to the registered dataset row count and zero noise.");
  }
  if (isUploadedCsvConfig && (
    !/^[a-f0-9]{64}$/i.test(config.source_sha256)
    || config.feature_names.length < 2 || config.feature_names.length > 10
    || config.feature_names.some((name) => typeof name !== "string" || !name.trim() || name.length > 128)
    || new Set(config.feature_names.map((name) => name.trim())).size !== config.feature_names.length
    || typeof config.target_name !== "string" || !config.target_name.trim() || config.target_name.length > 128
    || config.feature_names.some((name) => name.trim() === config.target_name.trim())
    || !Array.isArray(config.class_names) || config.class_names.length < 2 || config.class_names.length > 10
    || config.class_names.some((name) => typeof name !== "string" || !name.trim() || name.length > 128)
    || new Set(config.class_names.map((name) => name.trim())).size !== config.class_names.length
    || !Number.isInteger(config.source_row_count) || config.source_row_count < config.n_samples || config.source_row_count > 10_000
    || !Number.isInteger(config.excluded_row_count) || config.excluded_row_count < 0 || config.excluded_row_count > 10_000
    || config.source_row_count - config.excluded_row_count !== config.n_samples
    || config.noise !== 0
    || config.resolution < 20
  )) throw new Error("The uploaded CSV mapping metadata is invalid or outside local workspace limits.");
  if (isCustomPointsConfig && (
    !Array.isArray(config.source_X) || config.source_X.length !== config.n_samples
    || config.source_X.length < 10 || config.source_X.length > 1000
    || config.source_X.some((point) => !Array.isArray(point) || point.length !== 2 || point.some((value) => !Number.isFinite(value) || value < -5 || value > 5))
    || !Array.isArray(config.source_y) || config.source_y.length !== config.source_X.length
    || config.source_y.some((label) => !Number.isInteger(label) || (label !== 0 && label !== 1))
    || config.source_y.filter((label) => label === 0).length < 2 || config.source_y.filter((label) => label === 1).length < 2
    || JSON.stringify(config.feature_names) !== JSON.stringify(["Feature 1", "Feature 2"])
    || JSON.stringify(config.class_names) !== JSON.stringify(["Blue class", "Red class"])
    || config.noise !== 0 || config.resolution < 20
  )) throw new Error("The hand-drawn classification source does not match its bounded two-feature point-editor contract.");
  const h = config.hyperparameters as {
    C?: number; alpha?: number; l1_ratio?: number; degree?: number; max_depth?: number;
    n_neighbors?: number; n_estimators?: number; var_smoothing?: number; reg_param?: number;
    length_scale?: number; hidden_layer_sizes?: number; perplexity?: number; n_clusters?: number; eps?: number; min_samples?: number;
  };
  const allowedHyperparameters = config.family === "dim-reduction"
    ? config.algorithm === "tsne" ? ["perplexity"] : ["umap", "isomap"].includes(config.algorithm) ? ["n_neighbors"] : []
    : config.family === "clustering" ? config.algorithm === "dbscan" ? ["eps", "min_samples"] : ["n_clusters"]
    : config.family === "classification"
    ? localClassifierParameterKeys(config.algorithm) ?? []
    : config.algorithm === "ridge" || config.algorithm === "lasso" || config.algorithm === "gaussian-process-regressor" ? ["alpha"]
      : config.algorithm === "mlp-regressor" ? ["hidden_layer_sizes"]
      : config.algorithm === "elastic-net" ? ["alpha", "l1_ratio"]
        : config.algorithm === "svr-poly" ? ["C", "degree"]
          : ["svr-linear", "svr-rbf"].includes(config.algorithm) ? ["C"]
            : config.algorithm === "decision-tree-regressor" ? ["max_depth"]
              : config.algorithm === "knn-regressor" ? ["n_neighbors"]
                : ["random-forest-regressor", "gradient-boosting-regressor"].includes(config.algorithm) ? ["n_estimators"] : [];
  const hasUnexpectedHyperparameters = Object.keys(h).some((name) => !allowedHyperparameters.includes(name));
  const localClassifierBudget = config.family === "classification"
    ? getLocalClassifierBudget(config.algorithm, isCustomPointsConfig ? "uploaded-csv" : config.dataset_name)
    : null;
  const invalidClassificationParameters = config.family === "classification" && (
    localClassifierBudget === null
    || localClassifierParameterError(config.algorithm, h, { rowCount: config.n_samples, requireExplicit: true }) !== null
    || (localClassifierBudget !== null && (
      config.n_samples > localClassifierBudget.rows || config.resolution > localClassifierBudget.grid
      || ((isUploadedCsvConfig || isCustomPointsConfig) && config.class_names.length > localClassifierBudget.classes)
      || (config.algorithm === "knn" && config.n_samples * config.resolution * config.resolution * 2 > 15_000_000)
      || (["random-forest", "extra-trees", "adaboost", "gradient-boosting"].includes(config.algorithm)
        && config.algorithm !== "random-forest"
        && config.n_samples * config.resolution * config.resolution * (h.n_estimators ?? (config.algorithm === "adaboost" ? 50 : 100)) > 150_000_000)
    ))
  );
  const invalidRegressionParameters = config.family === "regression" && (
    (config.dataset_name !== "sine" && config.n_samples > 442)
    || (config.dataset_name !== "sine" && config.noise !== 0)
    || (["ridge", "lasso", "elastic-net"].includes(config.algorithm) && (!Number.isFinite(h.alpha) || h.alpha! < (config.algorithm === "ridge" ? Number.EPSILON : 0.01) || h.alpha! > 100))
    || (config.algorithm === "elastic-net" && (!Number.isFinite(h.l1_ratio) || h.l1_ratio! < 0 || h.l1_ratio! > 1))
    || (["svr-linear", "svr-rbf", "svr-poly"].includes(config.algorithm) && (!Number.isFinite(h.C) || h.C! < 0.01 || h.C! > 100))
    || (config.algorithm === "svr-poly" && (!Number.isInteger(h.degree) || h.degree! < 2 || h.degree! > 5))
    || (config.algorithm === "decision-tree-regressor" && (!Number.isInteger(h.max_depth) || h.max_depth! < 1 || h.max_depth! > 20))
    || (config.algorithm === "knn-regressor" && (!Number.isInteger(h.n_neighbors) || h.n_neighbors! < 1 || h.n_neighbors! > Math.min(30, config.n_samples)))
    || (config.algorithm === "gaussian-process-regressor" && (!Number.isFinite(h.alpha) || h.alpha! < 0.0001 || h.alpha! > 1))
    || (config.algorithm === "mlp-regressor" && (!Number.isInteger(h.hidden_layer_sizes) || h.hidden_layer_sizes! < 1 || h.hidden_layer_sizes! > 100))
    || (["random-forest-regressor", "gradient-boosting-regressor"].includes(config.algorithm) && (!Number.isInteger(h.n_estimators) || h.n_estimators! < 1 || h.n_estimators! > 100))
    || (["svr-linear", "svr-rbf", "svr-poly"].includes(config.algorithm) && config.n_samples * config.resolution * config.resolution * 2 > 15_000_000)
    || (config.algorithm === "knn-regressor" && config.n_samples * config.resolution * config.resolution * 2 > 15_000_000)
    || (config.algorithm === "gaussian-process-regressor" && (config.n_samples > 200 || config.resolution > 60 || config.n_samples ** 3 + config.resolution ** 2 * config.n_samples ** 2 > 150_000_000))
    || (config.algorithm === "mlp-regressor" && (config.n_samples > 250 || config.resolution > 60 || 3 * (config.n_samples * h.hidden_layer_sizes! * 500 + config.resolution ** 2 * h.hidden_layer_sizes!) > 30_000_000))
    || (["random-forest-regressor", "gradient-boosting-regressor"].includes(config.algorithm) && config.n_samples * config.resolution * config.resolution * h.n_estimators! > 150_000_000)
  );
  const invalidDimReductionParameters = config.family === "dim-reduction" && (
    config.n_components !== 2
    || (["tsne", "isomap"].includes(config.algorithm) && config.n_samples > 400)
    || (config.algorithm === "tsne" && (!Number.isInteger(h.perplexity ?? 30) || (h.perplexity ?? 30) < 1 || (h.perplexity ?? 30) > Math.min(50, config.n_samples - 1)))
    || (["umap", "isomap"].includes(config.algorithm) && (!Number.isInteger(h.n_neighbors ?? (config.algorithm === "umap" ? 15 : 5)) || (h.n_neighbors ?? (config.algorithm === "umap" ? 15 : 5)) < 2 || (h.n_neighbors ?? (config.algorithm === "umap" ? 15 : 5)) > Math.min(50, config.n_samples - 1)))
    || (config.algorithm === "lda" && !supportsLocalLdaDataset(config.dataset_name))
  );
  const invalidClusteringParameters = config.family === "clustering" && (
    config.algorithm === "dbscan"
      ? !Number.isFinite(h.eps ?? 0.5) || (h.eps ?? 0.5) < 0.1 || (h.eps ?? 0.5) > 5
        || !Number.isInteger(h.min_samples ?? 5) || (h.min_samples ?? 5) < 1 || (h.min_samples ?? 5) > 20
        || config.n_samples > 500 || config.n_samples * config.resolution * config.resolution > 2_000_000
      : !Number.isInteger(h.n_clusters) || h.n_clusters! < 2 || h.n_clusters! > 10 || h.n_clusters! >= config.n_samples
        || (config.algorithm !== "kmeans" && config.n_samples > 500)
        || (config.algorithm === "spectral" && config.n_samples > 250)
  );
  if (hasUnexpectedHyperparameters || invalidClassificationParameters || invalidRegressionParameters || invalidDimReductionParameters || invalidClusteringParameters
    || !Number.isFinite(config.noise) || config.noise < 0 || config.noise > 5 || config.seed !== 42
    || !Number.isInteger(config.n_samples) || config.n_samples < 10 || config.n_samples > 1000
    || !Number.isInteger(config.resolution) || config.resolution < 10 || config.resolution > 120) {
    throw new Error("The configuration is outside the validated local preview contract.");
  }
}

export function createGuestRunDraft(config: GuestRunConfig, projectId: string, parentRunId: string, title: string): GuestRunDraft {
  validateGuestRunConfig(config);
  if ((projectId !== DEFAULT_GUEST_PROJECT_ID && !/^[0-9a-f-]{36}$/i.test(projectId))
    || !/^[0-9a-f-]{36}$/i.test(parentRunId)
    || typeof title !== "string" || !title.trim() || title.trim().length > 80 || /[\u0000-\u001F\u007F]/.test(title)) {
    throw new Error("A local draft needs a valid project, saved parent run, and 1–80 readable title characters.");
  }
  const now = new Date().toISOString();
  return {
    schema_version: GUEST_RUN_DRAFT_SCHEMA_VERSION,
    module_id: GUEST_RUN_CONFIG_MODULE_ID,
    config_schema_version: GUEST_RUN_CONFIG_SCHEMA_VERSION,
    id: crypto.randomUUID(),
    project_id: projectId,
    parent_run_id: parentRunId,
    title: title.trim(),
    config,
    created_at: now,
    updated_at: now,
  };
}

/**
 * Normalize persisted draft records without mutating their source. Draft schema v1
 * predates config identity; its supported classical-ML payload is safely attributed
 * to the only config contract that could create those drafts.
 */
export function migrateGuestRunDraftRecord(value: unknown): GuestRunDraftMigrationResult {
  const unsupported = (reason: string): GuestRunDraftMigrationResult => {
    const record = value && typeof value === "object" ? value as Record<string, unknown> : null;
    return {
      status: "unsupported",
      recovery: {
        id: typeof record?.id === "string" ? record.id : null,
        title: typeof record?.title === "string" ? record.title : null,
        reason,
        raw: value,
      },
    };
  };
  if (!value || typeof value !== "object" || Array.isArray(value)) return unsupported("Draft data is not a supported object.");
  const record = value as Record<string, unknown>;
  const legacy = record.schema_version === 1;
  if (!legacy && record.schema_version !== GUEST_RUN_DRAFT_SCHEMA_VERSION) return unsupported("This draft uses an unknown workspace schema version.");
  const moduleId = legacy ? GUEST_RUN_CONFIG_MODULE_ID : record.module_id;
  const configVersion = legacy ? GUEST_RUN_CONFIG_SCHEMA_VERSION : record.config_schema_version;
  if (moduleId !== GUEST_RUN_CONFIG_MODULE_ID) return unsupported("This draft belongs to an unsupported lab module.");
  if (configVersion !== GUEST_RUN_CONFIG_SCHEMA_VERSION) return unsupported("This draft uses an unsupported config schema version.");
  if (typeof record.id !== "string" || !/^[0-9a-f-]{36}$/i.test(record.id)
    || typeof record.project_id !== "string"
    || (record.project_id !== DEFAULT_GUEST_PROJECT_ID && !/^[0-9a-f-]{36}$/i.test(record.project_id))
    || typeof record.parent_run_id !== "string" || !/^[0-9a-f-]{36}$/i.test(record.parent_run_id)
    || typeof record.title !== "string" || !record.title.trim() || record.title.length > 80
    || !Number.isFinite(Date.parse(String(record.created_at))) || !Number.isFinite(Date.parse(String(record.updated_at)))) {
    return unsupported("Draft metadata is malformed and needs recovery before it can be edited.");
  }
  try {
    validateGuestRunConfig(record.config as GuestRunConfig);
  } catch {
    return unsupported("The saved config no longer matches a supported local run contract; its original JSON is preserved for recovery.");
  }
  return {
    status: "ready",
    migrated: legacy,
    draft: {
      schema_version: GUEST_RUN_DRAFT_SCHEMA_VERSION,
      module_id: GUEST_RUN_CONFIG_MODULE_ID,
      config_schema_version: GUEST_RUN_CONFIG_SCHEMA_VERSION,
      id: String(record.id),
      project_id: String(record.project_id),
      parent_run_id: String(record.parent_run_id),
      title: String(record.title),
      config: record.config as GuestRunConfig,
      created_at: String(record.created_at),
      updated_at: String(record.updated_at),
    },
  };
}

export function createGuestRunLineage(runId: string, parentRunId: string | null): GuestRunLineage {
  if (!/^[0-9a-f-]{36}$/i.test(runId)
    || (parentRunId !== null && (!/^[0-9a-f-]{36}$/i.test(parentRunId) || parentRunId === runId))) {
    throw new Error("A run lineage link must reference distinct valid saved-run IDs.");
  }
  return { schema_version: 1, run_id: runId, parent_run_id: parentRunId, created_at: new Date().toISOString() };
}

export const GUEST_PROJECT_LIMIT = 10;

export interface GuestRunRequestEvidence {
  algorithm: string;
  dataset: string;
  request: { hyperparameters: Record<string, unknown>; noise: number; n_samples: number; resolution: number; n_components?: number };
}

export function guestUploadedCsvEvidenceDataset(config: Pick<GuestUploadedClassificationRunConfig, "source_sha256" | "feature_names" | "target_name">): string {
  return `uploaded-csv:${config.source_sha256}:${JSON.stringify([...config.feature_names, config.target_name])}`;
}

export function guestCustomPointsEvidenceDataset(config: Pick<GuestCustomPointsClassificationRunConfig, "source_X" | "source_y">): string {
  return `custom-points:${canonicalValue([config.source_X, config.source_y])}`;
}

export interface GuestRunComparison {
  compatible: boolean;
  reason?: string;
  changed_parameters: { name: string; baseline: unknown; candidate: unknown }[];
  mean_absolute_grid_change: number | null;
  class_grid_disagreement_fraction?: number | null;
  grid_change_label: "probability-grid" | "class-grid" | "prediction-grid" | "cluster-label-grid" | "embedding-distance-rank-correlation" | "adjusted-rand-index";
  embedding_distance_rank_correlation: number | null;
  adjusted_rand_index?: number | null;
}

function isFiniteGrid(grid: unknown): grid is number[][] {
  return Array.isArray(grid)
    && grid.length >= 2
    && grid.length <= 120
    && grid.every((row) => Array.isArray(row)
      && row.length === grid.length
      && row.every((value) => typeof value === "number" && Number.isFinite(value)));
}

function customPointsMatchStandardizedView(config: GuestCustomPointsClassificationRunConfig, plotted: number[][]): boolean {
  if (plotted.length !== config.source_X.length) return false;
  const means = [0, 1].map((column) => config.source_X.reduce((sum, point) => sum + point[column], 0) / config.source_X.length);
  const scales = [0, 1].map((column) => Math.sqrt(config.source_X.reduce((sum, point) => sum + (point[column] - means[column]) ** 2, 0) / config.source_X.length) || 1);
  return plotted.every((point, index) => point.length === 2 && point.every((value, column) =>
    Number.isFinite(value) && Math.abs(value - (config.source_X[index][column] - means[column]) / scales[column]) <= 1e-5));
}

function pairwiseEmbeddingDistances(points: number[][]): number[] {
  const distances: number[] = [];
  for (let left = 0; left < points.length; left++) {
    for (let right = left + 1; right < points.length; right++) {
      distances.push(Math.hypot(points[left][0] - points[right][0], points[left][1] - points[right][1]));
    }
  }
  return distances;
}

function averageRanks(values: number[]): number[] {
  const indices = values.map((_, index) => index).sort((left, right) => values[left] - values[right]);
  const ranks = Array<number>(values.length);
  for (let start = 0; start < indices.length;) {
    let end = start + 1;
    while (end < indices.length && values[indices[end]] === values[indices[start]]) end++;
    const averageRank = ((start + 1) + end) / 2;
    for (let index = start; index < end; index++) ranks[indices[index]] = averageRank;
    start = end;
  }
  return ranks;
}

function spearmanCorrelation(left: number[], right: number[]): number | null {
  if (left.length !== right.length || left.length < 2) return null;
  const leftRanks = averageRanks(left);
  const rightRanks = averageRanks(right);
  const leftMean = leftRanks.reduce((sum, value) => sum + value, 0) / leftRanks.length;
  const rightMean = rightRanks.reduce((sum, value) => sum + value, 0) / rightRanks.length;
  let covariance = 0;
  let leftVariance = 0;
  let rightVariance = 0;
  for (let index = 0; index < leftRanks.length; index++) {
    const x = leftRanks[index] - leftMean;
    const y = rightRanks[index] - rightMean;
    covariance += x * y;
    leftVariance += x * x;
    rightVariance += y * y;
  }
  if (leftVariance === 0 || rightVariance === 0) return null;
  return covariance / Math.sqrt(leftVariance * rightVariance);
}

function adjustedRandIndex(left: number[], right: number[]): number | null {
  if (left.length !== right.length || left.length < 2) return null;
  const chooseTwo = (count: number) => count * (count - 1) / 2;
  const cells = new Map<string, number>();
  const leftCounts = new Map<number, number>();
  const rightCounts = new Map<number, number>();
  for (let index = 0; index < left.length; index++) {
    const key = `${left[index]}:${right[index]}`;
    cells.set(key, (cells.get(key) ?? 0) + 1);
    leftCounts.set(left[index], (leftCounts.get(left[index]) ?? 0) + 1);
    rightCounts.set(right[index], (rightCounts.get(right[index]) ?? 0) + 1);
  }
  const index = [...cells.values()].reduce((sum, count) => sum + chooseTwo(count), 0);
  const leftPairs = [...leftCounts.values()].reduce((sum, count) => sum + chooseTwo(count), 0);
  const rightPairs = [...rightCounts.values()].reduce((sum, count) => sum + chooseTwo(count), 0);
  const totalPairs = chooseTwo(left.length);
  const expected = leftPairs * rightPairs / totalPairs;
  const maximum = (leftPairs + rightPairs) / 2;
  const denominator = maximum - expected;
  if (Math.abs(denominator) < Number.EPSILON) {
    const samePartition = left.every((label, i) => left.every((other, j) => (label === other) === (right[i] === right[j])));
    return samePartition ? 1 : 0;
  }
  return Math.max(-1, Math.min(1, (index - expected) / denominator));
}

function estimateBytes(value: unknown): number {
  return new Blob([JSON.stringify(value)]).size;
}

export function estimateGuestWorkspaceBytes(
  runs: GuestRunSnapshot[],
  annotations: GuestRunAnnotation[],
  lineage: GuestRunLineage[],
  drafts: GuestRunDraft[] = [],
  experiments: GuestExperiment[] = [],
  labArtifacts: GuestLabArtifactRecord[] = [],
): number {
  return runs.reduce((sum, run) => sum + (run.byte_length || estimateBytes(run)), 0)
    + annotations.reduce((sum, annotation) => sum + estimateBytes(annotation), 0)
    + lineage.reduce((sum, link) => sum + estimateBytes(link), 0)
    + drafts.reduce((sum, draft) => sum + estimateBytes(draft), 0)
    + experiments.reduce((sum, experiment) => sum + estimateBytes(experiment), 0)
    + labArtifacts.reduce((sum, artifact) => sum + estimateBytes({ ...artifact, byte_length: 0 }), 0);
}

export function canAddGuestExperimentWithinBudget(
  runs: GuestRunSnapshot[],
  annotations: GuestRunAnnotation[],
  lineage: GuestRunLineage[],
  drafts: GuestRunDraft[],
  experiments: GuestExperiment[],
  experiment: GuestExperiment,
  labArtifacts: GuestLabArtifactRecord[] = [],
): boolean {
  return estimateGuestWorkspaceBytes(runs, annotations, lineage, drafts, experiments, labArtifacts) + estimateBytes(experiment)
    <= GUEST_WORKSPACE_BYTES_LIMIT;
}

function canonicalRecord(value: object): string {
  return JSON.stringify(Object.fromEntries(Object.entries(value).sort(([left], [right]) => left.localeCompare(right))));
}

function canonicalValue(value: unknown): string {
  if (Array.isArray(value)) return `[${value.map(canonicalValue).join(",")}]`;
  if (value && typeof value === "object") {
    return `{${Object.entries(value).sort(([left], [right]) => left.localeCompare(right)).map(([key, item]) => `${JSON.stringify(key)}:${canonicalValue(item)}`).join(",")}}`;
  }
  return JSON.stringify(value) ?? "null";
}

export function guestRunRequestMatchesConfig(config: GuestRunConfig | null, evidence: GuestRunRequestEvidence | null): boolean {
  const datasetMatches = config?.family === "classification" && config.dataset_name === "uploaded-csv"
    ? evidence?.dataset === guestUploadedCsvEvidenceDataset(config)
    : config?.family === "classification" && config.dataset_name === "custom-points"
      ? evidence?.dataset === guestCustomPointsEvidenceDataset(config)
    : config?.family === "dim-reduction"
      ? evidence?.dataset === `built-in ${config.dataset_name}`
    : config?.family === "clustering" && isLocalDimReductionDataset(config.dataset_name)
      ? evidence?.dataset === `built-in ${config.dataset_name}`
        || (config.dataset_name === "blobs" && evidence?.dataset === "synthetic blobs")
    : config?.family === "classification" && isLocalBuiltinClassificationDataset(config.dataset_name)
      ? evidence?.dataset === `scikit-learn ${config.dataset_name} (registered built-in)`
      : Boolean(config && evidence?.dataset === `synthetic ${config.dataset_name}`);
  return Boolean(config
    && evidence
    && evidence.algorithm === config.algorithm
    && datasetMatches
    && canonicalRecord(evidence.request.hyperparameters) === canonicalRecord(config.hyperparameters)
    && evidence.request.noise === config.noise
    && evidence.request.n_samples === config.n_samples
    && evidence.request.resolution === config.resolution
    && (config.family !== "dim-reduction" || evidence.request.n_components === config.n_components));
}

function validateGuestDimReductionResult(config: GuestDimReductionRunConfig, result: GuestDimReductionRunResult): void {
  if (!("embedding" in result) || result.algorithm !== config.algorithm
    || typeof result.cache_hit !== "boolean"
    || !Array.isArray(result.points?.X) || !Array.isArray(result.points?.y)
    || result.points.X.length < 10 || result.points.X.length > config.n_samples
    || result.points.y.length !== result.points.X.length
    || result.points.X.some((point) => !Array.isArray(point) || point.length !== 2 || point.some((value) => !Number.isFinite(value)))
    || result.points.y.some((label) => !Number.isInteger(label) || label < 0 || label > 3)
    || !Array.isArray(result.embedding) || result.embedding.length !== result.points.X.length
    || result.embedding.some((point) => !Array.isArray(point) || point.length !== config.n_components || point.some((value) => !Number.isFinite(value)))
    || !result.info || Object.getPrototypeOf(result.info) !== Object.prototype) {
    throw new Error("The saved embedding rows, labels, output dimensions, or algorithm do not match the bounded local run.");
  }
  const allowedInfoKeys = config.algorithm === "pca" ? ["explained_variance", "components"]
    : config.algorithm === "tsne" ? ["kl_divergence"]
      : config.algorithm === "umap" ? ["fallback"]
        : config.algorithm === "isomap" ? ["reconstruction_error"] : ["explained_variance"];
  if (Object.keys(result.info).some((key) => !allowedInfoKeys.includes(key))) throw new Error("The embedding metadata contains unsupported fields.");
  if ((config.algorithm === "pca" && (!Array.isArray(result.info.explained_variance) || !Array.isArray(result.info.components)))
    || (config.algorithm === "tsne" && typeof result.info.kl_divergence !== "number")
    || (config.algorithm === "isomap" && typeof result.info.reconstruction_error !== "number")
    || (config.algorithm === "lda" && !Array.isArray(result.info.explained_variance))) {
    throw new Error("The embedding metadata is incomplete for the selected reducer.");
  }
  const variance = result.info.explained_variance as number[] | undefined;
  if ((config.algorithm === "pca" && (!Array.isArray(variance) || variance.length !== 2))
    || (config.algorithm === "lda" && (!Array.isArray(variance) || variance.length < 1 || variance.length > 2))
    || (Array.isArray(variance) && (variance.some((value) => value < 0 || value > 1 + 1e-6)
      || variance.reduce((sum, value) => sum + value, 0) > 1 + 1e-6))) {
    throw new Error("Explained-variance ratios must be finite, nonnegative, and sum to at most one.");
  }
  if (config.algorithm === "pca") {
    const components = result.info.components;
    if (!Array.isArray(components) || components.length !== 2
      || components.some((row) => !Array.isArray(row) || row.length !== 2)
      || components.some((row) => Math.abs((row as number[]).reduce((sum: number, value: number) => sum + value * value, 0) - 1) > 1e-3)
      || Math.abs((components[0] as number[]).reduce((sum: number, value: number, index: number) => sum + value * (components[1] as number[])[index], 0)) > 1e-3) {
      throw new Error("PCA components must be two finite orthonormal vectors for the saved 2D input.");
    }
  }
  if ((config.algorithm === "tsne" && (result.info.kl_divergence as number) < 0)
    || (config.algorithm === "isomap" && (result.info.reconstruction_error as number) < 0)) {
    throw new Error("Reducer diagnostic values must be nonnegative.");
  }
  const infoValues = Object.values(result.info);
  if (infoValues.some((value) => typeof value === "number" ? !Number.isFinite(value)
    : typeof value === "string" ? value !== "PCA (UMAP not installed)"
      : Array.isArray(value) ? value.length > 4 || value.some((item) => Array.isArray(item)
        ? item.length > 16 || item.some((number) => typeof number !== "number" || !Number.isFinite(number))
        : typeof item !== "number" || !Number.isFinite(item))
        : true)) throw new Error("The embedding metadata contains unsupported or non-finite values.");
}

function validateGuestClusteringResult(config: GuestClusteringRunConfig, result: GuestClusteringRunResult): void {
  const classCount = localBuiltin2dDatasetCapability(config.dataset_name)?.classCount;
  if (!classCount) throw new Error("The saved clustering dataset is outside the reviewed local built-in registry.");
  const maxClusterLabel = config.algorithm === "dbscan" ? config.n_samples - 1 : (config.hyperparameters.n_clusters ?? 3) - 1;
  const validClusterLabel = (label: number) => Number.isInteger(label) && label >= (config.algorithm === "dbscan" ? -1 : 0) && label <= maxClusterLabel;
  const expectedAssignment = ["kmeans", "gmm"].includes(config.algorithm) ? "estimator predict()"
    : config.algorithm === "dbscan" ? "5-nearest-neighbor surrogate; DBSCAN noise is treated as a label"
      : "5-nearest-neighbor surrogate for a model without predict()";
  if (!("label_grid" in result) || result.algorithm !== config.algorithm || typeof result.cache_hit !== "boolean"
    || !Array.isArray(result.points?.X) || !Array.isArray(result.points?.y)
    || result.points.X.length !== config.n_samples || result.points.y.length !== config.n_samples
    || result.points.X.some((point) => !Array.isArray(point) || point.length !== 2 || point.some((value) => !Number.isFinite(value)))
    || result.points.y.some((label) => !Number.isInteger(label) || label < 0 || label >= classCount)
    || !Array.isArray(result.label_grid) || result.label_grid.length !== config.resolution
    || result.label_grid.some((row) => !Array.isArray(row) || row.length !== config.resolution
      || row.some((label) => !validClusterLabel(label)))
    || !result.metrics || result.metrics.grid_assignment !== expectedAssignment
    || !Array.isArray(result.metrics.sample_cluster_labels) || result.metrics.sample_cluster_labels.length !== config.n_samples
    || result.metrics.sample_cluster_labels.some((label) => !validClusterLabel(label))
    || ![result.grid_bounds?.x_min, result.grid_bounds?.x_max, result.grid_bounds?.y_min, result.grid_bounds?.y_max].every(Number.isFinite)
    || result.grid_bounds.x_min >= result.grid_bounds.x_max || result.grid_bounds.y_min >= result.grid_bounds.y_max) {
    throw new Error("The saved cluster labels, prediction surface, inputs, or bounds do not match the bounded local clustering run.");
  }
  const metadata = result.viz_metadata;
  const metadataKeys = Object.keys(metadata ?? {}).sort().join(",");
  if (!metadata || typeof metadata !== "object" || Object.getPrototypeOf(metadata) !== Object.prototype
    || !["displayed_dimensions,explained_variance_ratio,original_features,pca_applied,scaled,total_variance_explained", "class_names,displayed_dimensions,explained_variance_ratio,original_features,pca_applied,scaled,total_variance_explained"].includes(metadataKeys)
    || metadata.original_features !== 2 || metadata.displayed_dimensions !== 2
    || typeof metadata.scaled !== "boolean" || metadata.pca_applied !== false
    || metadata.explained_variance_ratio !== null || metadata.total_variance_explained !== null
    || (metadata.class_names !== undefined && (!Array.isArray(metadata.class_names) || metadata.class_names.length !== classCount
      || metadata.class_names.some((name) => typeof name !== "string" || !name.trim() || name.length > 128)
      || new Set(metadata.class_names.map((name) => name.trim())).size !== metadata.class_names.length))) {
    throw new Error("Clustering visualization metadata must preserve its two-feature input, source class names when present, and absence of PCA.");
  }
  const allowedMetrics = ["grid_assignment", "sample_cluster_labels", "silhouette", "davies_bouldin", "calinski_harabasz", "inertia"];
  if (Object.keys(result.metrics).some((key) => !allowedMetrics.includes(key))
    || (result.metrics.silhouette !== undefined && (result.metrics.silhouette < -1 || result.metrics.silhouette > 1))
    || [result.metrics.davies_bouldin, result.metrics.calinski_harabasz, result.metrics.inertia]
      .some((value) => value !== undefined && value < 0)
    || [result.metrics.silhouette, result.metrics.davies_bouldin, result.metrics.calinski_harabasz, result.metrics.inertia]
      .some((value) => value !== undefined && !Number.isFinite(value))) {
    throw new Error("The clustering metrics contain unsupported or non-finite values.");
  }
}

export function createGuestRunSnapshot(input: CreateGuestRunInput): GuestRunSnapshot {
  validateGuestRunConfig(input.config);
  const uploadedCsvConfig = input.config.family === "classification" && input.config.dataset_name === "uploaded-csv" ? input.config : null;
  const customPointsConfig = input.config.family === "classification" && input.config.dataset_name === "custom-points" ? input.config : null;
  if (uploadedCsvConfig) {
    const source = input.source_data;
    if (!source || !Array.isArray(source.X) || !Array.isArray(source.y) || !Array.isArray(source.row_ids)
      || source.X.length !== uploadedCsvConfig.n_samples || source.y.length !== source.X.length
      || source.row_ids.length !== source.X.length
      || source.X.some((point) => !Array.isArray(point) || point.length !== uploadedCsvConfig.feature_names.length || point.some((value) => !Number.isFinite(value)))
      || source.y.some((label) => !Number.isInteger(label) || label < 0 || label >= uploadedCsvConfig.class_names.length)
      || new Set(source.y).size !== uploadedCsvConfig.class_names.length
      || new Set(source.row_ids).size !== source.row_ids.length
      || source.row_ids.some((rowId) => {
        if (typeof rowId !== "string") return true;
        const prefix = `${uploadedCsvConfig.source_sha256}:`;
        if (!rowId.startsWith(prefix)) return true;
        const sourceRowIndex = rowId.slice(prefix.length);
        return !/^\d+$/.test(sourceRowIndex) || Number(sourceRowIndex) >= uploadedCsvConfig.source_row_count;
      })) {
      throw new Error("The saved CSV source rows do not match its fingerprint, mapping, or encoded target classes.");
    }
  } else if (input.source_data !== undefined) {
    throw new Error("Source CSV rows can only be stored with an uploaded CSV run configuration.");
  }
  if (input.config.family === "dim-reduction") {
    validateGuestDimReductionResult(input.config, input.result as GuestDimReductionRunResult);
  } else if (input.config.family === "clustering") {
    validateGuestClusteringResult(input.config, input.result as GuestClusteringRunResult);
  } else {
  const result = input.result as GuestClassificationRunResult | GuestRegressionRunResult;
  const syntheticClassCount = input.config.family === "classification" && !uploadedCsvConfig && !customPointsConfig && isLocalSyntheticClassificationDataset(input.config.dataset_name)
    ? localSyntheticClassificationClassCount(input.config.dataset_name)
    : null;
  const builtinCapability = input.config.family === "classification" && isLocalBuiltinClassificationDataset(input.config.dataset_name)
    ? localBuiltinClassificationCapability(input.config.dataset_name)
    : null;
  const classificationClassCount = uploadedCsvConfig?.class_names.length ?? (customPointsConfig ? customPointsConfig.class_names.length : syntheticClassCount ?? builtinCapability?.classCount ?? null);
  if (!isFiniteGrid(result?.grid)) {
    throw new Error("This result has an unsupported grid shape.");
  }
  const resultMatchesFamily = ("contour_lines" in result) === (input.config.family === "classification");
  const validOutputRange = input.config.family === "regression"
    ? result.grid.every((row) => row.every(Number.isFinite))
      && result.points.y.every(Number.isFinite)
      && (!("uncertainty_grid" in result) || result.uncertainty_grid == null || isFiniteGrid(result.uncertainty_grid))
      && (input.config.algorithm === "gaussian-process-regressor"
        ? Array.isArray((result as GuestRegressionRunResult).uncertainty_grid)
          && (result as GuestRegressionRunResult).uncertainty_grid!.length === input.config.resolution
          && (result as GuestRegressionRunResult).uncertainty_grid!.every((row) => row.length === input.config.resolution && row.every((value) => Number.isFinite(value) && value >= 0))
        : (result as GuestRegressionRunResult).uncertainty_grid == null)
    : classificationClassCount !== null && classificationClassCount > 2
      ? result.grid.every((row) => row.every((value) => Number.isInteger(value) && value >= 0 && value < classificationClassCount))
        && result.points.y.every((value) => Number.isInteger(value) && value >= 0 && value < classificationClassCount)
      : result.grid.every((row) => row.every((value) => value >= 0 && value <= 1))
        && result.points.y.every((value) => value === 0 || value === 1);
  if (result.algorithm !== input.config.algorithm
    || !resultMatchesFamily
    || !validOutputRange) {
    throw new Error("The result and saved configuration do not match the validated local preview contract.");
  }
  if (input.config.family === "regression" && input.config.dataset_name !== "sine") {
    const metadata = result.viz_metadata;
    const usesPca = input.config.dataset_name === "diabetes-full";
    const expectedFeatureNames = usesPca
      ? ["Principal component 1", "Principal component 2"]
      : ["BMI (standardized)", "S5 (standardized)"];
    if (!metadata || metadata.original_features !== (usesPca ? 10 : 2) || metadata.displayed_dimensions !== 2
      || !metadata.scaled || metadata.pca_applied !== usesPca
      || JSON.stringify(metadata.feature_names) !== JSON.stringify(expectedFeatureNames)
      || (usesPca
        ? !metadata.explained_variance_ratio || metadata.explained_variance_ratio.length !== 2
          || metadata.explained_variance_ratio.some((value) => value < 0 || value > 1)
          || typeof metadata.total_variance_explained !== "number" || !Number.isFinite(metadata.total_variance_explained)
          || metadata.total_variance_explained < 0 || metadata.total_variance_explained > 1 + 1e-8
          || Math.abs(metadata.total_variance_explained - metadata.explained_variance_ratio.reduce((sum, value) => sum + value, 0)) > 1e-8
        : metadata.explained_variance_ratio !== null || metadata.total_variance_explained !== null)) {
      throw new Error("Diabetes preview metadata must describe its two-feature standardized view or measured all-feature PCA projection.");
    }
  }
  if (result.grid.length !== input.config.resolution) {
    throw new Error("This run is outside the guest workspace preview limits or its grid does not match the saved configuration.");
  }
  if (result.points.X.length !== input.config.n_samples
    || result.points.y.length !== result.points.X.length
    || result.points.X.some((point) => point.length !== 2 || point.some((value) => !Number.isFinite(value)))
    || (input.config.family === "classification" && !uploadedCsvConfig && !customPointsConfig && syntheticClassCount !== null
      && result.points.y.some((value) => !Number.isInteger(value) || value < 0 || value >= (syntheticClassCount ?? 0)))
    || ((uploadedCsvConfig || customPointsConfig) && result.points.y.some((value) => value >= (uploadedCsvConfig?.class_names.length ?? customPointsConfig?.class_names.length ?? 0)))) {
    throw new Error("The saved sample rows do not match the guest workspace configuration.");
  }
  if (uploadedCsvConfig && input.source_data!.y.some((label, index) => label !== result.points.y[index])) {
    throw new Error("The plotted target labels do not match the retained uploaded CSV rows.");
  }
  if (customPointsConfig && (customPointsConfig.source_y.some((label, index) => label !== result.points.y[index])
    || result.points.X.length !== customPointsConfig.source_X.length
    || !customPointsMatchStandardizedView(customPointsConfig, result.points.X)
    || !result.viz_metadata
    || result.viz_metadata.original_features !== 2
    || result.viz_metadata.displayed_dimensions !== 2
    || !result.viz_metadata.scaled
    || result.viz_metadata.pca_applied
    || result.viz_metadata.explained_variance_ratio !== null
    || result.viz_metadata.total_variance_explained !== null
    || JSON.stringify(result.viz_metadata.feature_names) !== JSON.stringify(customPointsConfig.feature_names)
    || JSON.stringify(result.viz_metadata.class_names) !== JSON.stringify(customPointsConfig.class_names))) {
    throw new Error("The plotted custom-point labels or transformed feature metadata do not match the retained editor input.");
  }
  const uploadedMetadata = result.viz_metadata;
  if (uploadedCsvConfig && (!uploadedMetadata
    || uploadedMetadata.original_features !== uploadedCsvConfig.feature_names.length
    || uploadedMetadata.displayed_dimensions !== 2
    || !uploadedMetadata.scaled
    || uploadedMetadata.pca_applied !== (uploadedCsvConfig.feature_names.length > 2)
    || (uploadedMetadata.pca_applied && (!Array.isArray(uploadedMetadata.explained_variance_ratio)
      || uploadedMetadata.explained_variance_ratio.length !== 2
      || uploadedMetadata.explained_variance_ratio.some((value) => !Number.isFinite(value) || value < 0 || value > 1)
      || !Number.isFinite(uploadedMetadata.total_variance_explained)
      || uploadedMetadata.total_variance_explained! < 0 || uploadedMetadata.total_variance_explained! > 1 + 1e-8
      || Math.abs(uploadedMetadata.total_variance_explained! - uploadedMetadata.explained_variance_ratio.reduce((sum, value) => sum + value, 0)) > 1e-8))
    || (!uploadedMetadata.pca_applied && (uploadedMetadata.explained_variance_ratio !== null || uploadedMetadata.total_variance_explained !== null))
    || JSON.stringify(uploadedMetadata.feature_names) !== JSON.stringify(uploadedCsvConfig.feature_names)
    || JSON.stringify(uploadedMetadata.class_names) !== JSON.stringify(uploadedCsvConfig.class_names))) {
    throw new Error("The plotted feature axes or class labels do not match the uploaded CSV mapping.");
  }
  if (syntheticClassCount !== null && syntheticClassCount > 2
    && (!uploadedMetadata || uploadedMetadata.original_features !== 2 || uploadedMetadata.displayed_dimensions !== 2
      || JSON.stringify(uploadedMetadata.class_names) !== JSON.stringify(Array.from({ length: syntheticClassCount }, (_, index) => `Class ${index}`))
      || new Set(result.points.y).size !== syntheticClassCount)) {
    throw new Error("The synthetic multi-class plot must retain its exact encoded class labels.");
  }
  if (builtinCapability) {
    const observedLabels = [...new Set(result.points.y)].sort((a, b) => a - b);
    const expectedClassNames = observedLabels.map((label) => builtinCapability.classNames[label]);
    if (!uploadedMetadata || uploadedMetadata.original_features !== 2 || uploadedMetadata.displayed_dimensions !== 2
      || !uploadedMetadata.scaled || uploadedMetadata.pca_applied
      || JSON.stringify(uploadedMetadata.feature_names) !== JSON.stringify(builtinCapability.featureNames)
      || JSON.stringify(uploadedMetadata.class_names) !== JSON.stringify(expectedClassNames)
      || result.points.y.some((label) => !Number.isInteger(label) || label < 0 || label >= builtinCapability.classCount)) {
      throw new Error("The registered dataset preview metadata or encoded source labels do not match the bundled scikit-learn dataset.");
    }
  }
  if (![result.grid_bounds.x_min, result.grid_bounds.x_max, result.grid_bounds.y_min, result.grid_bounds.y_max].every(Number.isFinite)
    || result.grid_bounds.x_min >= result.grid_bounds.x_max
    || result.grid_bounds.y_min >= result.grid_bounds.y_max) {
    throw new Error("The saved plot bounds are invalid.");
  }
  }
  if (input.provenance.engine !== "Pyodide Web Worker"
    || input.provenance.seed !== input.config.seed
    || !input.provenance.pyodide_version
    || !input.provenance.python_version
    || !input.provenance.scikit_learn_version
    || !input.provenance.numpy_version
    || !/^[a-f0-9]{64}$/i.test(input.provenance.ml_core_sha256)
    || (input.provenance.cache_hit !== undefined && typeof input.provenance.cache_hit !== "boolean")
    || (input.provenance.worker_elapsed_ms !== undefined
      && (!Number.isInteger(input.provenance.worker_elapsed_ms) || input.provenance.worker_elapsed_ms < 0 || input.provenance.worker_elapsed_ms > 86_400_000))) {
    throw new Error("A verifiable local runtime provenance record is required to save this run.");
  }

  const snapshot = {
    schema_version: GUEST_RUN_SCHEMA_VERSION as typeof GUEST_RUN_SCHEMA_VERSION,
    id: crypto.randomUUID(),
    created_at: new Date().toISOString(),
    title: input.title?.trim().slice(0, 80) || `${input.config.algorithm} · ${new Date().toLocaleString()}`,
    config: input.config,
    result: input.result,
    provenance: input.provenance,
    ...(input.source_data ? { source_data: input.source_data } : {}),
    byte_length: 0,
  } as unknown as GuestRunSnapshot;
  snapshot.byte_length = estimateBytes(snapshot);
  if (snapshot.byte_length > GUEST_RUN_BYTES_LIMIT) {
    throw new Error(`This run is ${Math.ceil(snapshot.byte_length / 1024)} KB; the per-run limit is 2 MB.`);
  }
  return snapshot;
}

export function createGuestRunAnnotation(runId: string, input: GuestRunAnnotationInput): GuestRunAnnotation {
  const projectId = input.project_id ?? DEFAULT_GUEST_PROJECT_ID;
  if (!/^[0-9a-f-]{36}$/i.test(runId)
    || typeof input.notes !== "string"
    || input.notes.length > 2000
    || /[\u0000-\u0008\u000B\u000C\u000E-\u001F\u007F]/.test(input.notes)
    || !Array.isArray(input.tags)
    || input.tags.length > 10
    || input.tags.some((tag) => typeof tag !== "string" || tag.trim().length === 0 || tag.trim().length > 30 || /[\u0000-\u001F\u007F,]/.test(tag))
    || (projectId !== DEFAULT_GUEST_PROJECT_ID && !/^[0-9a-f-]{36}$/i.test(projectId))
    || (input.experiment_id !== undefined && !/^[0-9a-f-]{36}$/i.test(input.experiment_id))) {
    throw new Error("Run notes must be at most 2,000 characters and tags must be 1–30 characters, with at most 10 tags.");
  }
  const tagMap = new Map<string, string>();
  for (const tag of input.tags) {
    const trimmed = tag.trim();
    const normalized = trimmed.toLocaleLowerCase();
    if (!tagMap.has(normalized)) tagMap.set(normalized, trimmed);
  }
  const tags = [...tagMap.values()];
  return {
    schema_version: 1,
    run_id: runId,
    notes: input.notes,
    tags,
    project_id: projectId,
    ...(input.experiment_id ? { experiment_id: input.experiment_id } : {}),
    updated_at: new Date().toISOString(),
  };
}

function validateSavedRunForExport(run: GuestRunSnapshot): void {
  const allowedFields = new Set(["schema_version", "id", "created_at", "title", "config", "result", "provenance", "source_data", "byte_length"]);
  if (!run || typeof run !== "object" || Array.isArray(run) || Object.getPrototypeOf(run) !== Object.prototype
    || Object.keys(run).some((key) => !allowedFields.has(key))
    || run.schema_version !== GUEST_RUN_SCHEMA_VERSION
    || !/^[0-9a-f-]{36}$/i.test(run.id)
    || typeof run.created_at !== "string" || !Number.isFinite(Date.parse(run.created_at))
    || new Date(run.created_at).toISOString() !== run.created_at
    || typeof run.title !== "string" || !run.title.trim() || run.title !== run.title.trim() || run.title.length > 80
    || /[\u0000-\u001f\u007f]/.test(run.title)
    || !Number.isSafeInteger(run.byte_length) || run.byte_length < 0 || run.byte_length > GUEST_RUN_BYTES_LIMIT
    || run.byte_length !== estimateBytes({ ...run, byte_length: 0 })
    || !/^[0-9]+\.[0-9]+\.[0-9]+$/.test(run.provenance?.pyodide_version ?? "")
    || !/^[0-9]+\.[0-9]+\.[0-9]+$/.test(run.provenance?.python_version ?? "")
    || !/^[0-9]+\.[0-9]+\.[0-9]+(?:[a-z0-9.+-]+)?$/i.test(run.provenance?.numpy_version ?? "")
    || !/^[0-9]+\.[0-9]+\.[0-9]+(?:[a-z0-9.+-]+)?$/i.test(run.provenance?.scikit_learn_version ?? "")
    || !run.provenance) {
    throw new Error("This saved run has an unsupported snapshot manifest.");
  }
  createGuestRunSnapshot({
    title: run.title,
    config: run.config,
    result: run.result,
    provenance: run.provenance,
    source_data: run.source_data,
  } as unknown as CreateGuestRunInput);
}

function safeCsvCell(value: string | number): string {
  const raw = String(value);
  const safe = typeof value === "string" && /^[\uFEFF\u0000-\u0020]*[=+\-@]/.test(raw) ? `'${raw}` : raw;
  return /[",\r\n]/.test(safe) ? `"${safe.replaceAll('"', '""')}"` : safe;
}

export function guestRunRowsCsv(run: GuestRunSnapshot): string {
  validateSavedRunForExport(run);
  const csvCell = safeCsvCell;
  if (run.source_data && run.config.family === "classification" && run.config.dataset_name === "uploaded-csv" && "class_names" in run.config) {
    const uploadedConfig = run.config as GuestUploadedClassificationRunConfig;
    return [
      [...uploadedConfig.feature_names, uploadedConfig.target_name].map(csvCell).join(","),
      ...run.source_data.X.map((point, index) => [
        ...point.map(csvCell), csvCell(uploadedConfig.class_names[run.source_data!.y[index]]),
      ].join(",")),
      "",
    ].join("\n");
  }
  if (run.config.family === "classification" && run.config.dataset_name === "custom-points" && "source_y" in run.config && "class_names" in run.config) {
    const customConfig = run.config as GuestCustomPointsClassificationRunConfig;
    return [
      [...customConfig.feature_names, "class"].map(csvCell).join(","),
      ...customConfig.source_X.map((point, index) => [...point, customConfig.class_names[customConfig.source_y[index]]].map(csvCell).join(",")),
      "",
    ].join("\n");
  }
  if (run.config.family === "classification" && isLocalBuiltinClassificationDataset(run.config.dataset_name)) {
    const capability = localBuiltinClassificationCapability(run.config.dataset_name)!;
    const classNames = "viz_metadata" in run.result ? run.result.viz_metadata?.class_names : undefined;
    if (!Array.isArray(classNames) || classNames.some((name) => typeof name !== "string")) {
      throw new Error("The registered dataset run is missing its validated source class names.");
    }
    return [
      [...capability.featureNames.map((name) => `${name} (standardized)`), "class"].map(csvCell).join(","),
      ...run.result.points.X.map((point, index) => {
        const className = classNames[run.result.points.y[index]];
        if (typeof className !== "string") throw new Error("The registered dataset row has no matching source class name.");
        return [...point.map(csvCell), csvCell(className)].join(",");
      }),
      "",
    ].join("\n");
  }
  if (run.config.family === "clustering") {
    if (!("label_grid" in run.result) || !("metrics" in run.result)) throw new Error("The saved cluster output is invalid.");
    const clusterResult = run.result as GuestClusteringRunResult;
    return [
      "feature_1,feature_2,source_class_label,cluster_label",
      ...run.result.points.X.map((point, index) => [
        point[0], point[1], clusterResult.points.y[index], clusterResult.metrics.sample_cluster_labels[index],
      ].map(csvCell).join(",")),
      "",
    ].join("\n");
  }
  return [
    "feature_1,feature_2,target",
    ...run.result.points.X.map((point, index) => `${point[0]},${point[1]},${run.result.points.y[index]}`),
    "",
  ].join("\n");
}

/** Export only numeric diagnostics already recorded by the local worker.
 * An empty value means that the saved run did not record a defined value; it
 * is never replaced with a recomputed score or a fabricated zero.
 */
export function guestRunMetricsCsv(run: GuestRunSnapshot): string {
  validateSavedRunForExport(run);
  const csvCell = safeCsvCell;
  const rows: [string, string, string][] = [];

  if (run.config.family === "clustering") {
    if (!("metrics" in run.result)) throw new Error("The saved cluster metrics are missing.");
    const metrics = run.result.metrics;
    const entries: [string, string, number | undefined][] = [
      ["Silhouette coefficient", "unitless", metrics.silhouette],
      ["Davies–Bouldin index", "unitless", metrics.davies_bouldin],
      ["Calinski–Harabasz index", "unitless", metrics.calinski_harabasz],
    ];
    // The shared K-Means implementation is the only local clusterer that
    // records inertia; its feature-space sum of squared distances is not a
    // unitless quality score.
    if (run.config.algorithm === "kmeans") {
      entries.push(["K-Means inertia", "squared clustering-space units", metrics.inertia]);
    }
    for (const [name, unit, value] of entries) {
      rows.push([name, unit, value === undefined ? "" : String(value)]);
    }
  } else if (run.config.family === "dim-reduction" && "info" in run.result) {
    const info = run.result.info;
    const variance = info.explained_variance;
    if (Array.isArray(variance)) {
      variance.forEach((value, index) => {
        if (typeof value === "number" && Number.isFinite(value)) {
          const metricName = run.config.algorithm === "lda" ? "LDA discriminant variance ratio" : "PCA explained variance ratio";
          rows.push([`${metricName} · component ${index + 1}`, "proportion", String(value)]);
        }
      });
    }
    if (run.config.algorithm === "tsne" && typeof info.kl_divergence === "number" && Number.isFinite(info.kl_divergence)) {
      rows.push(["t-SNE KL divergence", "unitless", String(info.kl_divergence)]);
    }
    if (run.config.algorithm === "isomap" && typeof info.reconstruction_error === "number" && Number.isFinite(info.reconstruction_error)) {
      rows.push(["Isomap reconstruction error", "scikit-learn native diagnostic", String(info.reconstruction_error)]);
    }
  }
  if (rows.length === 0) {
    rows.push(["No measured metrics recorded for this run", "", ""]);
  }

  return [
    "metric,unit,value",
    ...rows.map((row) => row.map(csvCell).join(",")),
    "",
  ].join("\n");
}

export function guestRunGridCsv(run: GuestRunSnapshot): string {
  validateSavedRunForExport(run);
  if (run.config.family === "clustering") {
    if (!("label_grid" in run.result)) throw new Error("The saved cluster grid is invalid.");
    const { grid_bounds: bounds, label_grid: grid } = run.result;
    const resolution = run.config.resolution;
    const xAxis = Array.from({ length: resolution }, (_, index) => bounds.x_min + ((bounds.x_max - bounds.x_min) * index) / (resolution - 1));
    const yAxis = Array.from({ length: resolution }, (_, index) => bounds.y_min + ((bounds.y_max - bounds.y_min) * index) / (resolution - 1));
    return [
      "x,y,cluster_label",
      ...grid.flatMap((row, rowIndex) => row.map((label, colIndex) => `${xAxis[colIndex]},${yAxis[rowIndex]},${label}`)),
      "",
    ].join("\n");
  }
  if (run.config.family === "dim-reduction") {
    if (!("embedding" in run.result)) throw new Error("The saved dimensionality-reduction output is invalid.");
    const reductionResult = run.result as GuestDimReductionRunResult;
    return [
      "feature_1,feature_2,label,embedding_1,embedding_2",
      ...run.result.points.X.map((point, index) => [
        point[0], point[1], reductionResult.points.y[index], reductionResult.embedding[index][0], reductionResult.embedding[index][1],
      ].join(",")),
      "",
    ].join("\n");
  }
  if (!("grid_bounds" in run.result) || !("grid" in run.result)) throw new Error("The saved grid output is invalid.");
  const { grid_bounds: bounds, grid } = run.result;
  const resolution = run.config.resolution;
  const xAxis = Array.from({ length: resolution }, (_, index) => bounds.x_min + ((bounds.x_max - bounds.x_min) * index) / (resolution - 1));
  const yAxis = Array.from({ length: resolution }, (_, index) => bounds.y_min + ((bounds.y_max - bounds.y_min) * index) / (resolution - 1));
  const outputName = run.config.family === "classification"
    ? "class_names" in run.config && run.config.dataset_name === "uploaded-csv" && run.config.class_names.length > 2 ? "predicted_class_index" : "probability"
    : "prediction";
  const mappedConfig = "feature_names" in run.config ? run.config : null;
  const coordinateNames = mappedConfig
    ? run.config.dataset_name === "uploaded-csv" ? mappedConfig.feature_names.length > 2 ? ["PC1", "PC2"] : [`${mappedConfig.feature_names[0]}_standardized`, `${mappedConfig.feature_names[1]}_standardized`] : [`${mappedConfig.feature_names[0]}_standardized`, `${mappedConfig.feature_names[1]}_standardized`]
    : ["x", "y"];
  return [
    coordinateNames.map(safeCsvCell).join(",") + "," + safeCsvCell(outputName),
    ...grid.flatMap((row, rowIndex) => row.map((value, colIndex) => `${xAxis[colIndex]},${yAxis[rowIndex]},${value}`)),
    "",
  ].join("\n");
}

export function guestRunRequirements(run: GuestRunSnapshot): string {
  validateSavedRunForExport(run);
  return [
    `# Generated for Python ${run.provenance.python_version}`,
    `numpy==${run.provenance.numpy_version}`,
    `scikit-learn==${run.provenance.scikit_learn_version}`,
    "",
  ].join("\n");
}

export function guestRunPythonSource(run: GuestRunSnapshot): string {
  validateSavedRunForExport(run);
  const config = run.config as GuestClassificationRunConfig | GuestUploadedClassificationRunConfig | GuestCustomPointsClassificationRunConfig | GuestRegressionRunConfig | GuestClusteringRunConfig | GuestDimReductionRunConfig;
  const result = run.result as GuestClassificationRunResult | GuestRegressionRunResult | GuestClusteringRunResult | GuestDimReductionRunResult;
  if (config.family === "clustering") {
    if (!("label_grid" in result)) throw new Error("The saved clustering output is invalid.");
    const clusterResult = result as GuestClusteringRunResult;
    const h = config.hyperparameters;
    const modelCode = config.algorithm === "kmeans"
      ? `model = KMeans(n_clusters=${h.n_clusters}, random_state=42, n_init=10)`
      : config.algorithm === "gmm"
        ? `model = GaussianMixture(n_components=${h.n_clusters}, random_state=42)`
        : config.algorithm === "dbscan"
          ? `model = DBSCAN(eps=${h.eps ?? 0.5}, min_samples=${h.min_samples ?? 5})`
          : config.algorithm === "agglomerative"
            ? `model = AgglomerativeClustering(n_clusters=${h.n_clusters})`
            : `model = SpectralClustering(n_clusters=${h.n_clusters}, random_state=42, affinity="rbf")`;
    const gridCode = ["kmeans", "gmm"].includes(config.algorithm)
      ? "predicted_grid = model.predict(grid_points).reshape(xx.shape)"
      : "surrogate = KNeighborsClassifier(n_neighbors=5).fit(X, cluster_labels)\npredicted_grid = surrogate.predict(grid_points).reshape(xx.shape)";
    const imports = config.algorithm === "kmeans" ? "from sklearn.cluster import KMeans"
      : config.algorithm === "gmm" ? "from sklearn.mixture import GaussianMixture"
        : config.algorithm === "dbscan" ? "from sklearn.cluster import DBSCAN\nfrom sklearn.neighbors import KNeighborsClassifier"
          : config.algorithm === "agglomerative" ? "from sklearn.cluster import AgglomerativeClustering\nfrom sklearn.neighbors import KNeighborsClassifier"
            : "from sklearn.cluster import SpectralClustering\nfrom sklearn.neighbors import KNeighborsClassifier";
    return [
      `# Refit a saved Confluence ${config.algorithm} run and verify its partitions.`,
      `# Run ID: ${run.id} | dataset: ${config.dataset_name} | parameters: ${JSON.stringify(h)} | seed: ${config.seed}`,
      `# Source class labels are retained for context and are not used to fit ${config.algorithm} or align arbitrary cluster IDs.`,
      "import numpy as np",
      "from sklearn.metrics import adjusted_rand_score",
      imports,
      "",
      `X = np.asarray(${JSON.stringify(result.points.X)}, dtype=np.float64)`,
      `source_class_labels = np.asarray(${JSON.stringify(result.points.y)}, dtype=np.int64)`,
      `saved_cluster_labels = np.asarray(${JSON.stringify(clusterResult.metrics.sample_cluster_labels)}, dtype=np.int64)`,
      modelCode,
      "cluster_labels = model.fit_predict(X)",
      "sample_ari = adjusted_rand_score(saved_cluster_labels, cluster_labels)",
      "print(f'Sample partition adjusted Rand index: {sample_ari:.8f}')",
      "if sample_ari < 0.999:",
      "    raise AssertionError('The refitted sample partition differs from the saved run.')",
      `resolution = ${config.resolution}`,
      `x_axis = np.linspace(${JSON.stringify(clusterResult.grid_bounds.x_min)}, ${JSON.stringify(clusterResult.grid_bounds.x_max)}, resolution)`,
      `y_axis = np.linspace(${JSON.stringify(clusterResult.grid_bounds.y_min)}, ${JSON.stringify(clusterResult.grid_bounds.y_max)}, resolution)`,
      "xx, yy = np.meshgrid(x_axis, y_axis)",
      "grid_points = np.column_stack([xx.ravel(), yy.ravel()])",
      gridCode,
      `saved_grid = np.asarray(${JSON.stringify(clusterResult.label_grid)}, dtype=np.int64)`,
      "grid_ari = adjusted_rand_score(saved_grid.ravel(), predicted_grid.ravel())",
      "print(f'Prediction-grid partition adjusted Rand index: {grid_ari:.8f}')",
      "if grid_ari < 0.999:",
      "    raise AssertionError('The refitted prediction-grid partition differs from the saved run.')",
      `# Grid assignment semantics: ${clusterResult.metrics.grid_assignment}.`,
      "# Adjusted Rand index measures partition agreement after allowing arbitrary cluster-ID permutations; it is not a quality score.",
      "",
    ].join("\n");
  }
  if (config.family === "dim-reduction") {
    if (!("embedding" in result)) throw new Error("The saved dimensionality-reduction output is invalid.");
    const reductionResult = result as GuestDimReductionRunResult;
    const h = config.hyperparameters;
    const estimator = config.algorithm === "pca" ? "PCA(n_components=2, random_state=42)"
      : config.algorithm === "tsne" ? `TSNE(n_components=2, perplexity=${h.perplexity ?? 30}, random_state=42)`
        : config.algorithm === "isomap" ? `Isomap(n_components=2, n_neighbors=${h.n_neighbors ?? 5})`
          : config.algorithm === "lda" ? "LinearDiscriminantAnalysis(n_components=2)"
            : reductionResult.info.fallback === "PCA (UMAP not installed)" ? "PCA(n_components=2, random_state=42)"
              : `umap.UMAP(n_components=2, n_neighbors=${h.n_neighbors ?? 15}, random_state=42)`;
    const extraImports = config.algorithm === "tsne" ? "from sklearn.manifold import TSNE"
      : config.algorithm === "isomap" ? "from sklearn.manifold import Isomap"
        : config.algorithm === "lda" ? "from sklearn.discriminant_analysis import LinearDiscriminantAnalysis"
        : config.algorithm === "umap" && reductionResult.info.fallback !== "PCA (UMAP not installed)" ? "import umap" : "from sklearn.decomposition import PCA";
    const fit = config.algorithm === "lda" ? "embedding = model.fit_transform(X_scaled, y)" : "embedding = model.fit_transform(X_scaled)";
    return [
      "# Reproduce a saved Confluence dimensionality-reduction embedding.",
      `# Run ID: ${run.id} | algorithm: ${config.algorithm} | dataset: ${config.dataset_name} | seed: ${config.seed}`,
      "# StandardScaler is fitted on the complete displayed dataset, matching the descriptive visualization pipeline; this is not a held-out evaluation.",
      config.algorithm === "umap" && reductionResult.info.fallback === "PCA (UMAP not installed)" ? "# UMAP was unavailable in the browser runtime; this saved run explicitly used the shared-core PCA fallback." : "",
      "import numpy as np",
      "from sklearn.preprocessing import StandardScaler",
      extraImports,
      "",
      `X = np.asarray(${JSON.stringify(result.points.X)}, dtype=np.float64)`,
      `y = np.asarray(${JSON.stringify(result.points.y)}, dtype=np.int64)`,
      "X_scaled = StandardScaler().fit_transform(X)",
      `model = ${estimator}`,
      fit,
      `reference_embedding = np.asarray(${JSON.stringify(reductionResult.embedding)}, dtype=np.float64)`,
      "# Embedding coordinates may differ by sign or rotation. Check the rank ordering of pairwise distances rather than raw coordinates.",
      "def pairwise_distances(points):",
      "    left, right = np.triu_indices(points.shape[0], k=1)",
      "    return np.linalg.norm(points[left] - points[right], axis=1)",
      "def average_ranks(values):",
      "    order = np.argsort(values, kind='mergesort')",
      "    sorted_values = values[order]",
      "    ranks = np.empty(len(values), dtype=np.float64)",
      "    start = 0",
      "    while start < len(values):",
      "        end = start + 1",
      "        while end < len(values) and sorted_values[end] == sorted_values[start]:",
      "            end += 1",
      "        ranks[order[start:end]] = 0.5 * (start + end - 1) + 1",
      "        start = end",
      "    return ranks",
      "computed_ranks = average_ranks(pairwise_distances(embedding))",
      "reference_ranks = average_ranks(pairwise_distances(reference_embedding))",
      "distance_rank_correlation = float(np.corrcoef(computed_ranks, reference_ranks)[0, 1])",
      "print(f'Pairwise-distance rank correlation: {distance_rank_correlation:.8f}')",
      "if not np.isfinite(distance_rank_correlation) or distance_rank_correlation < 0.999:",
      "    raise AssertionError('Recomputed embedding differs from the saved pairwise-distance ordering (threshold 0.999).')",
      "",
    ].join("\n");
  }
  if (!("grid" in result)) throw new Error("The saved prediction grid is invalid.");
  const uploadedCsvConfig = config.family === "classification" && config.dataset_name === "uploaded-csv" ? config : null;
  const customPointsConfig = config.family === "classification" && config.dataset_name === "custom-points" ? config : null;
  // Snapshot validation has already enforced the per-algorithm parameter allowlist.
  const h = config.hyperparameters as Record<string, number>;
  const syntheticClassCount = config.family === "classification" && !uploadedCsvConfig && !customPointsConfig && isLocalSyntheticClassificationDataset(config.dataset_name)
    ? localSyntheticClassificationClassCount(config.dataset_name)
    : null;
  const builtinCapability = config.family === "classification" && isLocalBuiltinClassificationDataset(config.dataset_name)
    ? localBuiltinClassificationCapability(config.dataset_name)
    : null;
  const isMulticlass = (uploadedCsvConfig?.class_names.length ?? syntheticClassCount ?? builtinCapability?.classCount ?? 2) > 2;
  let estimator: string;
  let prediction: string;
  if (config.family === "classification") {
    const classifierEstimators: Record<string, string> = {
      "logistic-regression": `LogisticRegression(C=${h.C}, max_iter=1000, random_state=42)`,
      "gaussian-nb": `GaussianNB(var_smoothing=${h.var_smoothing})`,
      "decision-tree": `DecisionTreeClassifier(max_depth=${h.max_depth}, random_state=42)`,
      knn: `KNeighborsClassifier(n_neighbors=${h.n_neighbors})`,
      "rbf-svm": `SVC(C=${h.C}, kernel="rbf", probability=True, random_state=42)`,
      "linear-svm": `SVC(C=${h.C}, kernel="linear", probability=True, random_state=42)`,
      "poly-svm": `SVC(C=${h.C}, kernel="poly", degree=${h.degree}, probability=True, random_state=42)`,
      "random-forest": `RandomForestClassifier(n_estimators=${h.n_estimators}, random_state=42)`,
      "extra-trees": `ExtraTreesClassifier(n_estimators=${h.n_estimators}, random_state=42)`,
      adaboost: `AdaBoostClassifier(n_estimators=${h.n_estimators}, random_state=42)`,
      "gradient-boosting": `GradientBoostingClassifier(n_estimators=${h.n_estimators}, random_state=42)`,
      qda: `QuadraticDiscriminantAnalysis(reg_param=${h.reg_param})`,
      "gp-classifier": `GaussianProcessClassifier(kernel=RBF(${h.length_scale}), random_state=42, max_iter_predict=200)`,
      perceptron: `CalibratedClassifierCV(Perceptron(alpha=${h.alpha}, max_iter=1000, random_state=42), cv=3)`,
      mlp: `MLPClassifier(hidden_layer_sizes=(${h.hidden_layer_sizes},), max_iter=500, random_state=42)`,
    };
    estimator = classifierEstimators[config.algorithm];
    prediction = isMulticlass
      ? "model.classes_[np.argmax(model.predict_proba(grid_points), axis=1)].astype(np.float64)"
      : "model.predict_proba(grid_points)[:, 1]";
  } else {
    estimator = config.algorithm === "linear-regression" ? "LinearRegression()"
      : config.algorithm === "ridge" ? `Ridge(alpha=${h.alpha})`
        : config.algorithm === "lasso" ? `Lasso(alpha=${h.alpha}, max_iter=5000)`
          : config.algorithm === "elastic-net" ? `ElasticNet(alpha=${h.alpha}, l1_ratio=${h.l1_ratio}, max_iter=5000)`
            : config.algorithm === "svr-linear" ? `SVR(C=${h.C}, kernel="linear")`
              : config.algorithm === "svr-rbf" ? `SVR(C=${h.C}, kernel="rbf")`
                : config.algorithm === "svr-poly" ? `SVR(C=${h.C}, kernel="poly", degree=${h.degree})`
            : config.algorithm === "gaussian-process-regressor" ? `GaussianProcessRegressor(kernel=ConstantKernel(1.0) * RBF(1.0), alpha=${h.alpha}, random_state=42)`
              : config.algorithm === "mlp-regressor" ? `MLPRegressor(hidden_layer_sizes=(${h.hidden_layer_sizes},), max_iter=500, random_state=42)`
              : config.algorithm === "decision-tree-regressor" ? `DecisionTreeRegressor(max_depth=${h.max_depth}, random_state=42)`
                  : config.algorithm === "knn-regressor" ? `KNeighborsRegressor(n_neighbors=${h.n_neighbors})`
                    : config.algorithm === "random-forest-regressor" ? `RandomForestRegressor(n_estimators=${h.n_estimators}, random_state=42)`
                      : `GradientBoostingRegressor(n_estimators=${h.n_estimators}, random_state=42)`;
    prediction = config.algorithm === "gaussian-process-regressor" ? "model.predict(grid_points, return_std=True)" : "model.predict(grid_points)";
  }
  const imports = config.family === "classification"
    ? `from sklearn.calibration import CalibratedClassifierCV\nfrom sklearn.discriminant_analysis import QuadraticDiscriminantAnalysis\nfrom sklearn.ensemble import AdaBoostClassifier, ExtraTreesClassifier, GradientBoostingClassifier, RandomForestClassifier\nfrom sklearn.gaussian_process import GaussianProcessClassifier\nfrom sklearn.gaussian_process.kernels import RBF\nfrom sklearn.linear_model import LogisticRegression, Perceptron\nfrom sklearn.naive_bayes import GaussianNB\nfrom sklearn.neighbors import KNeighborsClassifier\nfrom sklearn.neural_network import MLPClassifier\nfrom sklearn.svm import SVC\nfrom sklearn.tree import DecisionTreeClassifier${uploadedCsvConfig || customPointsConfig ? "\nfrom sklearn.preprocessing import StandardScaler" + (uploadedCsvConfig && uploadedCsvConfig.feature_names.length > 2 ? "\nfrom sklearn.decomposition import PCA" : "") : ""}`
    : "from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor\nfrom sklearn.gaussian_process import GaussianProcessRegressor\nfrom sklearn.gaussian_process.kernels import ConstantKernel, RBF\nfrom sklearn.linear_model import ElasticNet, Lasso, LinearRegression, Ridge\nfrom sklearn.neighbors import KNeighborsRegressor\nfrom sklearn.neural_network import MLPRegressor\nfrom sklearn.svm import SVR\nfrom sklearn.tree import DecisionTreeRegressor";
  const inputSetup = uploadedCsvConfig
    ? [
      `X_raw = np.asarray(${JSON.stringify(run.source_data!.X)}, dtype=np.float64)`,
      `targets = np.asarray(${JSON.stringify(run.source_data!.y)}, dtype=np.int64)`,
      "X = StandardScaler().fit_transform(X_raw)",
      ...(uploadedCsvConfig.feature_names.length > 2 ? ["X = PCA(n_components=2, random_state=42).fit_transform(X)"] : []),
      ...(uploadedCsvConfig.algorithm === "logistic-regression" && uploadedCsvConfig.feature_names.length === 2 ? ["X = StandardScaler().fit_transform(X)"] : []),
      `np.testing.assert_allclose(X, np.asarray(${JSON.stringify(result.points.X)}, dtype=np.float64), rtol=1e-7, atol=1e-8)`,
    ]
    : customPointsConfig
      ? [
        `X_raw = np.asarray(${JSON.stringify(customPointsConfig.source_X)}, dtype=np.float64)`,
        `targets = np.asarray(${JSON.stringify(customPointsConfig.source_y)}, dtype=np.int64)`,
        "X = StandardScaler().fit_transform(X_raw)",
        ...(customPointsConfig.algorithm === "logistic-regression" ? ["X = StandardScaler().fit_transform(X)"] : []),
        `np.testing.assert_allclose(X, np.asarray(${JSON.stringify(result.points.X)}, dtype=np.float64), rtol=1e-7, atol=1e-8)`,
      ]
    : [
      `X = np.asarray(${JSON.stringify(result.points.X)}, dtype=np.float64)`,
      `targets = np.asarray(${JSON.stringify(result.points.y)}, dtype=np.float64)`,
      ...(builtinCapability ? [`# Registered scikit-learn ${config.dataset_name} rows; plotted ${builtinCapability.featureNames.join(" and ")} values are retained exactly from the deterministic local sample.`] : []),
      ...(config.family === "regression" && config.dataset_name !== "sine"
        ? ["# Bundled Diabetes rows are shown as standardized BMI/S5 features or as all-feature standardized PCA coordinates in this saved run."]
        : []),
    ];
  return [
    "# Refit and verify one immutable Confluence guest run.",
    "# Install pinned dependencies with: python -m pip install -r confluence-guest-run.requirements.txt",
    uploadedCsvConfig ? "# Uploaded CSV inputs are the retained mapped raw rows; recorded scaling and any PCA projection are reapplied below." : customPointsConfig ? "# Hand-drawn inputs are retained exactly; the worker's recorded standardization is reapplied below." : "# Features are the exact 2D values used by the browser worker after its recorded preprocessing.",
    `# Run ID: ${run.id} | Saved: ${new Date(run.created_at).toISOString()} | Algorithm: ${config.algorithm} | Family: ${config.family}`,
    `# Dataset: ${config.dataset_name} | Seed: ${config.seed} | Engine: ${run.provenance.engine} | Pyodide: ${run.provenance.pyodide_version} | Python: ${run.provenance.python_version}`,
    ...(uploadedCsvConfig ? [
      `# Source CSV SHA-256: ${uploadedCsvConfig.source_sha256} | Features: ${JSON.stringify(uploadedCsvConfig.feature_names)} | Target: ${JSON.stringify(uploadedCsvConfig.target_name)} | Classes: ${JSON.stringify(uploadedCsvConfig.class_names)}`,
      `# Mapped complete rows: ${uploadedCsvConfig.n_samples} / ${uploadedCsvConfig.source_row_count}; incomplete mapped rows excluded: ${uploadedCsvConfig.excluded_row_count}.`,
      ...(uploadedCsvConfig.feature_names.length > 2
        ? ["# The two plotted coordinates are a descriptive PCA projection fitted on all included rows; this is not a holdout evaluation."]
        : ["# The companion rows CSV retains the mapped raw rows; this notebook reapplies the recorded StandardScaler pipeline."]),
      ...(uploadedCsvConfig.feature_names.length > 2 ? ["# The notebook refits StandardScaler and two-component PCA on all included rows."] : []),
      ...(uploadedCsvConfig.algorithm === "logistic-regression" && uploadedCsvConfig.feature_names.length === 2 ? ["# Logistic visualization preserves the existing two-pass StandardScaler behavior."] : []),
    ] : []),
    ...(customPointsConfig ? [`# Custom point editor classes: ${JSON.stringify(customPointsConfig.class_names)} | source points retained: ${customPointsConfig.n_samples}.`] : []),
    ...(builtinCapability && result.viz_metadata?.class_names
      ? [`# Registered scikit-learn ${config.dataset_name} target mapping for observed sample labels: ${JSON.stringify(Object.fromEntries(result.viz_metadata.class_names.map((name, label) => [label, name])))}.`]
      : []),
    `# NumPy: ${run.provenance.numpy_version} | scikit-learn: ${run.provenance.scikit_learn_version} | ml-core SHA-256: ${run.provenance.ml_core_sha256}`,
    "import numpy as np",
    imports,
    "",
    ...inputSetup,
    `resolution = ${config.resolution}`,
    `x_axis = np.linspace(${JSON.stringify(result.grid_bounds.x_min)}, ${JSON.stringify(result.grid_bounds.x_max)}, resolution)`,
    `y_axis = np.linspace(${JSON.stringify(result.grid_bounds.y_min)}, ${JSON.stringify(result.grid_bounds.y_max)}, resolution)`,
    "xx, yy = np.meshgrid(x_axis, y_axis)",
    "grid_points = np.column_stack([xx.ravel(), yy.ravel()])",
    `model = ${estimator}`,
    "model.fit(X, targets)",
    ...(config.family === "regression" && config.algorithm === "gaussian-process-regressor"
      ? [`prediction, predictive_std = ${prediction}`, "prediction_grid = prediction.reshape(xx.shape)", "predictive_std_grid = predictive_std.reshape(xx.shape)"]
      : [`prediction_grid = ${prediction}.reshape(xx.shape)`]),
    `reference_grid = np.asarray(${JSON.stringify(result.grid)}, dtype=np.float64)`,
    "max_absolute_difference = float(np.max(np.abs(prediction_grid - reference_grid)))",
    "print(f\"Maximum absolute prediction-grid difference: {max_absolute_difference:.8g}\")",
    "# Documented cross-runtime tolerance: rtol=1e-5, atol=1e-6.",
    "np.testing.assert_allclose(prediction_grid, reference_grid, rtol=1e-5, atol=1e-6)",
    ...(config.family === "regression" && config.algorithm === "gaussian-process-regressor" && (result as GuestRegressionRunResult).uncertainty_grid
      ? [`reference_uncertainty_grid = np.asarray(${JSON.stringify((result as GuestRegressionRunResult).uncertainty_grid)}, dtype=np.float64)`, "np.testing.assert_allclose(predictive_std_grid, reference_uncertainty_grid, rtol=1e-5, atol=1e-6)"]
      : []),
    "print(\"Recomputed grid agrees with the saved run within tolerance.\")",
    "",
  ].join("\n");
}

export function guestRunNotebook(run: GuestRunSnapshot): string {
  const source = guestRunPythonSource(run);
  const dependencies = guestRunRequirements(run).trim().replaceAll("\n", ", ");
  const reproductionNote = run.config.family === "dim-reduction"
    ? "This notebook refits the recorded reducer to the exact retained two-feature input rows. Since embedding coordinates can flip or rotate without changing the embedding geometry, it compares pairwise-distance rank ordering instead of raw coordinates. The saved code requires rank correlation of at least 0.999. This verifies a reproducible structure; it is not a clustering score, accuracy metric, or proof of semantic quality."
    : run.config.family === "clustering"
      ? `This notebook refits ${run.config.algorithm} to the retained feature rows and compares sample and prediction-grid partitions using adjusted Rand index. Cluster identifiers are arbitrary, so this agreement measure accounts for label permutations. Grid semantics: ${"label_grid" in run.result ? run.result.metrics.grid_assignment : "unavailable"}. It is not a quality score. Source class labels are retained for context but are not used to fit the clusterer or match cluster identifiers.`
    : "This notebook fits the saved estimator to the retained run data, recreates the original prediction grid, and checks it against the saved grid. For an uploaded CSV, it reapplies the recorded StandardScaler and, when used, two-component PCA steps to the retained mapped raw rows; PCA is fitted on all included rows for a descriptive view, not a holdout evaluation. For other runs it uses the plotted feature values. The comparison uses rtol=1e-5 and atol=1e-6 to allow small cross-runtime floating-point differences. This verifies the saved computation; it is not a quality metric or held-out evaluation.";
  const markdown = [
    "# Reproduce a Confluence guest run",
    "",
    `Run ID: ${run.id}  `,
    `Saved: ${run.created_at}  `,
    `Model: ${run.config.algorithm} on ${run.config.dataset_name}`,
    `Seed: ${run.config.seed}; originally computed by ${run.provenance.engine} with Pyodide ${run.provenance.pyodide_version}, Python ${run.provenance.python_version}, NumPy ${run.provenance.numpy_version}, scikit-learn ${run.provenance.scikit_learn_version}, and ml-core SHA-256 ${run.provenance.ml_core_sha256}.`,
    "",
    `Dependencies: ${dependencies}`,
    "",
    reproductionNote,
    "",
    "Save the companion requirements file beside this notebook and install it in your own Python environment. Notebook cells execute only when you choose to run them locally.",
  ].join("\n");
  return JSON.stringify({
    cells: [
      { cell_type: "markdown", metadata: {}, source: markdown.split("\n").map((line) => line + "\n") },
      { cell_type: "code", execution_count: null, metadata: {}, outputs: [], source: source.split("\n").map((line) => line + "\n") },
    ],
    metadata: {
      kernelspec: { display_name: "Python 3", language: "python", name: "python3" },
      language_info: { name: "python", version: run.provenance.python_version },
    },
    nbformat: 4,
    nbformat_minor: 5,
  }, null, 2);
}

function openDatabase(): Promise<IDBDatabase> {
  if (typeof indexedDB === "undefined") {
    return Promise.reject(new Error("This browser does not provide IndexedDB storage."));
  }
  return new Promise((resolve, reject) => {
    const request = indexedDB.open(DB_NAME, DB_VERSION);
    let settled = false;
    const fail = (error: unknown) => {
      if (settled) return;
      settled = true;
      reject(error);
    };
    request.onupgradeneeded = () => {
      if (settled) {
        request.transaction?.abort();
        return;
      }
      const db = request.result;
      if (!db.objectStoreNames.contains(STORE_NAME)) {
        const store = db.createObjectStore(STORE_NAME, { keyPath: "id" });
        store.createIndex("created_at", "created_at", { unique: false });
      }
      if (!db.objectStoreNames.contains(ANNOTATION_STORE_NAME)) {
        db.createObjectStore(ANNOTATION_STORE_NAME, { keyPath: "run_id" });
      }
      if (!db.objectStoreNames.contains(WORKSPACE_STORE_NAME)) {
        db.createObjectStore(WORKSPACE_STORE_NAME, { keyPath: "key" });
      }
      if (!db.objectStoreNames.contains(PROJECT_STORE_NAME)) {
        db.createObjectStore(PROJECT_STORE_NAME, { keyPath: "id" });
      }
      if (!db.objectStoreNames.contains(LINEAGE_STORE_NAME)) {
        db.createObjectStore(LINEAGE_STORE_NAME, { keyPath: "run_id" });
      }
      if (!db.objectStoreNames.contains(DRAFT_STORE_NAME)) {
        db.createObjectStore(DRAFT_STORE_NAME, { keyPath: "id" });
      }
      if (!db.objectStoreNames.contains(SYNC_OUTBOX_STORE_NAME)) {
        db.createObjectStore(SYNC_OUTBOX_STORE_NAME, { keyPath: "project_id" });
      }
      if (!db.objectStoreNames.contains(EXPERIMENT_STORE_NAME)) {
        const experiments = db.createObjectStore(EXPERIMENT_STORE_NAME, { keyPath: "id" });
        experiments.createIndex("project_id", "project_id", { unique: false });
      }
      if (!db.objectStoreNames.contains(LAB_ARTIFACT_STORE_NAME)) {
        const artifacts = db.createObjectStore(LAB_ARTIFACT_STORE_NAME, { keyPath: "id" });
        artifacts.createIndex("project_id", "project_id", { unique: false });
        artifacts.createIndex("created_at", "created_at", { unique: false });
      }
    };
    request.onsuccess = () => {
      const db = request.result;
      if (settled) {
        db.close();
        return;
      }
      settled = true;
      db.onversionchange = () => db.close();
      resolve(db);
    };
    request.onerror = () => fail(actionableGuestStorageError(request.error ?? new Error("Could not open local guest storage."), "Could not open local guest storage."));
    request.onblocked = () => fail(new Error("Guest storage is open in another tab. Close older Confluence tabs and retry."));
  });
}

export async function listGuestRunLineage(): Promise<Record<string, GuestRunLineage>> {
  const db = await openDatabase();
  return new Promise((resolve, reject) => {
    const tx = db.transaction(LINEAGE_STORE_NAME, "readonly");
    const request = tx.objectStore(LINEAGE_STORE_NAME).getAll();
    request.onsuccess = () => {
      const valid: [string, GuestRunLineage][] = [];
      for (const saved of request.result as GuestRunLineage[]) {
        if (!saved || typeof saved !== "object" || saved.schema_version !== 1 || !Number.isFinite(Date.parse(saved.created_at))) continue;
        try {
          valid.push([saved.run_id, { ...createGuestRunLineage(saved.run_id, saved.parent_run_id), created_at: saved.created_at }]);
        } catch {
          // A malformed local lineage reference is ignored rather than rendered as a tree edge.
        }
      }
      resolve(Object.fromEntries(valid));
    };
    request.onerror = () => reject(actionableGuestStorageError(request.error ?? new Error("Could not read guest run lineage."), "Could not read guest run lineage."));
    tx.oncomplete = () => db.close();
    tx.onerror = () => reject(actionableGuestTransactionError(null, tx.error, "Could not read guest run lineage."));
  });
}

export async function listGuestSyncOutbox(): Promise<GuestSyncOutboxEntry[]> {
  const db = await openDatabase();
  return new Promise((resolve, reject) => {
    const tx = db.transaction(SYNC_OUTBOX_STORE_NAME, "readonly");
    const request = tx.objectStore(SYNC_OUTBOX_STORE_NAME).getAll();
    request.onsuccess = () => resolve((request.result as GuestSyncOutboxEntry[]).filter((entry) => entry?.schema_version === 1
      && (entry.project_id === DEFAULT_GUEST_PROJECT_ID || /^[0-9a-f-]{36}$/i.test(entry.project_id))
      && typeof entry.project_name === "string" && entry.project_name.length > 0 && entry.project_name.length <= 60
      && Array.isArray(entry.run_ids) && entry.run_ids.length <= GUEST_RUN_LIMIT
      && entry.run_ids.every((id) => /^[0-9a-f-]{36}$/i.test(id))));
    request.onerror = () => reject(actionableGuestStorageError(request.error ?? new Error("Could not read the local sync outbox."), "Could not read the local sync outbox."));
    tx.oncomplete = () => db.close();
    tx.onerror = () => reject(actionableGuestTransactionError(null, tx.error, "Could not read the local sync outbox."));
  });
}

/** Persist an explicit user-requested upload intent by run ID; private payloads remain in the local run store. */
export async function queueGuestSync(project: GuestProject, runIds: string[]): Promise<GuestSyncOutboxEntry> {
  const entry = createGuestSyncOutboxEntry(project, runIds);
  const db = await openDatabase();
  return new Promise((resolve, reject) => {
    const tx = db.transaction([SYNC_OUTBOX_STORE_NAME, PROJECT_STORE_NAME], "readwrite");
    const outboxStore = tx.objectStore(SYNC_OUTBOX_STORE_NAME);
    const allOutbox = outboxStore.getAll();
    const projectLookup = project.id === DEFAULT_GUEST_PROJECT_ID ? null : tx.objectStore(PROJECT_STORE_NAME).get(project.id);
    let projectExists = project.id === DEFAULT_GUEST_PROJECT_ID;
    let projectReady = projectExists;
    let entries: GuestSyncOutboxEntry[] | null = null;
    let committed = false;
    let failure: Error | null = null;
    const commit = () => {
      if (committed || entries === null || !projectReady) return;
      committed = true;
      if (!projectExists) {
        failure = new Error("The selected local project no longer exists. Refresh the workspace before syncing.");
        tx.abort();
        return;
      }
      const next = [...entries.filter((saved) => saved.project_id !== project.id), entry];
      if (next.length > 11 || next.reduce((sum, item) => sum + estimateBytes(item), 0) > GUEST_SYNC_OUTBOX_BYTES_LIMIT) {
        failure = new Error("The local sync outbox reached its small metadata limit. Complete or clear pending syncs before queueing more.");
        tx.abort();
        return;
      }
      outboxStore.put(entry);
    };
    allOutbox.onsuccess = () => { entries = allOutbox.result as GuestSyncOutboxEntry[]; commit(); };
    allOutbox.onerror = () => { failure = allOutbox.error ?? new Error("Could not check the local sync outbox size."); tx.abort(); };
    if (projectLookup) {
      projectLookup.onsuccess = () => { projectExists = Boolean(projectLookup.result); projectReady = true; commit(); };
      projectLookup.onerror = () => { failure = projectLookup.error ?? new Error("Could not verify the local project."); tx.abort(); };
    } else commit();
    tx.oncomplete = () => { db.close(); resolve(entry); };
    tx.onabort = () => { db.close(); reject(actionableGuestTransactionError(failure, tx.error, "Could not queue the explicit workspace sync.")); };
    tx.onerror = () => { db.close(); reject(actionableGuestTransactionError(failure, tx.error, "Could not queue the explicit workspace sync.")); };
  });
}

export async function removeGuestSyncOutbox(projectId: string): Promise<void> {
  const db = await openDatabase();
  return new Promise((resolve, reject) => {
    const tx = db.transaction(SYNC_OUTBOX_STORE_NAME, "readwrite");
    tx.objectStore(SYNC_OUTBOX_STORE_NAME).delete(projectId);
    tx.oncomplete = () => { db.close(); resolve(); };
    tx.onabort = () => { db.close(); reject(actionableGuestTransactionError(null, tx.error, "Could not clear the local sync outbox entry.")); };
    tx.onerror = () => { db.close(); reject(actionableGuestTransactionError(null, tx.error, "Could not clear the local sync outbox entry.")); };
  });
}

export async function clearGuestSyncOutbox(): Promise<void> {
  const db = await openDatabase();
  return new Promise((resolve, reject) => {
    const tx = db.transaction(SYNC_OUTBOX_STORE_NAME, "readwrite");
    tx.objectStore(SYNC_OUTBOX_STORE_NAME).clear();
    tx.oncomplete = () => { db.close(); resolve(); };
    tx.onabort = () => { db.close(); reject(actionableGuestTransactionError(null, tx.error, "Could not clear pending local sync intents.")); };
    tx.onerror = () => { db.close(); reject(actionableGuestTransactionError(null, tx.error, "Could not clear pending local sync intents.")); };
  });
}

export async function listGuestRunDrafts(): Promise<GuestRunDraft[]> {
  const db = await openDatabase();
  return new Promise((resolve, reject) => {
    const tx = db.transaction([DRAFT_STORE_NAME, STORE_NAME, ANNOTATION_STORE_NAME], "readwrite");
    const request = tx.objectStore(DRAFT_STORE_NAME).getAll();
    const runsRequest = tx.objectStore(STORE_NAME).getAll();
    const annotationsRequest = tx.objectStore(ANNOTATION_STORE_NAME).getAll();
    let storedDrafts: GuestRunDraft[] | null = null;
    let storedRuns: GuestRunSnapshot[] | null = null;
    let storedAnnotations: GuestRunAnnotation[] | null = null;
    let normalizedDrafts: GuestRunDraft[] | null = null;
    const resolveIfReady = () => {
      if (storedDrafts === null || storedRuns === null || storedAnnotations === null) return;
      const runIds = new Set(storedRuns.map((run) => run.id));
      const projectByRun = new Map(storedAnnotations.map((annotation) => [annotation.run_id, annotation.project_id ?? DEFAULT_GUEST_PROJECT_ID]));
      const valid: GuestRunDraft[] = [];
      for (const saved of storedDrafts) {
        const migrated = migrateGuestRunDraftRecord(saved);
        if (migrated.status !== "ready") continue;
        const draft = migrated.draft;
        if (!runIds.has(draft.parent_run_id)
          || (projectByRun.get(draft.parent_run_id) ?? DEFAULT_GUEST_PROJECT_ID) !== draft.project_id) continue;
        if (migrated.migrated) tx.objectStore(DRAFT_STORE_NAME).put(draft);
        valid.push(draft);
      }
      normalizedDrafts = valid.sort((left, right) => right.updated_at.localeCompare(left.updated_at));
    };
    request.onsuccess = () => { storedDrafts = request.result as GuestRunDraft[]; resolveIfReady(); };
    runsRequest.onsuccess = () => { storedRuns = runsRequest.result as GuestRunSnapshot[]; resolveIfReady(); };
    annotationsRequest.onsuccess = () => { storedAnnotations = annotationsRequest.result as GuestRunAnnotation[]; resolveIfReady(); };
    request.onerror = () => reject(actionableGuestStorageError(request.error ?? new Error("Could not read guest drafts."), "Could not read guest drafts."));
    runsRequest.onerror = () => reject(actionableGuestStorageError(runsRequest.error ?? new Error("Could not verify draft parent runs."), "Could not verify draft parent runs."));
    annotationsRequest.onerror = () => reject(actionableGuestStorageError(annotationsRequest.error ?? new Error("Could not verify draft project metadata."), "Could not verify draft project metadata."));
    tx.oncomplete = () => {
      db.close();
      if (normalizedDrafts) resolve(normalizedDrafts);
    };
    tx.onerror = () => { db.close(); reject(actionableGuestTransactionError(null, tx.error, "Could not read guest drafts.")); };
    tx.onabort = () => { db.close(); reject(actionableGuestTransactionError(null, tx.error, "Could not read guest drafts.")); };
  });
}

/** Return unsupported records intact so a caller can offer a JSON recovery download. */
export async function listGuestRunDraftRecoveryRecords(): Promise<GuestRunDraftRecoveryRecord[]> {
  const db = await openDatabase();
  return new Promise((resolve, reject) => {
    const tx = db.transaction([DRAFT_STORE_NAME, STORE_NAME, ANNOTATION_STORE_NAME], "readonly");
    const draftsRequest = tx.objectStore(DRAFT_STORE_NAME).getAll();
    const runsRequest = tx.objectStore(STORE_NAME).getAll();
    const annotationsRequest = tx.objectStore(ANNOTATION_STORE_NAME).getAll();
    let drafts: unknown[] | null = null;
    let runs: GuestRunSnapshot[] | null = null;
    let annotations: GuestRunAnnotation[] | null = null;
    let recoveries: GuestRunDraftRecoveryRecord[] | null = null;
    const inspect = () => {
      if (drafts === null || runs === null || annotations === null) return;
      const runIds = new Set(runs.map((run) => run.id));
      const projectByRun = new Map(annotations.map((annotation) => [annotation.run_id, annotation.project_id ?? DEFAULT_GUEST_PROJECT_ID]));
      recoveries = [];
      for (const record of drafts) {
        const migrated = migrateGuestRunDraftRecord(record);
        if (migrated.status === "unsupported") {
          recoveries.push(migrated.recovery);
          continue;
        }
        const { draft } = migrated;
        if (!runIds.has(draft.parent_run_id)) {
          recoveries.push({ id: draft.id, title: draft.title, reason: "The saved parent run is missing from this workspace.", raw: record });
        } else if ((projectByRun.get(draft.parent_run_id) ?? DEFAULT_GUEST_PROJECT_ID) !== draft.project_id) {
          recoveries.push({ id: draft.id, title: draft.title, reason: "The saved parent run belongs to a different project.", raw: record });
        }
      }
    };
    draftsRequest.onsuccess = () => { drafts = draftsRequest.result as unknown[]; inspect(); };
    runsRequest.onsuccess = () => { runs = runsRequest.result as GuestRunSnapshot[]; inspect(); };
    annotationsRequest.onsuccess = () => { annotations = annotationsRequest.result as GuestRunAnnotation[]; inspect(); };
    draftsRequest.onerror = () => reject(actionableGuestStorageError(draftsRequest.error ?? new Error("Could not read recoverable guest drafts."), "Could not read recoverable guest drafts."));
    runsRequest.onerror = () => reject(actionableGuestStorageError(runsRequest.error ?? new Error("Could not inspect draft parent runs."), "Could not inspect draft parent runs."));
    annotationsRequest.onerror = () => reject(actionableGuestStorageError(annotationsRequest.error ?? new Error("Could not inspect draft project metadata."), "Could not inspect draft project metadata."));
    tx.oncomplete = () => {
      db.close();
      if (recoveries) resolve(recoveries);
    };
    tx.onerror = () => { db.close(); reject(actionableGuestTransactionError(null, tx.error, "Could not inspect recoverable guest drafts.")); };
    tx.onabort = () => { db.close(); reject(actionableGuestTransactionError(null, tx.error, "Could not inspect recoverable guest drafts.")); };
  });
}

export async function saveGuestRunDraft(draft: GuestRunDraft): Promise<GuestRunDraft> {
  const normalized = migrateGuestRunDraftRecord(draft);
  if (normalized.status !== "ready") {
    throw new Error("This guest draft has an unsupported schema. Export its original JSON and create a new supported draft to continue.");
  }
  draft = normalized.draft;
  validateGuestRunConfig(draft.config);
  if (draft.schema_version !== GUEST_RUN_DRAFT_SCHEMA_VERSION || draft.module_id !== GUEST_RUN_CONFIG_MODULE_ID
    || draft.config_schema_version !== GUEST_RUN_CONFIG_SCHEMA_VERSION
    || !/^[0-9a-f-]{36}$/i.test(draft.id)
    || (draft.project_id !== DEFAULT_GUEST_PROJECT_ID && !/^[0-9a-f-]{36}$/i.test(draft.project_id))
    || !/^[0-9a-f-]{36}$/i.test(draft.parent_run_id)
    || typeof draft.title !== "string" || !draft.title.trim() || draft.title.trim().length > 80
    || /[\u0000-\u001F\u007F]/.test(draft.title)
    || !Number.isFinite(Date.parse(draft.created_at))) {
    throw new Error("This local draft is malformed or outside the supported workspace contract.");
  }
  const db = await openDatabase();
  return new Promise((resolve, reject) => {
    const tx = db.transaction([DRAFT_STORE_NAME, STORE_NAME, ANNOTATION_STORE_NAME, PROJECT_STORE_NAME, LINEAGE_STORE_NAME, LAB_ARTIFACT_STORE_NAME], "readwrite");
    const draftsStore = tx.objectStore(DRAFT_STORE_NAME);
    const savedDraftLookup = draftsStore.get(draft.id);
    const allDraftsLookup = draftsStore.getAll();
    const runsStore = tx.objectStore(STORE_NAME);
    const parentLookup = runsStore.get(draft.parent_run_id);
    const parentAnnotationLookup = tx.objectStore(ANNOTATION_STORE_NAME).get(draft.parent_run_id);
    const allRunsLookup = runsStore.getAll();
    const allAnnotationsLookup = tx.objectStore(ANNOTATION_STORE_NAME).getAll();
    const allLineageLookup = tx.objectStore(LINEAGE_STORE_NAME).getAll();
    const allArtifactsLookup = tx.objectStore(LAB_ARTIFACT_STORE_NAME).getAll();
    const projectLookup = draft.project_id === DEFAULT_GUEST_PROJECT_ID ? null : tx.objectStore(PROJECT_STORE_NAME).get(draft.project_id);
    const now = new Date().toISOString();
    let savedDraft: GuestRunDraft | undefined;
    let savedDraftReady = false;
    let existingDrafts: GuestRunDraft[] | null = null;
    let existingRuns: GuestRunSnapshot[] | null = null;
    let existingAnnotations: GuestRunAnnotation[] | null = null;
    let existingLineage: GuestRunLineage[] | null = null;
    let existingArtifacts: GuestLabArtifactRecord[] | null = null;
    let parentExists: boolean | null = null;
    let parentProjectId = DEFAULT_GUEST_PROJECT_ID;
    let projectExists: boolean | null = draft.project_id === DEFAULT_GUEST_PROJECT_ID;
    let failure: Error | null = null;
    let committed = false;
    const commitIfReady = () => {
      if (!savedDraftReady || committed || existingDrafts === null || existingRuns === null || existingAnnotations === null
        || existingLineage === null || existingArtifacts === null || parentExists === null || projectExists === null) return;
      if (!projectExists) {
        failure = new Error("This guest project no longer exists. Refresh before saving the draft.");
        tx.abort();
        return;
      }
      if (!parentExists || parentProjectId !== draft.project_id) {
        failure = new Error("The draft parent must be a saved run in the same guest project.");
        tx.abort();
        return;
      }
      if (savedDraft && (savedDraft.project_id !== draft.project_id || savedDraft.parent_run_id !== draft.parent_run_id)) {
        failure = new Error("A saved draft keeps its original project and parent run.");
        tx.abort();
        return;
      }
      if (!savedDraft && existingDrafts.length >= GUEST_DRAFT_LIMIT) {
        failure = new Error(`Guest workspace already has ${GUEST_DRAFT_LIMIT} drafts. Delete an unused draft before creating another.`);
        tx.abort();
        return;
      }
      const updated = {
        ...draft,
        title: draft.title.trim(),
        created_at: savedDraft?.created_at ?? draft.created_at,
        updated_at: now,
      } satisfies GuestRunDraft;
      const usedBytes = estimateGuestWorkspaceBytes(
        existingRuns,
        existingAnnotations,
        existingLineage,
        existingDrafts.filter((item) => item.id !== draft.id),
        [],
        existingArtifacts,
      );
      if (usedBytes + estimateBytes(updated) > GUEST_WORKSPACE_BYTES_LIMIT) {
        failure = new Error("Guest history reached its 10 MB storage budget. Export a run or clear local workspace data before saving this draft.");
        tx.abort();
        return;
      }
      committed = true;
      draftsStore.put(updated);
      savedDraft = updated;
    };
    savedDraftLookup.onsuccess = () => { savedDraft = savedDraftLookup.result as GuestRunDraft | undefined; savedDraftReady = true; commitIfReady(); };
    savedDraftLookup.onerror = () => { failure = savedDraftLookup.error ?? new Error("Could not inspect the saved draft."); tx.abort(); };
    allDraftsLookup.onsuccess = () => { existingDrafts = allDraftsLookup.result as GuestRunDraft[]; commitIfReady(); };
    allDraftsLookup.onerror = () => { failure = allDraftsLookup.error ?? new Error("Could not inspect guest drafts."); tx.abort(); };
    parentLookup.onsuccess = () => { parentExists = Boolean(parentLookup.result); commitIfReady(); };
    parentLookup.onerror = () => { failure = parentLookup.error ?? new Error("Could not find the draft parent run."); tx.abort(); };
    parentAnnotationLookup.onsuccess = () => {
      const annotation = parentAnnotationLookup.result as GuestRunAnnotation | undefined;
      parentProjectId = annotation?.project_id ?? DEFAULT_GUEST_PROJECT_ID;
      commitIfReady();
    };
    parentAnnotationLookup.onerror = () => { failure = parentAnnotationLookup.error ?? new Error("Could not verify the draft parent project."); tx.abort(); };
    allRunsLookup.onsuccess = () => { existingRuns = allRunsLookup.result as GuestRunSnapshot[]; commitIfReady(); };
    allRunsLookup.onerror = () => { failure = allRunsLookup.error ?? new Error("Could not inspect guest runs."); tx.abort(); };
    allAnnotationsLookup.onsuccess = () => { existingAnnotations = allAnnotationsLookup.result as GuestRunAnnotation[]; commitIfReady(); };
    allAnnotationsLookup.onerror = () => { failure = allAnnotationsLookup.error ?? new Error("Could not inspect guest run metadata."); tx.abort(); };
    allLineageLookup.onsuccess = () => { existingLineage = allLineageLookup.result as GuestRunLineage[]; commitIfReady(); };
    allLineageLookup.onerror = () => { failure = allLineageLookup.error ?? new Error("Could not inspect guest run lineage."); tx.abort(); };
    allArtifactsLookup.onsuccess = () => { existingArtifacts = allArtifactsLookup.result as GuestLabArtifactRecord[]; commitIfReady(); };
    allArtifactsLookup.onerror = () => { failure = allArtifactsLookup.error ?? new Error("Could not inspect saved lab artifacts."); tx.abort(); };
    if (projectLookup) {
      projectLookup.onsuccess = () => { projectExists = Boolean(projectLookup.result); commitIfReady(); };
      projectLookup.onerror = () => { failure = projectLookup.error ?? new Error("Could not verify the guest project."); tx.abort(); };
    }
    tx.oncomplete = () => { db.close(); resolve(savedDraft!); };
    tx.onabort = () => { db.close(); reject(actionableGuestTransactionError(failure, tx.error, "Could not save the guest draft.")); };
    tx.onerror = () => { db.close(); reject(actionableGuestTransactionError(failure, tx.error, "Could not save the guest draft.")); };
  });
}

export async function deleteGuestRunDraft(draftId: string): Promise<void> {
  if (!/^[0-9a-f-]{36}$/i.test(draftId)) throw new Error("Select a valid local draft to delete.");
  const db = await openDatabase();
  return new Promise((resolve, reject) => {
    const tx = db.transaction(DRAFT_STORE_NAME, "readwrite");
    tx.objectStore(DRAFT_STORE_NAME).delete(draftId);
    tx.oncomplete = () => { db.close(); resolve(); };
    tx.onabort = () => { db.close(); reject(actionableGuestTransactionError(null, tx.error, "Could not delete the guest draft.")); };
    tx.onerror = () => { db.close(); reject(actionableGuestTransactionError(null, tx.error, "Could not delete the guest draft.")); };
  });
}

export async function listGuestProjects(): Promise<GuestProject[]> {
  const db = await openDatabase();
  return new Promise((resolve, reject) => {
    const tx = db.transaction(PROJECT_STORE_NAME, "readonly");
    const request = tx.objectStore(PROJECT_STORE_NAME).getAll();
    request.onsuccess = () => {
      const projects = (request.result as GuestProject[]).filter((project) => project?.schema_version === 1
        && /^[0-9a-f-]{36}$/i.test(project.id)
        && typeof project.name === "string" && project.name.length > 0 && project.name.length <= 60
        && Number.isFinite(Date.parse(project.created_at)));
      resolve([{ schema_version: 1 as const, id: DEFAULT_GUEST_PROJECT_ID, name: DEFAULT_GUEST_PROJECT_NAME, created_at: "1970-01-01T00:00:00.000Z" }, ...projects]
        .sort((left, right) => left.id === DEFAULT_GUEST_PROJECT_ID ? -1 : right.id === DEFAULT_GUEST_PROJECT_ID ? 1 : left.name.localeCompare(right.name)));
    };
    request.onerror = () => reject(actionableGuestStorageError(request.error ?? new Error("Could not read guest projects."), "Could not read guest projects."));
    tx.oncomplete = () => db.close();
    tx.onerror = () => reject(actionableGuestTransactionError(null, tx.error, "Could not read guest projects."));
  });
}

export async function saveGuestProject(name: string): Promise<GuestProject> {
  const project = createGuestProject(name);
  const db = await openDatabase();
  return new Promise((resolve, reject) => {
    const tx = db.transaction(PROJECT_STORE_NAME, "readwrite");
    const store = tx.objectStore(PROJECT_STORE_NAME);
    const request = store.getAll();
    let failure: Error | null = null;
    request.onsuccess = () => {
      const existing = request.result as GuestProject[];
      if (existing.length >= GUEST_PROJECT_LIMIT) {
        failure = new Error(`Guest workspace supports up to ${GUEST_PROJECT_LIMIT} named projects.`);
        tx.abort();
        return;
      }
      const key = project.name.toLocaleLowerCase();
      if (key === "my experiments" || existing.some((item) => typeof item?.name === "string" && item.name.toLocaleLowerCase() === key)) {
        failure = new Error("A project with that name already exists.");
        tx.abort();
        return;
      }
      store.add(project);
    };
    request.onerror = () => { failure = request.error ?? new Error("Could not check guest projects."); tx.abort(); };
    tx.oncomplete = () => { db.close(); resolve(project); };
    tx.onabort = () => { db.close(); reject(actionableGuestTransactionError(failure, tx.error, "Could not save the guest project.")); };
    tx.onerror = () => { db.close(); reject(actionableGuestTransactionError(failure, tx.error, "Could not save the guest project.")); };
  });
}

/** Import explicit cloud project metadata by its stable ID; no run or artifact payload is fetched. */
export async function importRemoteGuestProject(value: unknown): Promise<GuestProject> {
  if (!value || typeof value !== "object" || Array.isArray(value)) throw new Error("The remote project metadata is invalid.");
  const input = value as Record<string, unknown>;
  const allowed = new Set(["schema_version", "id", "name", "created_at"]);
  if (Object.keys(input).some((key) => !allowed.has(key))) throw new Error("The remote project contains unsupported metadata fields.");
  if (input.schema_version !== 1 || typeof input.id !== "string" || !/^[0-9a-f-]{36}$/i.test(input.id)
    || input.id === DEFAULT_GUEST_PROJECT_ID || typeof input.name !== "string" || !input.name.trim()
    || input.name.trim() !== input.name || input.name.length > 60 || /[\u0000-\u001F\u007F]/.test(input.name)
    || typeof input.created_at !== "string" || input.created_at.length > 40 || !Number.isFinite(Date.parse(input.created_at))) {
    throw new Error("The remote project metadata failed its local schema or resource bounds.");
  }
  const project: GuestProject = { schema_version: 1, id: input.id as string, name: input.name as string, created_at: input.created_at as string };
  const db = await openDatabase();
  return new Promise((resolve, reject) => {
    const tx = db.transaction(PROJECT_STORE_NAME, "readwrite");
    const store = tx.objectStore(PROJECT_STORE_NAME);
    const existingRequest = store.getAll();
    let failure: Error | null = null;
    let result: GuestProject | null = null;
    existingRequest.onsuccess = () => {
      const existing = existingRequest.result as GuestProject[];
      const sameId = existing.find((item) => item?.id === project.id);
      if (sameId) {
        if (sameId.schema_version !== 1 || sameId.name !== project.name || sameId.created_at !== project.created_at) {
          failure = new Error("A local project already uses this cloud project ID with different metadata. The local project was preserved.");
          tx.abort();
          return;
        }
        result = sameId;
        return;
      }
      if (existing.length >= GUEST_PROJECT_LIMIT) {
        failure = new Error(`Guest workspace supports up to ${GUEST_PROJECT_LIMIT} named projects.`);
        tx.abort();
        return;
      }
      const nameKey = project.name.toLocaleLowerCase();
      if (nameKey === "my experiments" || existing.some((item) => typeof item?.name === "string" && item.name.toLocaleLowerCase() === nameKey)) {
        failure = new Error("A local project with that name already exists under a different ID. Rename it before importing cloud metadata.");
        tx.abort();
        return;
      }
      store.add(project);
      result = project;
    };
    existingRequest.onerror = () => { failure = existingRequest.error ?? new Error("Could not inspect local projects before importing cloud metadata."); tx.abort(); };
    tx.oncomplete = () => { db.close(); if (result) resolve(result); else reject(new Error("Could not import the cloud project metadata.")); };
    tx.onabort = () => { db.close(); reject(actionableGuestTransactionError(failure, tx.error, "Could not import the cloud project metadata.")); };
    tx.onerror = () => { db.close(); reject(actionableGuestTransactionError(failure, tx.error, "Could not import the cloud project metadata.")); };
  });
}

/** Rename a named local project without touching run snapshots; null means the browser has no matching local project. */
export async function renameGuestProject(projectId: string, name: string): Promise<GuestProject | null> {
  const normalizedName = typeof name === "string" ? name.trim() : "";
  if (projectId === DEFAULT_GUEST_PROJECT_ID || !/^[0-9a-f-]{36}$/i.test(projectId)) {
    throw new Error("The default project cannot be renamed.");
  }
  if (!normalizedName || normalizedName.length > 60 || /[\u0000-\u001f\u007f]/.test(normalizedName)) {
    throw new Error("Project names must contain 1–60 readable characters.");
  }
  const db = await openDatabase();
  return new Promise((resolve, reject) => {
    const tx = db.transaction([PROJECT_STORE_NAME, SYNC_OUTBOX_STORE_NAME], "readwrite");
    const projectStore = tx.objectStore(PROJECT_STORE_NAME);
    const projectRequest = projectStore.get(projectId);
    const projectsRequest = projectStore.getAll();
    const outboxStore = tx.objectStore(SYNC_OUTBOX_STORE_NAME);
    const outboxRequest = outboxStore.getAll();
    let project: GuestProject | null = null;
    let projectReady = false;
    let projects: GuestProject[] | null = null;
    let outbox: GuestSyncOutboxEntry[] | null = null;
    let failure: Error | null = null;
    let updated: GuestProject | null = null;
    let committed = false;
    const commit = () => {
      if (committed || !projectReady || projects === null || outbox === null) return;
      committed = true;
      if (!project) return;
      if (project.schema_version !== 1 || project.id !== projectId || typeof project.name !== "string"
        || project.name.length < 1 || project.name.length > 60 || !Number.isFinite(Date.parse(project.created_at))) {
        failure = new Error("The local project record is invalid. Refresh the workspace before renaming it.");
        tx.abort();
        return;
      }
      const normalizedKey = normalizedName.toLocaleLowerCase();
      if (normalizedKey === "my experiments" || projects.some((item) => typeof item?.id === "string" && item.id !== projectId
        && typeof item.name === "string" && item.name.toLocaleLowerCase() === normalizedKey)) {
        failure = new Error("A project with that name already exists.");
        tx.abort();
        return;
      }
      const updatedOutbox = outbox.map((entry) => entry.project_id === projectId ? { ...entry, project_name: normalizedName } : entry);
      if (updatedOutbox.length > 11 || updatedOutbox.reduce((sum, entry) => sum + estimateBytes(entry), 0) > GUEST_SYNC_OUTBOX_BYTES_LIMIT) {
        failure = new Error("The pending sync outbox has no room for this project name. Complete or clear pending syncs, then retry the rename.");
        tx.abort();
        return;
      }
      updated = { ...project, name: normalizedName };
      projectStore.put(updated);
      for (let index = 0; index < outbox.length; index++) {
        if (updatedOutbox[index] !== outbox[index]) outboxStore.put(updatedOutbox[index]);
      }
    };
    projectRequest.onsuccess = () => { project = projectRequest.result as GuestProject | undefined ?? null; projectReady = true; commit(); };
    projectRequest.onerror = () => { failure = projectRequest.error ?? new Error("Could not read the local project."); tx.abort(); };
    projectsRequest.onsuccess = () => { projects = projectsRequest.result as GuestProject[]; commit(); };
    projectsRequest.onerror = () => { failure = projectsRequest.error ?? new Error("Could not inspect local project names."); tx.abort(); };
    outboxRequest.onsuccess = () => { outbox = outboxRequest.result as GuestSyncOutboxEntry[]; commit(); };
    outboxRequest.onerror = () => { failure = outboxRequest.error ?? new Error("Could not inspect pending cloud sync intents."); tx.abort(); };
    tx.oncomplete = () => { db.close(); resolve(updated); };
    tx.onabort = () => { db.close(); reject(actionableGuestTransactionError(failure, tx.error, "Could not rename the local project.")); };
    tx.onerror = () => { db.close(); reject(actionableGuestTransactionError(failure, tx.error, "Could not rename the local project.")); };
  });
}

export async function listGuestExperiments(): Promise<GuestExperiment[]> {
  const db = await openDatabase();
  return new Promise((resolve, reject) => {
    const tx = db.transaction(EXPERIMENT_STORE_NAME, "readonly");
    const request = tx.objectStore(EXPERIMENT_STORE_NAME).getAll();
    request.onsuccess = () => resolve((request.result as unknown[])
      .map(normalizeStoredGuestExperiment)
      .filter((item): item is GuestExperiment => item !== null)
      .sort((left, right) => right.updated_at.localeCompare(left.updated_at)));
    request.onerror = () => reject(actionableGuestStorageError(request.error ?? new Error("Could not read guest experiments."), "Could not read guest experiments."));
    tx.oncomplete = () => db.close();
    tx.onerror = () => reject(actionableGuestTransactionError(null, tx.error, "Could not read guest experiments."));
  });
}

/** Legacy local experiment records predate module_id and safely belong to the only local experiment module. */
function normalizeStoredGuestExperiment(value: unknown): GuestExperiment | null {
  if (!value || typeof value !== "object" || Array.isArray(value)) return null;
  const item = value as Record<string, unknown>;
  if (item.schema_version !== 1 || (item.module_id !== undefined && item.module_id !== GUEST_RUN_CONFIG_MODULE_ID)
    || typeof item.id !== "string" || !/^[0-9a-f-]{36}$/i.test(item.id)
    || typeof item.project_id !== "string" || (item.project_id !== DEFAULT_GUEST_PROJECT_ID && !/^[0-9a-f-]{36}$/i.test(item.project_id))
    || typeof item.title !== "string" || item.title.trim().length === 0 || item.title.length > 80
    || typeof item.notes !== "string" || item.notes.length > 2000
    || !Array.isArray(item.tags) || item.tags.length > 10 || !item.tags.every((tag) => typeof tag === "string" && tag.trim().length > 0 && tag.trim().length <= 30)
    || (item.baseline_run_id !== null && (typeof item.baseline_run_id !== "string" || !/^[0-9a-f-]{36}$/i.test(item.baseline_run_id)))
    || (item.parent_experiment_id !== null && (typeof item.parent_experiment_id !== "string" || !/^[0-9a-f-]{36}$/i.test(item.parent_experiment_id) || item.parent_experiment_id === item.id))
    || (item.cloud_revision !== undefined && (!Number.isSafeInteger(item.cloud_revision) || (item.cloud_revision as number) < 1 || (item.cloud_revision as number) > 2_147_483_647))
    || (item.cloud_synced_updated_at !== undefined && item.cloud_revision === undefined)
    || (item.cloud_synced_updated_at !== undefined && (typeof item.cloud_synced_updated_at !== "string" || !Number.isFinite(Date.parse(item.cloud_synced_updated_at))))
    || typeof item.created_at !== "string" || !Number.isFinite(Date.parse(item.created_at))
    || typeof item.updated_at !== "string" || !Number.isFinite(Date.parse(item.updated_at))) return null;
  return { ...item, module_id: GUEST_RUN_CONFIG_MODULE_ID } as unknown as GuestExperiment;
}

function parseRemoteGuestExperiment(value: unknown): RemoteGuestExperiment {
  if (!value || typeof value !== "object" || Array.isArray(value)) throw new Error("The remote experiment metadata is invalid.");
  const input = value as Record<string, unknown>;
  const allowed = new Set(["schema_version", "id", "project_id", "module_id", "title", "notes", "tags", "baseline_run_id", "parent_experiment_id", "created_at", "updated_at", "revision"]);
  if (Object.keys(input).some((key) => !allowed.has(key))) throw new Error("The remote experiment contains unsupported metadata fields.");
  const uuid = (candidate: unknown) => typeof candidate === "string" && /^[0-9a-f-]{36}$/i.test(candidate);
  const safeText = (candidate: unknown, max: number) => typeof candidate === "string" && candidate.length <= max
    && !/[\u0000-\u0008\u000B\u000C\u000E-\u001F\u007F]/.test(candidate);
  if (input.schema_version !== 1 || !uuid(input.id) || input.module_id !== GUEST_RUN_CONFIG_MODULE_ID
    || (input.project_id !== DEFAULT_GUEST_PROJECT_ID && !uuid(input.project_id))
    || !safeText(input.title, 80) || !(input.title as string).trim() || (input.title as string).trim() !== input.title
    || !safeText(input.notes, 2000)
    || !Array.isArray(input.tags) || input.tags.length > 10
    || input.tags.some((tag) => !safeText(tag, 30) || !(tag as string).trim() || (tag as string).trim() !== tag)
    || new Set((input.tags as string[]).map((tag) => tag.toLocaleLowerCase())).size !== (input.tags as string[]).length
    || (input.baseline_run_id !== null && !uuid(input.baseline_run_id))
    || (input.parent_experiment_id !== null && (!uuid(input.parent_experiment_id) || input.parent_experiment_id === input.id))
    || !safeText(input.created_at, 40) || !Number.isFinite(Date.parse(input.created_at as string))
    || !safeText(input.updated_at, 40) || !Number.isFinite(Date.parse(input.updated_at as string))
    || !Number.isSafeInteger(input.revision) || (input.revision as number) < 1 || (input.revision as number) > 2_147_483_647) {
    throw new Error("The remote experiment metadata failed its local schema or resource bounds.");
  }
  return {
    schema_version: 1,
    id: input.id as string,
    project_id: input.project_id as string,
    module_id: GUEST_RUN_CONFIG_MODULE_ID,
    title: input.title as string,
    notes: input.notes as string,
    tags: [...input.tags] as string[],
    baseline_run_id: input.baseline_run_id as string | null,
    parent_experiment_id: input.parent_experiment_id as string | null,
    created_at: input.created_at as string,
    updated_at: input.updated_at as string,
    revision: input.revision as number,
  };
}

function sameGuestExperimentMetadata(left: GuestExperiment, right: RemoteGuestExperiment): boolean {
  return left.id === right.id && left.project_id === right.project_id && left.module_id === right.module_id && left.title === right.title
    && left.notes === right.notes && JSON.stringify(left.tags) === JSON.stringify(right.tags)
    && left.baseline_run_id === right.baseline_run_id && left.parent_experiment_id === right.parent_experiment_id
    && left.created_at === right.created_at && left.updated_at === right.updated_at;
}

function hasValidGuestExperimentParentChain(experiment: GuestExperiment, experiments: GuestExperiment[]): boolean {
  const byId = new Map(experiments.map((item) => [item.id, item]));
  const visited = new Set<string>();
  let current: GuestExperiment | undefined = experiment;
  for (let depth = 0; depth <= 50; depth++) {
    if (!current || current.project_id !== experiment.project_id || visited.has(current.id)) return false;
    visited.add(current.id);
    if (current.parent_experiment_id === null) return true;
    current = byId.get(current.parent_experiment_id);
  }
  return false;
}

/** Mark only the exact local metadata version sent to the cloud as clean. A concurrent edit stays pending. */
export async function markGuestExperimentCloudSynced(experimentId: string, expectedUpdatedAt: string, cloudRevision: number): Promise<boolean> {
  if (!/^[0-9a-f-]{36}$/i.test(experimentId) || !Number.isSafeInteger(cloudRevision) || cloudRevision < 1 || cloudRevision > 2_147_483_647
    || typeof expectedUpdatedAt !== "string" || !Number.isFinite(Date.parse(expectedUpdatedAt))) {
    throw new Error("The experiment sync acknowledgement is invalid.");
  }
  const db = await openDatabase();
  return new Promise((resolve, reject) => {
    const tx = db.transaction([EXPERIMENT_STORE_NAME, STORE_NAME, ANNOTATION_STORE_NAME, LINEAGE_STORE_NAME, DRAFT_STORE_NAME, LAB_ARTIFACT_STORE_NAME], "readwrite");
    const experimentsStore = tx.objectStore(EXPERIMENT_STORE_NAME);
    const selectedRequest = experimentsStore.get(experimentId);
    const allExperimentsRequest = experimentsStore.getAll();
    const runsRequest = tx.objectStore(STORE_NAME).getAll();
    const annotationsRequest = tx.objectStore(ANNOTATION_STORE_NAME).getAll();
    const lineageRequest = tx.objectStore(LINEAGE_STORE_NAME).getAll();
    const draftsRequest = tx.objectStore(DRAFT_STORE_NAME).getAll();
    const artifactsRequest = tx.objectStore(LAB_ARTIFACT_STORE_NAME).getAll();
    let selected: GuestExperiment | null = null;
    let allExperiments: GuestExperiment[] | null = null;
    let runs: GuestRunSnapshot[] | null = null;
    let annotations: GuestRunAnnotation[] | null = null;
    let lineage: GuestRunLineage[] | null = null;
    let drafts: GuestRunDraft[] | null = null;
    let artifacts: GuestLabArtifactRecord[] | null = null;
    let marked = false;
    let failure: Error | null = null;
    const commit = () => {
      if (!selected || !allExperiments || !runs || !annotations || !lineage || !drafts || !artifacts) return;
      const exactCurrentVersion = selected.updated_at === expectedUpdatedAt;
      const normalized = normalizeStoredGuestExperiment(selected);
      if (!normalized) { failure = new Error("The local experiment record is invalid and could not accept a cloud revision."); tx.abort(); return; }
      const updated: GuestExperiment = { ...normalized, cloud_revision: cloudRevision };
      if (exactCurrentVersion) updated.cloud_synced_updated_at = expectedUpdatedAt;
      else delete updated.cloud_synced_updated_at;
      if (estimateGuestWorkspaceBytes(runs, annotations, lineage, drafts, allExperiments.filter((item) => item.id !== experimentId).concat(updated), artifacts) > GUEST_WORKSPACE_BYTES_LIMIT) {
        failure = new Error("Guest history reached its 10 MB storage budget. Export data or clear local workspace data before recording sync metadata."); tx.abort(); return;
      }
      experimentsStore.put(updated);
      selected = updated;
      marked = exactCurrentVersion;
    };
    selectedRequest.onsuccess = () => { selected = selectedRequest.result as GuestExperiment | undefined ?? null; commit(); };
    selectedRequest.onerror = () => { failure = selectedRequest.error ?? new Error("Could not read the local experiment sync state."); tx.abort(); };
    allExperimentsRequest.onsuccess = () => { allExperiments = allExperimentsRequest.result as GuestExperiment[]; commit(); };
    allExperimentsRequest.onerror = () => { failure = allExperimentsRequest.error ?? new Error("Could not inspect local experiment metadata."); tx.abort(); };
    runsRequest.onsuccess = () => { runs = runsRequest.result as GuestRunSnapshot[]; commit(); };
    runsRequest.onerror = () => { failure = runsRequest.error ?? new Error("Could not inspect saved runs for storage accounting."); tx.abort(); };
    annotationsRequest.onsuccess = () => { annotations = annotationsRequest.result as GuestRunAnnotation[]; commit(); };
    annotationsRequest.onerror = () => { failure = annotationsRequest.error ?? new Error("Could not inspect run annotations for storage accounting."); tx.abort(); };
    lineageRequest.onsuccess = () => { lineage = lineageRequest.result as GuestRunLineage[]; commit(); };
    lineageRequest.onerror = () => { failure = lineageRequest.error ?? new Error("Could not inspect run lineage for storage accounting."); tx.abort(); };
    draftsRequest.onsuccess = () => { drafts = draftsRequest.result as GuestRunDraft[]; commit(); };
    draftsRequest.onerror = () => { failure = draftsRequest.error ?? new Error("Could not inspect saved drafts for storage accounting."); tx.abort(); };
    artifactsRequest.onsuccess = () => { artifacts = artifactsRequest.result as GuestLabArtifactRecord[]; commit(); };
    artifactsRequest.onerror = () => { failure = artifactsRequest.error ?? new Error("Could not inspect local artifacts for storage accounting."); tx.abort(); };
    tx.oncomplete = () => { db.close(); resolve(marked); };
    tx.onabort = () => { db.close(); reject(actionableGuestTransactionError(failure, tx.error, "Could not record the experiment sync acknowledgement.")); };
    tx.onerror = () => { db.close(); reject(actionableGuestTransactionError(failure, tx.error, "Could not record the experiment sync acknowledgement.")); };
  });
}

/** Import metadata only. Baseline run IDs remain references and never trigger a run/artifact download. */
export async function importRemoteGuestExperiment(value: unknown): Promise<GuestExperimentImportResult> {
  const remote = parseRemoteGuestExperiment(value);
  const db = await openDatabase();
  return new Promise((resolve, reject) => {
    const tx = db.transaction([EXPERIMENT_STORE_NAME, PROJECT_STORE_NAME, STORE_NAME, ANNOTATION_STORE_NAME, LINEAGE_STORE_NAME, DRAFT_STORE_NAME, LAB_ARTIFACT_STORE_NAME], "readwrite");
    const experimentsStore = tx.objectStore(EXPERIMENT_STORE_NAME);
    const allExperimentsRequest = experimentsStore.getAll();
    const projectRequest = remote.project_id === DEFAULT_GUEST_PROJECT_ID ? null : tx.objectStore(PROJECT_STORE_NAME).get(remote.project_id);
    const runsRequest = tx.objectStore(STORE_NAME).getAll();
    const annotationsRequest = tx.objectStore(ANNOTATION_STORE_NAME).getAll();
    const lineageRequest = tx.objectStore(LINEAGE_STORE_NAME).getAll();
    const draftsRequest = tx.objectStore(DRAFT_STORE_NAME).getAll();
    const artifactsRequest = tx.objectStore(LAB_ARTIFACT_STORE_NAME).getAll();
    let allExperiments: GuestExperiment[] | null = null;
    let runs: GuestRunSnapshot[] | null = null;
    let annotations: GuestRunAnnotation[] | null = null;
    let lineage: GuestRunLineage[] | null = null;
    let drafts: GuestRunDraft[] | null = null;
    let artifacts: GuestLabArtifactRecord[] | null = null;
    let projectExists: boolean | null = remote.project_id === DEFAULT_GUEST_PROJECT_ID;
    let failure: Error | null = null;
    let output: GuestExperimentImportResult | null = null;
    const commit = () => {
      if (allExperiments === null || runs === null || annotations === null || lineage === null || drafts === null || artifacts === null || projectExists === null) return;
      if (!projectExists) { failure = new Error("Sync the matching local project before importing its experiment metadata."); tx.abort(); return; }
      const normalizedExperiments = allExperiments.map(normalizeStoredGuestExperiment).filter((item): item is GuestExperiment => item !== null);
      const matchingRaw = allExperiments.find((item) => item?.id === remote.id);
      const current = normalizedExperiments.find((item) => item.id === remote.id);
      if (matchingRaw && !current) { failure = new Error("A local record with this experiment ID is invalid or belongs to an unsupported module; it was preserved."); tx.abort(); return; }
      if (current) {
        if (current.schema_version !== 1 || current.project_id !== remote.project_id
          || !Number.isSafeInteger(current.cloud_revision) || current.cloud_revision! < 1
          || current.cloud_synced_updated_at !== current.updated_at) {
          failure = new Error("This experiment has local changes that are not confirmed in cloud. Keep both versions and resolve the sync conflict before importing."); tx.abort(); return;
        }
        if (remote.revision < current.cloud_revision!) { failure = new Error("The remote experiment revision is older than the confirmed local revision."); tx.abort(); return; }
        if (remote.revision === current.cloud_revision) {
          if (!sameGuestExperimentMetadata(current, remote)) { failure = new Error("The remote experiment changed without a new revision. The local record was preserved."); tx.abort(); return; }
          output = { status: "unchanged", experiment: current };
          return;
        }
      }
      const imported: GuestExperiment = {
        schema_version: 1, id: remote.id, project_id: remote.project_id, module_id: remote.module_id, title: remote.title, notes: remote.notes,
        tags: [...remote.tags], baseline_run_id: remote.baseline_run_id, parent_experiment_id: remote.parent_experiment_id,
        created_at: remote.created_at, updated_at: remote.updated_at, cloud_revision: remote.revision,
        cloud_synced_updated_at: remote.updated_at,
      };
      const nextExperiments = normalizedExperiments.filter((item) => item.id !== remote.id).concat(imported);
      const projectExperiments = allExperiments.filter((item) => item?.project_id === remote.project_id && item?.id !== remote.id).concat(imported);
      if (projectExperiments.length > 50) { failure = new Error("This project already has the maximum of 50 local experiments."); tx.abort(); return; }
      if (projectExperiments.some((item) => item.id !== remote.id && typeof item.title === "string" && item.title.toLocaleLowerCase() === remote.title.toLocaleLowerCase())) {
        failure = new Error("An experiment with that name already exists locally. Rename or reconcile it before importing cloud metadata."); tx.abort(); return;
      }
      if (!hasValidGuestExperimentParentChain(imported, nextExperiments)) { failure = new Error("Import the matching parent experiment in this project before importing this branch."); tx.abort(); return; }
      if (!canAddGuestExperimentWithinBudget(runs, annotations, lineage, drafts, allExperiments.filter((item) => item.id !== remote.id), imported, artifacts)) {
        failure = new Error("Guest history reached its 10 MB storage budget. Export or clear local workspace data before importing experiment metadata."); tx.abort(); return;
      }
      experimentsStore.put(imported);
      output = { status: current ? "updated" : "imported", experiment: imported };
    };
    allExperimentsRequest.onsuccess = () => { allExperiments = allExperimentsRequest.result as GuestExperiment[]; commit(); };
    allExperimentsRequest.onerror = () => { failure = allExperimentsRequest.error ?? new Error("Could not inspect local experiment metadata."); tx.abort(); };
    runsRequest.onsuccess = () => { runs = runsRequest.result as GuestRunSnapshot[]; commit(); };
    runsRequest.onerror = () => { failure = runsRequest.error ?? new Error("Could not inspect saved runs for storage accounting."); tx.abort(); };
    annotationsRequest.onsuccess = () => { annotations = annotationsRequest.result as GuestRunAnnotation[]; commit(); };
    annotationsRequest.onerror = () => { failure = annotationsRequest.error ?? new Error("Could not inspect run annotations for storage accounting."); tx.abort(); };
    lineageRequest.onsuccess = () => { lineage = lineageRequest.result as GuestRunLineage[]; commit(); };
    lineageRequest.onerror = () => { failure = lineageRequest.error ?? new Error("Could not inspect run lineage for storage accounting."); tx.abort(); };
    draftsRequest.onsuccess = () => { drafts = draftsRequest.result as GuestRunDraft[]; commit(); };
    draftsRequest.onerror = () => { failure = draftsRequest.error ?? new Error("Could not inspect saved drafts for storage accounting."); tx.abort(); };
    artifactsRequest.onsuccess = () => { artifacts = artifactsRequest.result as GuestLabArtifactRecord[]; commit(); };
    artifactsRequest.onerror = () => { failure = artifactsRequest.error ?? new Error("Could not inspect local artifacts for storage accounting."); tx.abort(); };
    if (projectRequest) {
      projectRequest.onsuccess = () => { projectExists = Boolean(projectRequest.result); commit(); };
      projectRequest.onerror = () => { failure = projectRequest.error ?? new Error("Could not verify the local project for imported experiment metadata."); tx.abort(); };
    }
    tx.oncomplete = () => { db.close(); if (output) resolve(output); else reject(new Error("Could not import the remote experiment metadata.")); };
    tx.onabort = () => { db.close(); reject(actionableGuestTransactionError(failure, tx.error, "Could not import remote experiment metadata.")); };
    tx.onerror = () => { db.close(); reject(actionableGuestTransactionError(failure, tx.error, "Could not import remote experiment metadata.")); };
  });
}

export function createGuestExperiment(projectId: string, title: string, parentExperimentId: string | null = null): GuestExperiment {
  const normalizedTitle = typeof title === "string" ? title.trim() : "";
  if ((projectId !== DEFAULT_GUEST_PROJECT_ID && !/^[0-9a-f-]{36}$/i.test(projectId))
    || !normalizedTitle || normalizedTitle.length > 80 || /[\u0000-\u001F\u007F]/.test(normalizedTitle)
    || (parentExperimentId !== null && (!/^[0-9a-f-]{36}$/i.test(parentExperimentId)))) {
    throw new Error("Experiment names must contain 1–80 readable characters, with a valid project and optional parent.");
  }
  const now = new Date().toISOString();
  return {
    schema_version: 1, id: crypto.randomUUID(), project_id: projectId, module_id: GUEST_RUN_CONFIG_MODULE_ID, title: normalizedTitle,
    notes: "", tags: [], baseline_run_id: null, parent_experiment_id: parentExperimentId,
    created_at: now, updated_at: now,
  };
}

function markGuestExperimentLocallyEdited(experiment: GuestExperiment, changes: Partial<Pick<GuestExperiment, "title" | "notes" | "tags" | "baseline_run_id">>): GuestExperiment {
  const normalized = normalizeStoredGuestExperiment(experiment);
  if (!normalized) throw new Error("The local experiment record is invalid and cannot be edited.");
  const updated: GuestExperiment = { ...normalized, ...changes, updated_at: new Date().toISOString() };
  delete updated.cloud_synced_updated_at;
  return updated;
}

/** Export experiment structure without free-text titles, notes/tags, sample rows, or result tensors. */
export function createGuestExperimentManifest(
  experiment: GuestExperiment,
  runs: GuestRunSnapshot[],
  annotations: Record<string, GuestRunAnnotation>,
  lineage: Record<string, GuestRunLineage>,
): GuestExperimentManifest {
  const experimentMetadata = {
    id: experiment.id,
    project_id: experiment.project_id,
    baseline_run_id: experiment.baseline_run_id,
    parent_experiment_id: experiment.parent_experiment_id,
    created_at: experiment.created_at,
    updated_at: experiment.updated_at,
  };
  const members = runs.filter((run) => annotations[run.id]?.project_id === experiment.project_id
    && annotations[run.id]?.experiment_id === experiment.id);
  return {
    schema_version: 1,
    artifact_type: "confluence-experiment-manifest",
    exported_at: new Date().toISOString(),
    experiment: experimentMetadata,
    runs: members.map((run) => {
      const config = run.config;
      const output = "label_grid" in run.result
        ? { kind: "cluster-label-grid" as const, shape: [run.result.label_grid.length, run.result.label_grid[0]?.length ?? 0] }
        : "embedding" in run.result
          ? { kind: "embedding" as const, shape: [run.result.embedding.length, run.result.embedding[0]?.length ?? 0] }
          : { kind: "grid" as const, shape: [run.result.grid.length, run.result.grid[0]?.length ?? 0] };
      return {
        run_id: run.id,
        created_at: run.created_at,
        config: {
          family: config.family,
          algorithm: config.algorithm,
          dataset_name: config.dataset_name,
          hyperparameters: { ...config.hyperparameters },
          noise: config.noise,
          n_samples: config.n_samples,
          resolution: config.resolution,
          seed: config.seed,
          ...(config.family === "dim-reduction" ? { n_components: config.n_components } : {}),
        },
        provenance: { ...run.provenance },
        parent_run_id: lineage[run.id]?.parent_run_id ?? null,
        output,
        snapshot_bytes: run.byte_length,
      };
    }),
  };
}

export async function saveGuestExperiment(projectId: string, title: string, parentExperimentId: string | null = null): Promise<GuestExperiment> {
  const experiment = createGuestExperiment(projectId, title, parentExperimentId);
  const normalizedTitle = experiment.title;
  const db = await openDatabase();
  return new Promise((resolve, reject) => {
    const tx = db.transaction([
      EXPERIMENT_STORE_NAME, PROJECT_STORE_NAME, STORE_NAME, ANNOTATION_STORE_NAME,
      LINEAGE_STORE_NAME, DRAFT_STORE_NAME, LAB_ARTIFACT_STORE_NAME,
    ], "readwrite");
    const store = tx.objectStore(EXPERIMENT_STORE_NAME);
    const all = store.getAll();
    const project = projectId === DEFAULT_GUEST_PROJECT_ID ? null : tx.objectStore(PROJECT_STORE_NAME).get(projectId);
    const parent = parentExperimentId ? store.get(parentExperimentId) : null;
    const allRunsRequest = tx.objectStore(STORE_NAME).getAll();
    const allAnnotationsRequest = tx.objectStore(ANNOTATION_STORE_NAME).getAll();
    const allLineageRequest = tx.objectStore(LINEAGE_STORE_NAME).getAll();
    const allDraftsRequest = tx.objectStore(DRAFT_STORE_NAME).getAll();
    const allArtifactsRequest = tx.objectStore(LAB_ARTIFACT_STORE_NAME).getAll();
    let existing: GuestExperiment[] | null = null;
    let runs: GuestRunSnapshot[] | null = null;
    let annotations: GuestRunAnnotation[] | null = null;
    let lineage: GuestRunLineage[] | null = null;
    let drafts: GuestRunDraft[] | null = null;
    let labArtifacts: GuestLabArtifactRecord[] | null = null;
    let projectExists: boolean | null = projectId === DEFAULT_GUEST_PROJECT_ID;
    let parentIsValid: boolean | null = parentExperimentId === null;
    let failure: Error | null = null;
    const commit = () => {
      if (existing === null || runs === null || annotations === null || lineage === null || drafts === null || labArtifacts === null
        || projectExists === null || parentIsValid === null) return;
      if (!projectExists) { failure = new Error("The selected project no longer exists."); tx.abort(); return; }
      if (!parentIsValid) { failure = new Error("A branch experiment must have a parent in the same project."); tx.abort(); return; }
      const projectExperiments = existing.filter((item) => item.project_id === projectId);
      if (projectExperiments.length >= 50) { failure = new Error("A project can contain up to 50 local experiments."); tx.abort(); return; }
      if (projectExperiments.some((item) => item.title.toLocaleLowerCase() === normalizedTitle.toLocaleLowerCase())) {
        failure = new Error("An experiment with that name already exists in this project."); tx.abort(); return;
      }
      if (parentExperimentId && !existing.some((item) => item.id === parentExperimentId && item.project_id === projectId)) {
        failure = new Error("A branch experiment must have a parent in the same project."); tx.abort(); return;
      }
      if (!canAddGuestExperimentWithinBudget(runs, annotations, lineage, drafts, existing, experiment, labArtifacts)) {
        failure = new Error("Guest history reached its 10 MB storage budget. Export a run or clear local workspace data before creating an experiment.");
        tx.abort();
        return;
      }
      store.add(experiment);
    };
    all.onsuccess = () => { existing = all.result as GuestExperiment[]; commit(); };
    all.onerror = () => { failure = all.error ?? new Error("Could not check existing experiments."); tx.abort(); };
    allRunsRequest.onsuccess = () => { runs = allRunsRequest.result as GuestRunSnapshot[]; commit(); };
    allRunsRequest.onerror = () => { failure = allRunsRequest.error ?? new Error("Could not inspect saved runs."); tx.abort(); };
    allAnnotationsRequest.onsuccess = () => { annotations = allAnnotationsRequest.result as GuestRunAnnotation[]; commit(); };
    allAnnotationsRequest.onerror = () => { failure = allAnnotationsRequest.error ?? new Error("Could not inspect saved run metadata."); tx.abort(); };
    allLineageRequest.onsuccess = () => { lineage = allLineageRequest.result as GuestRunLineage[]; commit(); };
    allLineageRequest.onerror = () => { failure = allLineageRequest.error ?? new Error("Could not inspect run lineage."); tx.abort(); };
    allDraftsRequest.onsuccess = () => { drafts = allDraftsRequest.result as GuestRunDraft[]; commit(); };
    allDraftsRequest.onerror = () => { failure = allDraftsRequest.error ?? new Error("Could not inspect saved drafts."); tx.abort(); };
    allArtifactsRequest.onsuccess = () => { labArtifacts = allArtifactsRequest.result as GuestLabArtifactRecord[]; commit(); };
    allArtifactsRequest.onerror = () => { failure = allArtifactsRequest.error ?? new Error("Could not inspect saved lab artifacts."); tx.abort(); };
    if (project) { project.onsuccess = () => { projectExists = Boolean(project.result); commit(); }; project.onerror = () => { failure = project.error ?? new Error("Could not verify the project."); tx.abort(); }; }
    if (parent) { parent.onsuccess = () => { parentIsValid = Boolean(parent.result && (parent.result as GuestExperiment).project_id === projectId); commit(); }; parent.onerror = () => { failure = parent.error ?? new Error("Could not verify the parent experiment."); tx.abort(); }; }
    tx.oncomplete = () => { db.close(); resolve(experiment); };
    tx.onabort = () => { db.close(); reject(actionableGuestTransactionError(failure, tx.error, "Could not save the local experiment.")); };
    tx.onerror = () => { db.close(); reject(actionableGuestTransactionError(failure, tx.error, "Could not save the local experiment.")); };
  });
}

export async function saveGuestExperimentNotes(experimentId: string, notes: string, tags: string[]): Promise<GuestExperiment> {
  if (!/^[0-9a-f-]{36}$/i.test(experimentId) || typeof notes !== "string" || notes.length > 2000
    || /[\u0000-\u0008\u000B\u000C\u000E-\u001F\u007F]/.test(notes) || !Array.isArray(tags) || tags.length > 10
    || tags.some((tag) => typeof tag !== "string" || !tag.trim() || tag.trim().length > 30 || /[\u0000-\u001F\u007F,]/.test(tag))) {
    throw new Error("Experiment notes must be at most 2,000 characters and tags must be 1–30 characters, with at most 10 tags.");
  }
  const uniqueTags = [...new Map(tags.map((tag) => [tag.trim().toLocaleLowerCase(), tag.trim()])).values()];
  const db = await openDatabase();
  return new Promise((resolve, reject) => {
    const tx = db.transaction([EXPERIMENT_STORE_NAME, STORE_NAME, ANNOTATION_STORE_NAME, LINEAGE_STORE_NAME, DRAFT_STORE_NAME, LAB_ARTIFACT_STORE_NAME], "readwrite");
    const experiments = tx.objectStore(EXPERIMENT_STORE_NAME);
    const lookup = experiments.get(experimentId);
    const allExperiments = experiments.getAll();
    const allRuns = tx.objectStore(STORE_NAME).getAll();
    const allAnnotations = tx.objectStore(ANNOTATION_STORE_NAME).getAll();
    const allLineage = tx.objectStore(LINEAGE_STORE_NAME).getAll();
    const allDrafts = tx.objectStore(DRAFT_STORE_NAME).getAll();
    const allArtifacts = tx.objectStore(LAB_ARTIFACT_STORE_NAME).getAll();
    let selected: GuestExperiment | null = null;
    let existingExperiments: GuestExperiment[] | null = null;
    let runs: GuestRunSnapshot[] | null = null;
    let annotations: GuestRunAnnotation[] | null = null;
    let lineage: GuestRunLineage[] | null = null;
    let drafts: GuestRunDraft[] | null = null;
    let labArtifacts: GuestLabArtifactRecord[] | null = null;
    let failure: Error | null = null;
    const commit = () => {
      if (!selected || !existingExperiments || !runs || !annotations || !lineage || !drafts || !labArtifacts) return;
      const updated = markGuestExperimentLocallyEdited(selected, { notes, tags: uniqueTags });
      if (estimateGuestWorkspaceBytes(runs, annotations, lineage, drafts, existingExperiments.filter((item) => item.id !== experimentId), labArtifacts) + estimateBytes(updated) > GUEST_WORKSPACE_BYTES_LIMIT) {
        failure = new Error("Guest history reached its 10 MB storage budget. Export a run or clear local workspace data before saving experiment notes."); tx.abort(); return;
      }
      experiments.put(updated);
      selected = updated;
    };
    lookup.onsuccess = () => { selected = lookup.result as GuestExperiment | undefined ?? null; commit(); };
    lookup.onerror = () => { failure = lookup.error ?? new Error("Could not find the local experiment."); tx.abort(); };
    allExperiments.onsuccess = () => { existingExperiments = allExperiments.result as GuestExperiment[]; commit(); };
    allRuns.onsuccess = () => { runs = allRuns.result as GuestRunSnapshot[]; commit(); };
    allAnnotations.onsuccess = () => { annotations = allAnnotations.result as GuestRunAnnotation[]; commit(); };
    allLineage.onsuccess = () => { lineage = allLineage.result as GuestRunLineage[]; commit(); };
    allDrafts.onsuccess = () => { drafts = allDrafts.result as GuestRunDraft[]; commit(); };
    allArtifacts.onsuccess = () => { labArtifacts = allArtifacts.result as GuestLabArtifactRecord[]; commit(); };
    tx.oncomplete = () => { db.close(); if (selected) resolve(selected); else reject(new Error("Could not update experiment notes.")); };
    tx.onabort = () => { db.close(); reject(actionableGuestTransactionError(failure, tx.error, "Could not update experiment notes.")); };
    tx.onerror = () => { db.close(); reject(actionableGuestTransactionError(failure, tx.error, "Could not update experiment notes.")); };
  });
}

export async function setGuestRunExperiment(runId: string, experimentId: string | null): Promise<GuestRunAnnotation> {
  if (!/^[0-9a-f-]{36}$/i.test(runId) || (experimentId !== null && !/^[0-9a-f-]{36}$/i.test(experimentId))) {
    throw new Error("Select a valid run and local experiment.");
  }
  const db = await openDatabase();
  return new Promise((resolve, reject) => {
    const tx = db.transaction([STORE_NAME, ANNOTATION_STORE_NAME, EXPERIMENT_STORE_NAME, LINEAGE_STORE_NAME, DRAFT_STORE_NAME, LAB_ARTIFACT_STORE_NAME], "readwrite");
    const runStore = tx.objectStore(STORE_NAME);
    const annotationStore = tx.objectStore(ANNOTATION_STORE_NAME);
    const experimentStore = tx.objectStore(EXPERIMENT_STORE_NAME);
    const runRequest = runStore.get(runId);
    const annotationRequest = annotationStore.get(runId);
    const experimentRequest = experimentId ? experimentStore.get(experimentId) : null;
    const allRunsRequest = runStore.getAll();
    const allAnnotationsRequest = annotationStore.getAll();
    const allExperimentsRequest = experimentStore.getAll();
    const allLineageRequest = tx.objectStore(LINEAGE_STORE_NAME).getAll();
    const allDraftsRequest = tx.objectStore(DRAFT_STORE_NAME).getAll();
    const allLabArtifactsRequest = tx.objectStore(LAB_ARTIFACT_STORE_NAME).getAll();
    let run: GuestRunSnapshot | null = null;
    let annotation: GuestRunAnnotation | null = null;
    let experiment: GuestExperiment | null = null;
    let previousExperiment: GuestExperiment | null = null;
    let allRuns: GuestRunSnapshot[] | null = null;
    let allAnnotations: GuestRunAnnotation[] | null = null;
    let allExperiments: GuestExperiment[] | null = null;
    let allLineage: GuestRunLineage[] | null = null;
    let allDrafts: GuestRunDraft[] | null = null;
    let allLabArtifacts: GuestLabArtifactRecord[] | null = null;
    let runReady = false; let annotationReady = false; let experimentReady = !experimentId; let previousExperimentReady = true;
    let output: GuestRunAnnotation | null = null; let failure: Error | null = null;
    const commit = () => {
      if (!runReady || !annotationReady || !experimentReady || !previousExperimentReady || !run
        || !allRuns || !allAnnotations || !allExperiments || !allLineage || !allDrafts || !allLabArtifacts) return;
      const projectId = annotation?.project_id ?? DEFAULT_GUEST_PROJECT_ID;
      if (experimentId && (!experiment || experiment.project_id !== projectId)) {
        failure = new Error("The selected experiment must belong to the same project as this run."); tx.abort(); return;
      }
      if (allDrafts.some((draft) => draft.parent_run_id === runId)) {
        failure = new Error("Save or delete this run's fork drafts before changing its experiment."); tx.abort(); return;
      }
      try {
        output = createGuestRunAnnotation(runId, { notes: annotation?.notes ?? "", tags: annotation?.tags ?? [], project_id: projectId,
          ...(experimentId ? { experiment_id: experimentId } : {}) });
        const nextExperiments = previousExperiment?.baseline_run_id === runId
          ? allExperiments.map((item) => item.id === previousExperiment!.id ? markGuestExperimentLocallyEdited(previousExperiment!, { baseline_run_id: null }) : item)
          : allExperiments;
        const usedBytes = estimateGuestWorkspaceBytes(allRuns, allAnnotations.filter((item) => item.run_id !== runId), allLineage, allDrafts, nextExperiments, allLabArtifacts);
        if (usedBytes + estimateBytes(output) > GUEST_WORKSPACE_BYTES_LIMIT) {
          failure = new Error("Guest history reached its 10 MB storage budget. Export a run or clear local workspace data before changing experiment membership."); tx.abort(); return;
        }
        if (previousExperiment?.baseline_run_id === runId) experimentStore.put(nextExperiments.find((item) => item.id === previousExperiment!.id)!);
        annotationStore.put(output);
      } catch (error) { failure = error instanceof Error ? error : new Error(String(error)); tx.abort(); }
    };
    runRequest.onsuccess = () => { run = runRequest.result as GuestRunSnapshot | undefined ?? null; runReady = true; commit(); };
    runRequest.onerror = () => { failure = runRequest.error ?? new Error("Could not find the selected saved run."); tx.abort(); };
    annotationRequest.onsuccess = () => {
      annotation = annotationRequest.result as GuestRunAnnotation | undefined ?? null;
      annotationReady = true;
      const previousId = annotation?.experiment_id;
      if (previousId && previousId !== experimentId) {
        previousExperimentReady = false;
        const previousRequest = experimentStore.get(previousId);
        previousRequest.onsuccess = () => { previousExperiment = previousRequest.result as GuestExperiment | undefined ?? null; previousExperimentReady = true; commit(); };
        previousRequest.onerror = () => { failure = previousRequest.error ?? new Error("Could not verify the run's current experiment."); tx.abort(); };
      }
      commit();
    };
    annotationRequest.onerror = () => { failure = annotationRequest.error ?? new Error("Could not read the saved run metadata."); tx.abort(); };
    allRunsRequest.onsuccess = () => { allRuns = allRunsRequest.result as GuestRunSnapshot[]; commit(); };
    allAnnotationsRequest.onsuccess = () => { allAnnotations = allAnnotationsRequest.result as GuestRunAnnotation[]; commit(); };
    allExperimentsRequest.onsuccess = () => { allExperiments = allExperimentsRequest.result as GuestExperiment[]; commit(); };
    allLineageRequest.onsuccess = () => { allLineage = allLineageRequest.result as GuestRunLineage[]; commit(); };
    allDraftsRequest.onsuccess = () => { allDrafts = allDraftsRequest.result as GuestRunDraft[]; commit(); };
    allLabArtifactsRequest.onsuccess = () => { allLabArtifacts = allLabArtifactsRequest.result as GuestLabArtifactRecord[]; commit(); };
    if (experimentRequest) { experimentRequest.onsuccess = () => { experiment = experimentRequest.result as GuestExperiment | undefined ?? null; experimentReady = true; commit(); }; experimentRequest.onerror = () => { failure = experimentRequest.error ?? new Error("Could not find the selected experiment."); tx.abort(); }; }
    tx.oncomplete = () => { db.close(); if (output) resolve(output); else reject(new Error("Could not assign the run to its experiment.")); };
    tx.onabort = () => { db.close(); reject(actionableGuestTransactionError(failure, tx.error, "Could not assign the run to its experiment.")); };
    tx.onerror = () => { db.close(); reject(actionableGuestTransactionError(failure, tx.error, "Could not assign the run to its experiment.")); };
  });
}

export async function setGuestExperimentBaseline(experimentId: string, runId: string | null): Promise<GuestExperiment> {
  if (!/^[0-9a-f-]{36}$/i.test(experimentId) || (runId !== null && !/^[0-9a-f-]{36}$/i.test(runId))) throw new Error("Select a valid experiment and baseline run.");
  const db = await openDatabase();
  return new Promise((resolve, reject) => {
    const tx = db.transaction([EXPERIMENT_STORE_NAME, STORE_NAME, ANNOTATION_STORE_NAME], "readwrite");
    const experimentRequest = tx.objectStore(EXPERIMENT_STORE_NAME).get(experimentId);
    const runRequest = runId ? tx.objectStore(STORE_NAME).get(runId) : null;
    const annotationRequest = runId ? tx.objectStore(ANNOTATION_STORE_NAME).get(runId) : null;
    let experiment: GuestExperiment | null = null; let run: GuestRunSnapshot | null = null; let annotation: GuestRunAnnotation | null = null;
    let experimentReady = false; let runReady = !runId; let annotationReady = !runId; let failure: Error | null = null;
    const commit = () => {
      if (!experimentReady || !runReady || !annotationReady || !experiment) return;
      if (runId && (!run || annotation?.experiment_id !== experimentId || annotation.project_id !== experiment.project_id)) {
        failure = new Error("The baseline must be a saved run assigned to this experiment."); tx.abort(); return;
      }
      const updated = markGuestExperimentLocallyEdited(experiment, { baseline_run_id: runId });
      tx.objectStore(EXPERIMENT_STORE_NAME).put(updated); experiment = updated;
    };
    experimentRequest.onsuccess = () => { experiment = experimentRequest.result as GuestExperiment | undefined ?? null; experimentReady = true; commit(); };
    experimentRequest.onerror = () => { failure = experimentRequest.error ?? new Error("Could not find the experiment."); tx.abort(); };
    if (runRequest && annotationRequest) {
      runRequest.onsuccess = () => { run = runRequest.result as GuestRunSnapshot | undefined ?? null; runReady = true; commit(); };
      runRequest.onerror = () => { failure = runRequest.error ?? new Error("Could not find the baseline run."); tx.abort(); };
      annotationRequest.onsuccess = () => { annotation = annotationRequest.result as GuestRunAnnotation | undefined ?? null; annotationReady = true; commit(); };
      annotationRequest.onerror = () => { failure = annotationRequest.error ?? new Error("Could not read the baseline run metadata."); tx.abort(); };
    }
    tx.oncomplete = () => { db.close(); if (experiment) resolve(experiment); else reject(new Error("Could not set the experiment baseline.")); };
    tx.onabort = () => { db.close(); reject(actionableGuestTransactionError(failure, tx.error, "Could not set the experiment baseline.")); };
    tx.onerror = () => { db.close(); reject(actionableGuestTransactionError(failure, tx.error, "Could not set the experiment baseline.")); };
  });
}

export async function deleteGuestExperiment(experimentId: string): Promise<void> {
  if (!/^[0-9a-f-]{36}$/i.test(experimentId)) throw new Error("Select a valid local experiment.");
  const db = await openDatabase();
  return new Promise((resolve, reject) => {
    const tx = db.transaction([EXPERIMENT_STORE_NAME, ANNOTATION_STORE_NAME], "readwrite");
    const store = tx.objectStore(EXPERIMENT_STORE_NAME);
    const lookup = store.get(experimentId);
    const experimentsLookup = store.getAll();
    const annotationsLookup = tx.objectStore(ANNOTATION_STORE_NAME).getAll();
    let selected: GuestExperiment | null = null;
    let experiments: GuestExperiment[] | null = null;
    let annotations: GuestRunAnnotation[] | null = null;
    let failure: Error | null = null;
    const removeIfReady = () => {
      if (!experiments || !annotations) return;
      if (!selected) { failure = new Error("This local experiment no longer exists."); tx.abort(); return; }
      if (experiments.some((item) => item.parent_experiment_id === experimentId)
        || annotations.some((item) => item.experiment_id === experimentId)) {
        failure = new Error("Unassign this experiment's runs and delete its child experiments before deleting it."); tx.abort(); return;
      }
      store.delete(experimentId);
    };
    lookup.onsuccess = () => { selected = lookup.result as GuestExperiment | undefined ?? null; removeIfReady(); };
    lookup.onerror = () => { failure = lookup.error ?? new Error("Could not find the local experiment."); tx.abort(); };
    experimentsLookup.onsuccess = () => { experiments = experimentsLookup.result as GuestExperiment[]; removeIfReady(); };
    experimentsLookup.onerror = () => { failure = experimentsLookup.error ?? new Error("Could not inspect experiment branches."); tx.abort(); };
    annotationsLookup.onsuccess = () => { annotations = annotationsLookup.result as GuestRunAnnotation[]; removeIfReady(); };
    annotationsLookup.onerror = () => { failure = annotationsLookup.error ?? new Error("Could not inspect experiment runs."); tx.abort(); };
    tx.oncomplete = () => { db.close(); resolve(); };
    tx.onabort = () => { db.close(); reject(actionableGuestTransactionError(failure, tx.error, "Could not delete the local experiment.")); };
    tx.onerror = () => { db.close(); reject(actionableGuestTransactionError(failure, tx.error, "Could not delete the local experiment.")); };
  });
}

export async function deleteGuestProject(projectId: string): Promise<void> {
  if (projectId === DEFAULT_GUEST_PROJECT_ID || !/^[0-9a-f-]{36}$/i.test(projectId)) {
    throw new Error("The default project cannot be deleted.");
  }
  const db = await openDatabase();
  return new Promise((resolve, reject) => {
    const tx = db.transaction([PROJECT_STORE_NAME, ANNOTATION_STORE_NAME, WORKSPACE_STORE_NAME, DRAFT_STORE_NAME, EXPERIMENT_STORE_NAME, LAB_ARTIFACT_STORE_NAME], "readwrite");
    const projects = tx.objectStore(PROJECT_STORE_NAME);
    const projectRequest = projects.get(projectId);
    const annotationsRequest = tx.objectStore(ANNOTATION_STORE_NAME).getAll();
    const draftsRequest = tx.objectStore(DRAFT_STORE_NAME).getAll();
    const experimentsRequest = tx.objectStore(EXPERIMENT_STORE_NAME).getAll();
    const artifactsRequest = tx.objectStore(LAB_ARTIFACT_STORE_NAME).getAll();
    let projectExists = false;
    let projectReady = false;
    let annotations: GuestRunAnnotation[] | null = null;
    let drafts: GuestRunDraft[] | null = null;
    let experiments: GuestExperiment[] | null = null;
    let artifacts: GuestLabArtifactRecord[] | null = null;
    let failure: Error | null = null;
    const deleteIfReady = () => {
      if (!projectReady || annotations === null || drafts === null || experiments === null || artifacts === null) return;
      if (!projectExists) {
        failure = new Error("This guest project no longer exists.");
        tx.abort();
        return;
      }
      if (annotations.some((annotation) => annotation.project_id === projectId)) {
        failure = new Error("Move or clear this project's saved runs before deleting it.");
        tx.abort();
        return;
      }
      if (drafts.some((draft) => draft.project_id === projectId)) {
        failure = new Error("Delete or move this project's local drafts before deleting the project.");
        tx.abort();
        return;
      }
      if (experiments.some((experiment) => experiment.project_id === projectId)) {
        failure = new Error("Delete this project's local experiments before deleting the project.");
        tx.abort();
        return;
      }
      for (const artifact of artifacts) {
        if (artifact.project_id === projectId) tx.objectStore(LAB_ARTIFACT_STORE_NAME).delete(artifact.id);
      }
      projects.delete(projectId);
      tx.objectStore(WORKSPACE_STORE_NAME).delete(`baseline:${projectId}`);
    };
    projectRequest.onsuccess = () => { projectExists = Boolean(projectRequest.result); projectReady = true; deleteIfReady(); };
    projectRequest.onerror = () => { failure = projectRequest.error ?? new Error("Could not find the guest project."); tx.abort(); };
    annotationsRequest.onsuccess = () => { annotations = annotationsRequest.result as GuestRunAnnotation[]; deleteIfReady(); };
    annotationsRequest.onerror = () => { failure = annotationsRequest.error ?? new Error("Could not inspect guest project runs."); tx.abort(); };
    draftsRequest.onsuccess = () => { drafts = draftsRequest.result as GuestRunDraft[]; deleteIfReady(); };
    draftsRequest.onerror = () => { failure = draftsRequest.error ?? new Error("Could not inspect guest project drafts."); tx.abort(); };
    experimentsRequest.onsuccess = () => { experiments = experimentsRequest.result as GuestExperiment[]; deleteIfReady(); };
    experimentsRequest.onerror = () => { failure = experimentsRequest.error ?? new Error("Could not inspect guest project experiments."); tx.abort(); };
    artifactsRequest.onsuccess = () => { artifacts = artifactsRequest.result as GuestLabArtifactRecord[]; deleteIfReady(); };
    artifactsRequest.onerror = () => { failure = artifactsRequest.error ?? new Error("Could not inspect guest project artifacts."); tx.abort(); };
    tx.oncomplete = () => { db.close(); notifyGuestLabArtifactsChanged(); resolve(); };
    tx.onabort = () => { db.close(); reject(actionableGuestTransactionError(failure, tx.error, "Could not delete the guest project.")); };
    tx.onerror = () => { db.close(); reject(actionableGuestTransactionError(failure, tx.error, "Could not delete the guest project.")); };
  });
}

export async function getGuestBaselineRunId(projectId = DEFAULT_GUEST_PROJECT_ID): Promise<string | null> {
  const db = await openDatabase();
  return new Promise((resolve, reject) => {
    const tx = db.transaction([STORE_NAME, ANNOTATION_STORE_NAME, WORKSPACE_STORE_NAME], "readonly");
    const settingsStore = tx.objectStore(WORKSPACE_STORE_NAME);
    const settingsRequest = settingsStore.get(`baseline:${projectId}`);
    let baselineId: string | null = null;
    let exists = false;
    const verifyBaseline = (saved: GuestWorkspaceSettings | undefined) => {
      if (saved?.schema_version !== 1 || !/^[0-9a-f-]{36}$/i.test(saved.baseline_run_id)) return;
      baselineId = saved.baseline_run_id;
      const runRequest = tx.objectStore(STORE_NAME).get(baselineId);
      const annotationRequest = tx.objectStore(ANNOTATION_STORE_NAME).get(baselineId);
      let runExists = false;
      let runProjectId = DEFAULT_GUEST_PROJECT_ID;
      let runReady = false;
      let annotationReady = false;
      const complete = () => { if (runReady && annotationReady) exists = runExists && runProjectId === projectId; };
      runRequest.onsuccess = () => { runExists = Boolean(runRequest.result); runReady = true; complete(); };
      runRequest.onerror = () => reject(actionableGuestStorageError(runRequest.error ?? new Error("Could not verify the saved baseline run."), "Could not verify the saved baseline run."));
      annotationRequest.onsuccess = () => {
        const annotation = annotationRequest.result as GuestRunAnnotation | undefined;
        runProjectId = annotation?.project_id ?? DEFAULT_GUEST_PROJECT_ID;
        annotationReady = true;
        complete();
      };
      annotationRequest.onerror = () => reject(actionableGuestStorageError(annotationRequest.error ?? new Error("Could not verify the baseline project."), "Could not verify the baseline project."));
    };
    settingsRequest.onsuccess = () => {
      const saved = settingsRequest.result as GuestWorkspaceSettings | undefined;
      if (saved || projectId !== DEFAULT_GUEST_PROJECT_ID) {
        verifyBaseline(saved);
        return;
      }
      const legacyRequest = settingsStore.get("workspace");
      legacyRequest.onsuccess = () => verifyBaseline(legacyRequest.result as GuestWorkspaceSettings | undefined);
      legacyRequest.onerror = () => reject(actionableGuestStorageError(legacyRequest.error ?? new Error("Could not read the saved guest baseline."), "Could not read the saved guest baseline."));
    };
    settingsRequest.onerror = () => reject(actionableGuestStorageError(settingsRequest.error ?? new Error("Could not read the saved guest baseline."), "Could not read the saved guest baseline."));
    tx.oncomplete = () => { db.close(); resolve(exists ? baselineId : null); };
    tx.onerror = () => { db.close(); reject(actionableGuestTransactionError(null, tx.error, "Could not read the saved guest baseline.")); };
  });
}

export async function setGuestBaselineRun(runId: string, projectId = DEFAULT_GUEST_PROJECT_ID): Promise<void> {
  const settings = createGuestWorkspaceSettings(runId, projectId);
  const db = await openDatabase();
  return new Promise((resolve, reject) => {
    const tx = db.transaction([STORE_NAME, ANNOTATION_STORE_NAME, WORKSPACE_STORE_NAME], "readwrite");
    const lookup = tx.objectStore(STORE_NAME).get(runId);
    const annotationLookup = tx.objectStore(ANNOTATION_STORE_NAME).get(runId);
    let failure: Error | null = null;
    let runExists = false;
    let runProjectId = DEFAULT_GUEST_PROJECT_ID;
    let runReady = false;
    let annotationReady = false;
    const commitIfReady = () => {
      if (!runReady || !annotationReady) return;
      if (!runExists) {
        failure = new Error("This saved run no longer exists. Refresh the guest workspace before setting a baseline.");
        tx.abort();
        return;
      }
      if (runProjectId !== projectId) {
        failure = new Error("Choose a baseline from the selected project.");
        tx.abort();
        return;
      }
      tx.objectStore(WORKSPACE_STORE_NAME).put(settings);
    };
    lookup.onsuccess = () => { runExists = Boolean(lookup.result); runReady = true; commitIfReady(); };
    lookup.onerror = () => { failure = lookup.error ?? new Error("Could not find the selected baseline run."); tx.abort(); };
    annotationLookup.onsuccess = () => {
      const annotation = annotationLookup.result as GuestRunAnnotation | undefined;
      runProjectId = annotation?.project_id ?? DEFAULT_GUEST_PROJECT_ID;
      annotationReady = true;
      commitIfReady();
    };
    annotationLookup.onerror = () => { failure = annotationLookup.error ?? new Error("Could not verify the selected baseline project."); tx.abort(); };
    tx.oncomplete = () => { db.close(); resolve(); };
    tx.onabort = () => { db.close(); reject(actionableGuestTransactionError(failure, tx.error, "Could not save the guest baseline.")); };
    tx.onerror = () => { db.close(); reject(actionableGuestTransactionError(failure, tx.error, "Could not save the guest baseline.")); };
  });
}

export async function listGuestRunAnnotations(): Promise<Record<string, GuestRunAnnotation>> {
  const db = await openDatabase();
  return new Promise((resolve, reject) => {
    const tx = db.transaction(ANNOTATION_STORE_NAME, "readonly");
    const request = tx.objectStore(ANNOTATION_STORE_NAME).getAll();
    request.onsuccess = () => {
      const valid: [string, GuestRunAnnotation][] = [];
      for (const saved of request.result as GuestRunAnnotation[]) {
        if (!saved || typeof saved !== "object" || saved.schema_version !== 1 || !Number.isFinite(Date.parse(saved.updated_at))) continue;
        try {
          const withProject = createGuestRunAnnotation(saved.run_id, { notes: saved.notes, tags: saved.tags, project_id: saved.project_id ?? DEFAULT_GUEST_PROJECT_ID, ...(saved.experiment_id ? { experiment_id: saved.experiment_id } : {}) });
          valid.push([saved.run_id, { ...withProject, updated_at: saved.updated_at }]);
        } catch {
          // Treat malformed same-origin storage as untrusted local input and omit it from the editor.
        }
      }
      resolve(Object.fromEntries(valid));
    };
    request.onerror = () => reject(actionableGuestStorageError(request.error ?? new Error("Could not read guest run notes and tags."), "Could not read guest run notes and tags."));
    tx.oncomplete = () => db.close();
    tx.onerror = () => reject(actionableGuestTransactionError(null, tx.error, "Could not read guest run notes and tags."));
  });
}

export async function saveGuestRunAnnotation(runId: string, input: GuestRunAnnotationInput): Promise<GuestRunAnnotation> {
  const db = await openDatabase();
  return new Promise((resolve, reject) => {
    const tx = db.transaction([STORE_NAME, ANNOTATION_STORE_NAME, LINEAGE_STORE_NAME, DRAFT_STORE_NAME, EXPERIMENT_STORE_NAME, LAB_ARTIFACT_STORE_NAME], "readwrite");
    const runs = tx.objectStore(STORE_NAME);
    const lookup = runs.get(runId);
    const existingAnnotationRequest = tx.objectStore(ANNOTATION_STORE_NAME).get(runId);
    let failure: Error | null = null;
    let existingRuns: GuestRunSnapshot[] | null = null;
    let existingAnnotations: GuestRunAnnotation[] | null = null;
    let foundRun = false;
    let existingAnnotation: GuestRunAnnotation | undefined;
    let annotation: GuestRunAnnotation | null = null;
    let savedAnnotation: GuestRunAnnotation | null = null;
    const annotations = tx.objectStore(ANNOTATION_STORE_NAME);
    const allRunsRequest = runs.getAll();
    const allAnnotationsRequest = annotations.getAll();
    const allLineageRequest = tx.objectStore(LINEAGE_STORE_NAME).getAll();
    const allDraftsRequest = tx.objectStore(DRAFT_STORE_NAME).getAll();
    const allExperimentsRequest = tx.objectStore(EXPERIMENT_STORE_NAME).getAll();
    const allLabArtifactsRequest = tx.objectStore(LAB_ARTIFACT_STORE_NAME).getAll();
    let existingLineage: GuestRunLineage[] | null = null;
    let existingDrafts: GuestRunDraft[] | null = null;
    let existingExperiments: GuestExperiment[] | null = null;
    let existingLabArtifacts: GuestLabArtifactRecord[] | null = null;
    const commitIfReady = () => {
      if (!foundRun || !annotation || existingRuns === null || existingAnnotations === null || existingLineage === null || existingDrafts === null || existingExperiments === null || existingLabArtifacts === null) return;
      const usedBytes = estimateGuestWorkspaceBytes(
        existingRuns,
        existingAnnotations.filter((item) => item.run_id !== runId),
        existingLineage,
        existingDrafts,
        existingExperiments,
        existingLabArtifacts,
      );
      if (usedBytes + estimateBytes(annotation) > GUEST_WORKSPACE_BYTES_LIMIT) {
        failure = new Error("Guest history reached its 10 MB storage budget. Export a run or clear local history before saving notes.");
        tx.abort();
        return;
      }
      annotations.put(annotation);
      savedAnnotation = annotation;
    };
    lookup.onsuccess = () => {
      if (!lookup.result) {
        failure = new Error("This saved run no longer exists. Refresh the guest workspace before editing its notes.");
        tx.abort();
        return;
      }
      foundRun = true;
      commitIfReady();
    };
    lookup.onerror = () => { failure = lookup.error ?? new Error("Could not find the saved run."); tx.abort(); };
    allRunsRequest.onsuccess = () => { existingRuns = allRunsRequest.result as GuestRunSnapshot[]; commitIfReady(); };
    allAnnotationsRequest.onsuccess = () => { existingAnnotations = allAnnotationsRequest.result as GuestRunAnnotation[]; commitIfReady(); };
    allLineageRequest.onsuccess = () => { existingLineage = allLineageRequest.result as GuestRunLineage[]; commitIfReady(); };
    allDraftsRequest.onsuccess = () => { existingDrafts = allDraftsRequest.result as GuestRunDraft[]; commitIfReady(); };
    allExperimentsRequest.onsuccess = () => { existingExperiments = allExperimentsRequest.result as GuestExperiment[]; commitIfReady(); };
    allLabArtifactsRequest.onsuccess = () => { existingLabArtifacts = allLabArtifactsRequest.result as GuestLabArtifactRecord[]; commitIfReady(); };
    existingAnnotationRequest.onsuccess = () => {
      existingAnnotation = existingAnnotationRequest.result as GuestRunAnnotation | undefined;
      try {
        annotation = createGuestRunAnnotation(runId, {
          ...input,
          project_id: input.project_id ?? existingAnnotation?.project_id ?? DEFAULT_GUEST_PROJECT_ID,
          ...((input.experiment_id ?? existingAnnotation?.experiment_id) ? { experiment_id: input.experiment_id ?? existingAnnotation?.experiment_id } : {}),
        });
      } catch (error) { failure = error instanceof Error ? error : new Error(String(error)); tx.abort(); return; }
      commitIfReady();
    };
    existingAnnotationRequest.onerror = () => { failure = existingAnnotationRequest.error ?? new Error("Could not read existing run metadata."); tx.abort(); };
    tx.oncomplete = () => {
      db.close();
      if (savedAnnotation) resolve(savedAnnotation);
      else reject(new Error("Could not save guest run notes."));
    };
    tx.onabort = () => { db.close(); reject(actionableGuestTransactionError(failure, tx.error, "Could not save guest run notes.")); };
    tx.onerror = () => { db.close(); reject(actionableGuestTransactionError(failure, tx.error, "Could not save guest run notes.")); };
  });
}

export async function setGuestRunProject(runId: string, projectId: string): Promise<GuestRunAnnotation> {
  if (!/^[0-9a-f-]{36}$/i.test(runId)
    || (projectId !== DEFAULT_GUEST_PROJECT_ID && !/^[0-9a-f-]{36}$/i.test(projectId))) {
    throw new Error("Select a valid saved run and guest project.");
  }
  const db = await openDatabase();
  return new Promise((resolve, reject) => {
    const tx = db.transaction([STORE_NAME, ANNOTATION_STORE_NAME, PROJECT_STORE_NAME, LINEAGE_STORE_NAME, DRAFT_STORE_NAME, LAB_ARTIFACT_STORE_NAME], "readwrite");
    const runs = tx.objectStore(STORE_NAME);
    const annotations = tx.objectStore(ANNOTATION_STORE_NAME);
    const runRequest = runs.get(runId);
    const annotationRequest = annotations.get(runId);
    const allRunsRequest = runs.getAll();
    const allAnnotationsRequest = annotations.getAll();
    const allLineageRequest = tx.objectStore(LINEAGE_STORE_NAME).getAll();
    const allDraftsRequest = tx.objectStore(DRAFT_STORE_NAME).getAll();
    const allLabArtifactsRequest = tx.objectStore(LAB_ARTIFACT_STORE_NAME).getAll();
    const projectRequest = projectId === DEFAULT_GUEST_PROJECT_ID ? null : tx.objectStore(PROJECT_STORE_NAME).get(projectId);
    let runExists = false;
    let runReady = false;
    let annotation: GuestRunAnnotation | undefined;
    let annotationReady = false;
    let existingRuns: GuestRunSnapshot[] | null = null;
    let existingAnnotations: GuestRunAnnotation[] | null = null;
    let existingLineage: GuestRunLineage[] | null = null;
    let existingDrafts: GuestRunDraft[] | null = null;
    let existingLabArtifacts: GuestLabArtifactRecord[] | null = null;
    let projectExists = projectId === DEFAULT_GUEST_PROJECT_ID;
    let projectReady = projectId === DEFAULT_GUEST_PROJECT_ID;
    let failure: Error | null = null;
    const commitIfReady = () => {
      if (!runReady || !annotationReady || !projectReady || existingRuns === null || existingAnnotations === null || existingLineage === null || existingDrafts === null || existingLabArtifacts === null) return;
      if (!runExists) {
        failure = new Error("This saved run no longer exists. Refresh the guest workspace before moving it.");
        tx.abort();
        return;
      }
      if (existingDrafts.some((draft) => draft.parent_run_id === runId)) {
        failure = new Error("Delete or save this run's open fork drafts before moving it to another project.");
        tx.abort();
        return;
      }
      if (annotation?.experiment_id) {
        failure = new Error("Unassign this run from its experiment before moving it to another project.");
        tx.abort();
        return;
      }
      if (!projectExists) {
        failure = new Error("This guest project no longer exists. Refresh the workspace and try again.");
        tx.abort();
        return;
      }
      try {
        const updated = createGuestRunAnnotation(runId, {
          notes: annotation?.notes ?? "",
          tags: annotation?.tags ?? [],
          project_id: projectId,
        });
        const usedBytes = estimateGuestWorkspaceBytes(
          existingRuns,
          existingAnnotations.filter((savedAnnotation) => savedAnnotation.run_id !== runId),
          existingLineage,
          existingDrafts,
          [],
          existingLabArtifacts,
        );
        if (usedBytes + estimateBytes(updated) > GUEST_WORKSPACE_BYTES_LIMIT) {
          failure = new Error("Guest history reached its 10 MB storage budget. Export a run or clear local history before moving it.");
          tx.abort();
          return;
        }
        annotations.put(updated);
        annotation = updated;
      } catch (error) {
        failure = error instanceof Error ? error : new Error(String(error));
        tx.abort();
      }
    };
    runRequest.onsuccess = () => { runExists = Boolean(runRequest.result); runReady = true; commitIfReady(); };
    runRequest.onerror = () => { failure = runRequest.error ?? new Error("Could not find the saved run."); tx.abort(); };
    annotationRequest.onsuccess = () => { annotation = annotationRequest.result as GuestRunAnnotation | undefined; annotationReady = true; commitIfReady(); };
    annotationRequest.onerror = () => { failure = annotationRequest.error ?? new Error("Could not read run metadata."); tx.abort(); };
    allRunsRequest.onsuccess = () => { existingRuns = allRunsRequest.result as GuestRunSnapshot[]; commitIfReady(); };
    allAnnotationsRequest.onsuccess = () => { existingAnnotations = allAnnotationsRequest.result as GuestRunAnnotation[]; commitIfReady(); };
    allLineageRequest.onsuccess = () => { existingLineage = allLineageRequest.result as GuestRunLineage[]; commitIfReady(); };
    allDraftsRequest.onsuccess = () => { existingDrafts = allDraftsRequest.result as GuestRunDraft[]; commitIfReady(); };
    allLabArtifactsRequest.onsuccess = () => { existingLabArtifacts = allLabArtifactsRequest.result as GuestLabArtifactRecord[]; commitIfReady(); };
    if (projectRequest) {
      projectRequest.onsuccess = () => { projectExists = Boolean(projectRequest.result); projectReady = true; commitIfReady(); };
      projectRequest.onerror = () => { failure = projectRequest.error ?? new Error("Could not verify guest project."); tx.abort(); };
    }
    tx.oncomplete = () => { db.close(); resolve(annotation!); };
    tx.onabort = () => { db.close(); reject(actionableGuestTransactionError(failure, tx.error, "Could not move the saved run.")); };
    tx.onerror = () => { db.close(); reject(actionableGuestTransactionError(failure, tx.error, "Could not move the saved run.")); };
  });
}

export async function listGuestRuns(): Promise<GuestRunSnapshot[]> {
  const db = await openDatabase();
  return new Promise((resolve, reject) => {
    const tx = db.transaction(STORE_NAME, "readonly");
    const request = tx.objectStore(STORE_NAME).getAll();
    request.onsuccess = () => {
      const valid: GuestRunSnapshot[] = [];
      for (const candidate of request.result as unknown[]) {
        try {
          validateSavedRunForExport(candidate as GuestRunSnapshot);
          valid.push(candidate as GuestRunSnapshot);
        } catch {
          // Treat malformed same-origin storage as untrusted input and keep it out of replay/export.
        }
      }
      resolve(valid.sort((a, b) => b.created_at.localeCompare(a.created_at)));
    };
    request.onerror = () => reject(actionableGuestStorageError(request.error ?? new Error("Could not read guest run history."), "Could not read guest run history."));
    tx.oncomplete = () => db.close();
    tx.onerror = () => reject(actionableGuestTransactionError(null, tx.error, "Could not read guest run history."));
  });
}

export async function listGuestLabArtifacts(projectId?: string): Promise<GuestLabArtifactRecord[]> {
  const db = await openDatabase();
  return new Promise((resolve, reject) => {
    const tx = db.transaction(LAB_ARTIFACT_STORE_NAME, "readonly");
    const request = tx.objectStore(LAB_ARTIFACT_STORE_NAME).getAll();
    request.onsuccess = async () => {
      const valid: GuestLabArtifactRecord[] = [];
      for (const candidate of request.result as unknown[]) {
        if (!candidate || typeof candidate !== "object" || Array.isArray(candidate)) continue;
        const saved = candidate as GuestLabArtifactRecord;
        try {
          if (saved.schema_version !== 1 || saved.id !== `${saved.module_id}:${saved.envelope?.run_id}`
            || (saved.project_id !== DEFAULT_GUEST_PROJECT_ID && !/^[0-9a-f-]{36}$/i.test(saved.project_id))
            || typeof saved.title !== "string" || !saved.title.trim() || saved.title.length > 80
            || saved.byte_length !== estimateBytes({ ...saved, byte_length: 0 }) || saved.byte_length > GUEST_LAB_ARTIFACT_BYTES_LIMIT
            || (projectId && saved.project_id !== projectId)) continue;
          await validateGuestLabRunArtifact(saved.envelope);
          valid.push(saved);
        } catch {
          // Same-origin IndexedDB is treated as untrusted; unsupported or corrupt artifacts are not replayed.
        }
      }
      resolve(valid.sort((left, right) => right.created_at.localeCompare(left.created_at)));
    };
    request.onerror = () => reject(actionableGuestStorageError(request.error ?? new Error("Could not read saved local lab artifacts."), "Could not read saved local lab artifacts."));
    tx.oncomplete = () => db.close();
    tx.onerror = () => reject(actionableGuestTransactionError(null, tx.error, "Could not read saved local lab artifacts."));
  });
}

/** Save a checksummed, semantically validated artifact into a local guest project. */
export async function saveGuestLabArtifact(value: unknown, projectId = DEFAULT_GUEST_PROJECT_ID, title?: string): Promise<GuestLabArtifactRecord> {
  if ((projectId !== DEFAULT_GUEST_PROJECT_ID && !/^[0-9a-f-]{36}$/i.test(projectId))) throw new Error("Choose a valid local project before saving this lab artifact.");
  const envelope = await validateGuestLabRunArtifact(value);
  const moduleId = envelope.module_id as GuestLabArtifactModule;
  const savedTitle = title?.trim() || `${moduleId} · ${envelope.run_id.slice(0, 8)}`;
  if (!savedTitle || savedTitle.length > 80 || /[\u0000-\u001f\u007f]/.test(savedTitle)) throw new Error("Artifact titles must contain 1–80 readable characters.");
  const id = `${moduleId}:${envelope.run_id}`;
  const record = { schema_version: 1 as const, id, project_id: projectId, title: savedTitle, module_id: moduleId, created_at: envelope.created_at, byte_length: 0, envelope };
  record.byte_length = estimateBytes(record);
  if (record.byte_length > GUEST_LAB_ARTIFACT_BYTES_LIMIT) throw new Error("This lab artifact exceeds the local 2 MiB per-artifact limit.");
  const db = await openDatabase();
  return new Promise((resolve, reject) => {
    const tx = db.transaction([LAB_ARTIFACT_STORE_NAME, STORE_NAME, ANNOTATION_STORE_NAME, LINEAGE_STORE_NAME, DRAFT_STORE_NAME, EXPERIMENT_STORE_NAME, PROJECT_STORE_NAME], "readwrite");
    const artifactStore = tx.objectStore(LAB_ARTIFACT_STORE_NAME);
    const existingLookup = artifactStore.get(id);
    const artifactsLookup = artifactStore.getAll();
    const runsLookup = tx.objectStore(STORE_NAME).getAll();
    const annotationsLookup = tx.objectStore(ANNOTATION_STORE_NAME).getAll();
    const lineageLookup = tx.objectStore(LINEAGE_STORE_NAME).getAll();
    const draftsLookup = tx.objectStore(DRAFT_STORE_NAME).getAll();
    const experimentsLookup = tx.objectStore(EXPERIMENT_STORE_NAME).getAll();
    const projectLookup = projectId === DEFAULT_GUEST_PROJECT_ID ? null : tx.objectStore(PROJECT_STORE_NAME).get(projectId);
    let existing: GuestLabArtifactRecord | undefined;
    let artifacts: GuestLabArtifactRecord[] | null = null;
    let runs: GuestRunSnapshot[] | null = null;
    let annotations: GuestRunAnnotation[] | null = null;
    let lineage: GuestRunLineage[] | null = null;
    let drafts: GuestRunDraft[] | null = null;
    let experiments: GuestExperiment[] | null = null;
    let projectExists: boolean | null = projectId === DEFAULT_GUEST_PROJECT_ID;
    let failure: Error | null = null;
    let committed = false;
    const commit = () => {
      if (committed || artifacts === null || runs === null || annotations === null || lineage === null || drafts === null || experiments === null || projectExists === null) return;
      if (!projectExists) { failure = new Error("The selected local project no longer exists. Refresh and try again."); tx.abort(); return; }
      if (existing) {
        if (existing.project_id !== projectId || JSON.stringify(existing.envelope) !== JSON.stringify(envelope)) {
          failure = new Error("This immutable lab run ID already exists in a different local project or with different contents."); tx.abort(); return;
        }
        committed = true;
        return;
      }
      if (artifacts.length >= GUEST_LAB_ARTIFACT_LIMIT) { failure = new Error("The local lab artifact library is full (25 records). Export or delete an artifact before saving another."); tx.abort(); return; }
      const used = estimateGuestWorkspaceBytes(runs, annotations, lineage, drafts, experiments, artifacts);
      if (used + record.byte_length > GUEST_WORKSPACE_BYTES_LIMIT) { failure = new Error("Guest workspace reached its 10 MiB aggregate budget. Export or clear local data before saving this artifact."); tx.abort(); return; }
      artifactStore.add(record);
      committed = true;
    };
    existingLookup.onsuccess = () => { existing = existingLookup.result as GuestLabArtifactRecord | undefined; commit(); };
    existingLookup.onerror = () => { failure = existingLookup.error ?? new Error("Could not inspect the existing lab artifact."); tx.abort(); };
    artifactsLookup.onsuccess = () => { artifacts = artifactsLookup.result as GuestLabArtifactRecord[]; commit(); };
    runsLookup.onsuccess = () => { runs = runsLookup.result as GuestRunSnapshot[]; commit(); };
    annotationsLookup.onsuccess = () => { annotations = annotationsLookup.result as GuestRunAnnotation[]; commit(); };
    lineageLookup.onsuccess = () => { lineage = lineageLookup.result as GuestRunLineage[]; commit(); };
    draftsLookup.onsuccess = () => { drafts = draftsLookup.result as GuestRunDraft[]; commit(); };
    experimentsLookup.onsuccess = () => { experiments = experimentsLookup.result as GuestExperiment[]; commit(); };
    if (projectLookup) { projectLookup.onsuccess = () => { projectExists = Boolean(projectLookup.result); commit(); }; projectLookup.onerror = () => { failure = projectLookup.error ?? new Error("Could not verify the selected project."); tx.abort(); }; }
      tx.oncomplete = () => { db.close(); notifyGuestLabArtifactsChanged(); resolve(record); };
    tx.onabort = () => { db.close(); reject(actionableGuestTransactionError(failure, tx.error, "Could not save the local lab artifact.")); };
    tx.onerror = () => { db.close(); reject(actionableGuestTransactionError(failure, tx.error, "Could not save the local lab artifact.")); };
  });
}

export async function importGuestLabArtifact(value: unknown, projectId = DEFAULT_GUEST_PROJECT_ID): Promise<GuestLabArtifactRecord> {
  return saveGuestLabArtifact(value, projectId);
}

export async function deleteGuestLabArtifact(id: string): Promise<void> {
  if (typeof id !== "string" || id.length > 160 || !id.includes(":")) throw new Error("Choose a valid local lab artifact.");
  const db = await openDatabase();
  return new Promise((resolve, reject) => {
    const tx = db.transaction(LAB_ARTIFACT_STORE_NAME, "readwrite");
    tx.objectStore(LAB_ARTIFACT_STORE_NAME).delete(id);
    tx.oncomplete = () => { db.close(); notifyGuestLabArtifactsChanged(); resolve(); };
    tx.onabort = () => { db.close(); reject(actionableGuestTransactionError(null, tx.error, "Could not delete the local lab artifact.")); };
    tx.onerror = () => { db.close(); reject(actionableGuestTransactionError(null, tx.error, "Could not delete the local lab artifact.")); };
  });
}

export async function saveGuestRun(input: CreateGuestRunInput, projectId = DEFAULT_GUEST_PROJECT_ID, parentRunId: string | null = null, replacingDraftId: string | null = null, experimentId: string | null = null): Promise<GuestRunSnapshot> {
  if ((projectId !== DEFAULT_GUEST_PROJECT_ID && !/^[0-9a-f-]{36}$/i.test(projectId))
    || (experimentId !== null && !/^[0-9a-f-]{36}$/i.test(experimentId))) throw new Error("Select a valid guest project and local experiment before saving this run.");
  const snapshot = createGuestRunSnapshot(input);
  const initialAnnotation = createGuestRunAnnotation(snapshot.id, { notes: "", tags: [], project_id: projectId, ...(experimentId ? { experiment_id: experimentId } : {}) });
  const lineage = createGuestRunLineage(snapshot.id, parentRunId);
  const db = await openDatabase();
  return new Promise((resolve, reject) => {
    const tx = db.transaction([STORE_NAME, ANNOTATION_STORE_NAME, PROJECT_STORE_NAME, LINEAGE_STORE_NAME, DRAFT_STORE_NAME, EXPERIMENT_STORE_NAME, LAB_ARTIFACT_STORE_NAME], "readwrite");
    const store = tx.objectStore(STORE_NAME);
    const getAll = store.getAll();
    const getAnnotations = tx.objectStore(ANNOTATION_STORE_NAME).getAll();
    const lineageStore = tx.objectStore(LINEAGE_STORE_NAME);
    const getLineage = lineageStore.getAll();
    const draftsStore = tx.objectStore(DRAFT_STORE_NAME);
    const getDrafts = draftsStore.getAll();
    const getExperiments = tx.objectStore(EXPERIMENT_STORE_NAME).getAll();
    const getLabArtifacts = tx.objectStore(LAB_ARTIFACT_STORE_NAME).getAll();
    const getProject = projectId === DEFAULT_GUEST_PROJECT_ID ? null : tx.objectStore(PROJECT_STORE_NAME).get(projectId);
    const selectedExperimentLookup = experimentId ? tx.objectStore(EXPERIMENT_STORE_NAME).get(experimentId) : null;
    const parentLookup = parentRunId ? store.get(parentRunId) : null;
    const parentAnnotationLookup = parentRunId ? tx.objectStore(ANNOTATION_STORE_NAME).get(parentRunId) : null;
    let existingRuns: GuestRunSnapshot[] | null = null;
    let existingAnnotations: GuestRunAnnotation[] | null = null;
    let existingLineage: GuestRunLineage[] | null = null;
    let existingDrafts: GuestRunDraft[] | null = null;
    let existingExperiments: GuestExperiment[] | null = null;
    let existingLabArtifacts: GuestLabArtifactRecord[] | null = null;
    let selectedExperiment: GuestExperiment | null | undefined = experimentId ? null : undefined;
    let selectedExperimentReady = !experimentId;
    let projectExists: boolean | null = projectId === DEFAULT_GUEST_PROJECT_ID;
    let parentExists: boolean | null = parentRunId === null;
    let parentProjectId = DEFAULT_GUEST_PROJECT_ID;
    let failure: Error | null = null;
    const addIfReady = () => {
      if (existingRuns === null || existingAnnotations === null || existingLineage === null || existingDrafts === null || existingExperiments === null || existingLabArtifacts === null || projectExists === null || parentExists === null || !selectedExperimentReady) return;
      if (!projectExists) {
        failure = new Error("This guest project no longer exists. Refresh the workspace before saving.");
        tx.abort();
        return;
      }
      if (!parentExists) {
        failure = new Error("The selected parent run no longer exists. Refresh the workspace before branching.");
        tx.abort();
        return;
      }
      if (parentRunId && parentProjectId !== projectId) {
        failure = new Error("A saved run can only branch inside the same guest project.");
        tx.abort();
        return;
      }
      if (experimentId && (!selectedExperiment || selectedExperiment.project_id !== projectId)) {
        failure = new Error("The selected experiment must belong to the active project.");
        tx.abort();
        return;
      }
      const replacingDraft = replacingDraftId ? existingDrafts.find((draft) => draft.id === replacingDraftId) : undefined;
      if (replacingDraftId && (!replacingDraft || replacingDraft.parent_run_id !== parentRunId || replacingDraft.project_id !== projectId)) {
        failure = new Error("The selected draft no longer matches this project and parent. Refresh before saving.");
        tx.abort();
        return;
      }
      const usedBytes = estimateGuestWorkspaceBytes(existingRuns, existingAnnotations, existingLineage,
        existingDrafts.filter((draft) => draft.id !== replacingDraftId), existingExperiments, existingLabArtifacts);
      if (existingRuns.length >= GUEST_RUN_LIMIT) {
        failure = new Error("Guest history is full (25 runs). Export a run or clear local history before saving again.");
        tx.abort();
        return;
      }
      if (usedBytes + snapshot.byte_length + estimateBytes(initialAnnotation) + estimateBytes(lineage) > GUEST_WORKSPACE_BYTES_LIMIT) {
        failure = new Error("Guest history reached its 10 MB storage budget. Export a run or clear local history before saving again.");
        tx.abort();
        return;
      }
      store.add(snapshot);
      tx.objectStore(ANNOTATION_STORE_NAME).add(initialAnnotation);
      lineageStore.add(lineage);
      if (replacingDraftId) draftsStore.delete(replacingDraftId);
    };
    getAll.onsuccess = () => { existingRuns = getAll.result as GuestRunSnapshot[]; addIfReady(); };
    getAnnotations.onsuccess = () => { existingAnnotations = getAnnotations.result as GuestRunAnnotation[]; addIfReady(); };
    getLineage.onsuccess = () => { existingLineage = getLineage.result as GuestRunLineage[]; addIfReady(); };
    getDrafts.onsuccess = () => { existingDrafts = getDrafts.result as GuestRunDraft[]; addIfReady(); };
    getExperiments.onsuccess = () => { existingExperiments = getExperiments.result as GuestExperiment[]; addIfReady(); };
    getLabArtifacts.onsuccess = () => { existingLabArtifacts = getLabArtifacts.result as GuestLabArtifactRecord[]; addIfReady(); };
    getLabArtifacts.onerror = () => { failure = getLabArtifacts.error ?? new Error("Could not inspect saved lab artifacts."); tx.abort(); };
    if (getProject) {
      getProject.onsuccess = () => { projectExists = Boolean(getProject.result); addIfReady(); };
      getProject.onerror = () => { failure = getProject.error ?? new Error("Could not verify the selected guest project."); tx.abort(); };
    }
    if (parentLookup && parentAnnotationLookup) {
      parentLookup.onsuccess = () => { parentExists = Boolean(parentLookup.result); addIfReady(); };
      parentLookup.onerror = () => { failure = parentLookup.error ?? new Error("Could not verify the parent run."); tx.abort(); };
      parentAnnotationLookup.onsuccess = () => {
        const annotation = parentAnnotationLookup.result as GuestRunAnnotation | undefined;
        parentProjectId = annotation?.project_id ?? DEFAULT_GUEST_PROJECT_ID;
        addIfReady();
      };
      parentAnnotationLookup.onerror = () => { failure = parentAnnotationLookup.error ?? new Error("Could not verify the parent project."); tx.abort(); };
    }
    if (selectedExperimentLookup) {
      selectedExperimentLookup.onsuccess = () => { selectedExperiment = selectedExperimentLookup.result as GuestExperiment | undefined ?? null; selectedExperimentReady = true; addIfReady(); };
      selectedExperimentLookup.onerror = () => { failure = selectedExperimentLookup.error ?? new Error("Could not verify the selected experiment."); tx.abort(); };
    }
    tx.oncomplete = () => { db.close(); resolve(snapshot); };
    tx.onabort = () => {
      db.close();
      reject(actionableGuestTransactionError(failure, tx.error, "Could not save this guest run."));
    };
    tx.onerror = () => {
      db.close();
      reject(actionableGuestTransactionError(failure, tx.error, "Could not save this guest run."));
    };
  });
}

/** Import a downloaded snapshot without recomputing or changing its immutable run ID. */
export async function importGuestRunSnapshot(run: GuestRunSnapshot, parentRunId: string | null = null, project?: GuestProject, experimentId: string | null = null): Promise<void> {
  validateSavedRunForExport(run);
  const destination = project ?? { schema_version: 1 as const, id: DEFAULT_GUEST_PROJECT_ID, name: DEFAULT_GUEST_PROJECT_NAME, created_at: "1970-01-01T00:00:00.000Z" };
  if (destination.schema_version !== 1 || (destination.id !== DEFAULT_GUEST_PROJECT_ID && !/^[0-9a-f-]{36}$/i.test(destination.id))
    || !destination.name.trim() || destination.name.length > 60 || !Number.isFinite(Date.parse(destination.created_at))) {
    throw new Error("The downloaded cloud project does not match the local project contract.");
  }
  if (parentRunId !== null && (!/^[0-9a-f-]{36}$/i.test(parentRunId) || parentRunId === run.id)) {
    throw new Error("The downloaded run has invalid lineage metadata.");
  }
  if (experimentId !== null && !/^[0-9a-f-]{36}$/i.test(experimentId)) throw new Error("Select a valid local experiment before importing the run.");
  const snapshotBytes = estimateBytes(run);
  if (snapshotBytes > GUEST_RUN_BYTES_LIMIT) throw new Error("This downloaded run exceeds the local 2 MB per-run limit.");
  const lineage = createGuestRunLineage(run.id, parentRunId);
  const db = await openDatabase();
  return new Promise((resolve, reject) => {
    const tx = db.transaction([STORE_NAME, ANNOTATION_STORE_NAME, LINEAGE_STORE_NAME, DRAFT_STORE_NAME, PROJECT_STORE_NAME, EXPERIMENT_STORE_NAME, LAB_ARTIFACT_STORE_NAME], "readwrite");
    const runs = tx.objectStore(STORE_NAME);
    const existing = runs.get(run.id);
    const allRuns = runs.getAll();
    const allAnnotations = tx.objectStore(ANNOTATION_STORE_NAME).getAll();
    const allLineage = tx.objectStore(LINEAGE_STORE_NAME).getAll();
    const allDrafts = tx.objectStore(DRAFT_STORE_NAME).getAll();
    const projects = tx.objectStore(PROJECT_STORE_NAME);
    const experiments = tx.objectStore(EXPERIMENT_STORE_NAME);
    const existingProject = destination.id === DEFAULT_GUEST_PROJECT_ID ? null : projects.get(destination.id);
    const allProjects = projects.getAll();
    const allExperiments = experiments.getAll();
    const allLabArtifacts = tx.objectStore(LAB_ARTIFACT_STORE_NAME).getAll();
    const selectedExperimentLookup = experimentId ? experiments.get(experimentId) : null;
    let savedRuns: GuestRunSnapshot[] | null = null;
    let savedAnnotations: GuestRunAnnotation[] | null = null;
    let savedLineage: GuestRunLineage[] | null = null;
    let savedDrafts: GuestRunDraft[] | null = null;
    let savedProjects: GuestProject[] | null = null;
    let savedExperiments: GuestExperiment[] | null = null;
    let savedLabArtifacts: GuestLabArtifactRecord[] | null = null;
    let projectReady = destination.id === DEFAULT_GUEST_PROJECT_ID;
    let projectExists = projectReady;
    let selectedExperiment: GuestExperiment | null = null;
    let selectedExperimentReady = !experimentId;
    let existingRun: GuestRunSnapshot | undefined;
    let failure: Error | null = null;
    let complete = false;
    const commit = () => {
      if (complete || savedRuns === null || savedAnnotations === null || savedLineage === null || savedDrafts === null || savedProjects === null
        || savedExperiments === null || savedLabArtifacts === null || !projectReady || !selectedExperimentReady) return;
      complete = true;
      if (!projectExists) {
        if (destination.id !== DEFAULT_GUEST_PROJECT_ID && savedProjects.length >= GUEST_PROJECT_LIMIT) {
          failure = new Error("This browser already has 10 named local projects. Remove an empty project before importing another.");
          tx.abort();
          return;
        }
        projects.add(destination);
      }
      if (existingRun) {
        if (canonicalValue(existingRun) !== canonicalValue(run)) {
          failure = new Error("A different local run already uses this cloud run ID.");
          tx.abort();
          return;
        }
        return;
      }
      if (experimentId && (!selectedExperiment || selectedExperiment.project_id !== destination.id)) {
        failure = new Error("The selected experiment must belong to the import destination project.");
        tx.abort();
        return;
      }
      if (savedRuns.length >= GUEST_RUN_LIMIT) {
        failure = new Error("Guest history is full (25 runs). Export or clear local history before importing.");
        tx.abort();
        return;
      }
      const annotation = createGuestRunAnnotation(run.id, { notes: "", tags: [], project_id: destination.id, ...(experimentId ? { experiment_id: experimentId } : {}) });
      const usedBytes = estimateGuestWorkspaceBytes(savedRuns, savedAnnotations, savedLineage, savedDrafts, savedExperiments, savedLabArtifacts);
      if (usedBytes + snapshotBytes + estimateBytes(annotation) + estimateBytes(lineage) > GUEST_WORKSPACE_BYTES_LIMIT) {
        failure = new Error("Guest history reached its 10 MB storage budget. Export or clear local history before importing.");
        tx.abort();
        return;
      }
      runs.add(run);
      tx.objectStore(ANNOTATION_STORE_NAME).add(annotation);
      tx.objectStore(LINEAGE_STORE_NAME).add(lineage);
    };
    existing.onsuccess = () => { existingRun = existing.result as GuestRunSnapshot | undefined; commit(); };
    existing.onerror = () => { failure = existing.error ?? new Error("Could not inspect local runs before importing."); tx.abort(); };
    allRuns.onsuccess = () => { savedRuns = allRuns.result as GuestRunSnapshot[]; commit(); };
    allAnnotations.onsuccess = () => { savedAnnotations = allAnnotations.result as GuestRunAnnotation[]; commit(); };
    allLineage.onsuccess = () => { savedLineage = allLineage.result as GuestRunLineage[]; commit(); };
    allDrafts.onsuccess = () => { savedDrafts = allDrafts.result as GuestRunDraft[]; commit(); };
    allExperiments.onsuccess = () => { savedExperiments = allExperiments.result as GuestExperiment[]; commit(); };
    allExperiments.onerror = () => { failure = allExperiments.error ?? new Error("Could not inspect local experiments before importing."); tx.abort(); };
    allLabArtifacts.onsuccess = () => { savedLabArtifacts = allLabArtifacts.result as GuestLabArtifactRecord[]; commit(); };
    allLabArtifacts.onerror = () => { failure = allLabArtifacts.error ?? new Error("Could not inspect local lab artifacts before importing."); tx.abort(); };
    allProjects.onsuccess = () => { savedProjects = allProjects.result as GuestProject[]; commit(); };
    allProjects.onerror = () => { failure = allProjects.error ?? new Error("Could not inspect local projects before importing."); tx.abort(); };
    if (existingProject) {
      existingProject.onsuccess = () => {
        const found = existingProject.result as GuestProject | undefined;
        projectExists = Boolean(found);
        if (found && found.name !== destination.name) {
          failure = new Error("A different local project already uses this cloud project ID.");
          tx.abort();
          return;
        }
        projectReady = true;
        commit();
      };
      existingProject.onerror = () => { failure = existingProject.error ?? new Error("Could not inspect the destination project."); tx.abort(); };
    }
    if (selectedExperimentLookup) {
      selectedExperimentLookup.onsuccess = () => { selectedExperiment = selectedExperimentLookup.result as GuestExperiment | undefined ?? null; selectedExperimentReady = true; commit(); };
      selectedExperimentLookup.onerror = () => { failure = selectedExperimentLookup.error ?? new Error("Could not verify the destination experiment."); tx.abort(); };
    }
    tx.oncomplete = () => { db.close(); resolve(); };
    tx.onabort = () => { db.close(); reject(actionableGuestTransactionError(failure, tx.error, "Could not import the cloud run into this browser.")); };
    tx.onerror = () => { db.close(); reject(actionableGuestTransactionError(failure, tx.error, "Could not import the cloud run into this browser.")); };
  });
}

export async function clearGuestRuns(): Promise<void> {
  const db = await openDatabase();
  return new Promise((resolve, reject) => {
    const tx = db.transaction([STORE_NAME, ANNOTATION_STORE_NAME, WORKSPACE_STORE_NAME, LINEAGE_STORE_NAME, DRAFT_STORE_NAME, SYNC_OUTBOX_STORE_NAME, EXPERIMENT_STORE_NAME, LAB_ARTIFACT_STORE_NAME], "readwrite");
    tx.objectStore(STORE_NAME).clear();
    tx.objectStore(ANNOTATION_STORE_NAME).clear();
    tx.objectStore(WORKSPACE_STORE_NAME).clear();
    tx.objectStore(LINEAGE_STORE_NAME).clear();
    tx.objectStore(DRAFT_STORE_NAME).clear();
    tx.objectStore(SYNC_OUTBOX_STORE_NAME).clear();
    tx.objectStore(EXPERIMENT_STORE_NAME).clear();
    tx.objectStore(LAB_ARTIFACT_STORE_NAME).clear();
    tx.oncomplete = () => { db.close(); notifyGuestLabArtifactsChanged(); resolve(); };
    tx.onerror = () => { db.close(); reject(actionableGuestTransactionError(null, tx.error, "Could not clear guest history.")); };
    tx.onabort = () => { db.close(); reject(actionableGuestTransactionError(null, tx.error, "Could not clear guest history.")); };
  });
}

export async function clearGuestWorkspace(): Promise<void> {
  // The user-requested dataset handoff lives in its own IndexedDB database.
  // Clear it only for the permanent all-local-data reset, not clearGuestRuns().
  await clearCsvHandoff();
  const db = await openDatabase();
  return new Promise((resolve, reject) => {
    const tx = db.transaction([
      STORE_NAME,
      ANNOTATION_STORE_NAME,
      WORKSPACE_STORE_NAME,
      PROJECT_STORE_NAME,
      LINEAGE_STORE_NAME,
      DRAFT_STORE_NAME,
      SYNC_OUTBOX_STORE_NAME,
      EXPERIMENT_STORE_NAME,
      LAB_ARTIFACT_STORE_NAME,
    ], "readwrite");
    for (const storeName of [
      STORE_NAME,
      ANNOTATION_STORE_NAME,
      WORKSPACE_STORE_NAME,
      PROJECT_STORE_NAME,
      LINEAGE_STORE_NAME,
      DRAFT_STORE_NAME,
      SYNC_OUTBOX_STORE_NAME,
      EXPERIMENT_STORE_NAME,
      LAB_ARTIFACT_STORE_NAME,
    ]) {
      tx.objectStore(storeName).clear();
    }
    tx.oncomplete = () => { db.close(); notifyGuestLabArtifactsChanged(); resolve(); };
    tx.onerror = () => { db.close(); reject(actionableGuestTransactionError(null, tx.error, "Could not reset the guest workspace.")); };
    tx.onabort = () => { db.close(); reject(actionableGuestTransactionError(null, tx.error, "Could not reset the guest workspace.")); };
  });
}

export function compareGuestRuns(baseline: GuestRunSnapshot, candidate: GuestRunSnapshot): GuestRunComparison {
  const fields = ["family", "algorithm", "dataset_name", "noise", "n_samples", "resolution", "seed"] as const;
  const changedParameters: { name: string; baseline: unknown; candidate: unknown }[] = fields.flatMap((name) => baseline.config[name] === candidate.config[name]
    ? [] : [{ name, baseline: baseline.config[name], candidate: candidate.config[name] }]);
  const baselineComponents = baseline.config.family === "dim-reduction" ? baseline.config.n_components : undefined;
  const candidateComponents = candidate.config.family === "dim-reduction" ? candidate.config.n_components : undefined;
  if (baselineComponents !== candidateComponents) changedParameters.push({ name: "n_components", baseline: baselineComponents, candidate: candidateComponents });
  const hyperparameterNames = new Set([...Object.keys(baseline.config.hyperparameters), ...Object.keys(candidate.config.hyperparameters)]);
  for (const name of hyperparameterNames) {
    const before = baseline.config.hyperparameters[name as keyof typeof baseline.config.hyperparameters];
    const after = candidate.config.hyperparameters[name as keyof typeof candidate.config.hyperparameters];
    if (before !== after) changedParameters.push({ name, baseline: before, candidate: after });
  }
  const baselineCsv = baseline.config.family === "classification" && baseline.config.dataset_name === "uploaded-csv" ? baseline.config : null;
  const candidateCsv = candidate.config.family === "classification" && candidate.config.dataset_name === "uploaded-csv" ? candidate.config : null;
  const baselineCustom = baseline.config.family === "classification" && baseline.config.dataset_name === "custom-points" ? baseline.config : null;
  const candidateCustom = candidate.config.family === "classification" && candidate.config.dataset_name === "custom-points" ? candidate.config : null;
  if (baselineCsv || candidateCsv) {
    const before = baselineCsv ? { sha256: baselineCsv.source_sha256, features: baselineCsv.feature_names, target: baselineCsv.target_name, classes: baselineCsv.class_names } : null;
    const after = candidateCsv ? { sha256: candidateCsv.source_sha256, features: candidateCsv.feature_names, target: candidateCsv.target_name, classes: candidateCsv.class_names } : null;
    if (canonicalValue(before) !== canonicalValue(after)) changedParameters.push({ name: "dataset mapping", baseline: before, candidate: after });
  }
  if (baselineCustom || candidateCustom) {
    const before = baselineCustom ? guestCustomPointsEvidenceDataset(baselineCustom) : null;
    const after = candidateCustom ? guestCustomPointsEvidenceDataset(candidateCustom) : null;
    if (before !== after) changedParameters.push({ name: "custom point dataset", baseline: baselineCustom ? `${baselineCustom.n_samples} points` : null, candidate: candidateCustom ? `${candidateCustom.n_samples} points` : null });
  }
  if (baseline.config.family === "clustering" || candidate.config.family === "clustering") {
    const compatibleInputs = baseline.config.family === "clustering" && candidate.config.family === "clustering"
      && "label_grid" in baseline.result && "label_grid" in candidate.result
      && baseline.config.dataset_name === candidate.config.dataset_name
      && baseline.config.noise === candidate.config.noise
      && baseline.config.n_samples === candidate.config.n_samples
      && baseline.config.seed === candidate.config.seed
      && canonicalValue(baseline.result.points) === canonicalValue(candidate.result.points);
    if (!compatibleInputs || !("label_grid" in baseline.result) || !("label_grid" in candidate.result)) {
      return {
        compatible: false,
        reason: "Cluster partition agreement requires matching built-in input rows, labels, noise, sample count, and seed.",
        changed_parameters: changedParameters,
        mean_absolute_grid_change: null,
        grid_change_label: "adjusted-rand-index",
        embedding_distance_rank_correlation: null,
        adjusted_rand_index: null,
      };
    }
    return {
      compatible: true,
      changed_parameters: changedParameters,
      mean_absolute_grid_change: null,
      grid_change_label: "adjusted-rand-index",
      embedding_distance_rank_correlation: null,
      adjusted_rand_index: adjustedRandIndex(baseline.result.metrics.sample_cluster_labels, candidate.result.metrics.sample_cluster_labels),
    };
  }
  if (baseline.config.family === "dim-reduction" || candidate.config.family === "dim-reduction") {
    const embeddingLabel = "embedding-distance-rank-correlation" as const;
    const sameInputs = baseline.config.family === "dim-reduction" && candidate.config.family === "dim-reduction"
      && "embedding" in baseline.result && "embedding" in candidate.result
      && baseline.config.dataset_name === candidate.config.dataset_name
      && baseline.config.noise === candidate.config.noise
      && baseline.config.n_samples === candidate.config.n_samples
      && baseline.config.seed === candidate.config.seed
      && baseline.config.n_components === candidate.config.n_components
      && canonicalValue(baseline.result.points) === canonicalValue(candidate.result.points);
    if (!sameInputs) {
      return {
        compatible: false,
        reason: "Embedding comparison requires the same built-in input rows, labels, noise, sample request, seed, and output dimensions.",
        changed_parameters: changedParameters,
        mean_absolute_grid_change: null,
        grid_change_label: embeddingLabel,
        embedding_distance_rank_correlation: null,
      };
    }
    if (!("embedding" in baseline.result) || !("embedding" in candidate.result)) {
      return {
        compatible: false,
        reason: "Saved output does not contain a dimensionality-reduction embedding.",
        changed_parameters: changedParameters,
        mean_absolute_grid_change: null,
        grid_change_label: embeddingLabel,
        embedding_distance_rank_correlation: null,
      };
    }
    const leftEmbedding = baseline.result.embedding;
    const rightEmbedding = candidate.result.embedding;
    if (leftEmbedding.length > 400) {
      return {
        compatible: false,
        reason: "Pairwise embedding comparison is limited to 400 rows to bound browser memory and sorting work.",
        changed_parameters: changedParameters,
        mean_absolute_grid_change: null,
        grid_change_label: embeddingLabel,
        embedding_distance_rank_correlation: null,
      };
    }
    return {
      compatible: true,
      changed_parameters: changedParameters,
      mean_absolute_grid_change: null,
      grid_change_label: embeddingLabel,
      embedding_distance_rank_correlation: spearmanCorrelation(pairwiseEmbeddingDistances(leftEmbedding), pairwiseEmbeddingDistances(rightEmbedding)),
    };
  }
  if (!("grid_bounds" in baseline.result) || !("grid_bounds" in candidate.result)
    || !("grid" in baseline.result) || !("grid" in candidate.result)) {
    return {
      compatible: false,
      reason: "Saved output does not contain a prediction grid.",
      changed_parameters: changedParameters,
      mean_absolute_grid_change: null,
      grid_change_label: "prediction-grid",
      embedding_distance_rank_correlation: null,
    };
  }
  const baselineClassCount = baseline.config.family === "classification"
    ? baselineCsv?.class_names.length ?? baselineCustom?.class_names.length ?? localSyntheticClassificationClassCount(baseline.config.dataset_name)
    : null;
  const gridChangeLabel = baseline.config.family === "classification"
    ? (baselineClassCount !== null && baselineClassCount > 2 ? "class-grid" : "probability-grid")
    : "prediction-grid";
  const boundNames: (keyof GuestRunResultBase["grid_bounds"])[] = ["x_min", "x_max", "y_min", "y_max"];
  const baselineGridResult = baseline.result as GuestClassificationRunResult | GuestRegressionRunResult;
  const candidateGridResult = candidate.result as GuestClassificationRunResult | GuestRegressionRunResult;
  const samePlotBounds = boundNames.every((name) => Math.abs(baselineGridResult.grid_bounds[name] - candidateGridResult.grid_bounds[name]) <= 1e-12);
  const sameTask = baseline.config.family === candidate.config.family
    && baseline.config.dataset_name === candidate.config.dataset_name
    && baseline.config.noise === candidate.config.noise
    && baseline.config.n_samples === candidate.config.n_samples
    && baseline.config.seed === candidate.config.seed
    && baseline.config.resolution === candidate.config.resolution
    && canonicalValue(baselineCsv ? { sha256: baselineCsv.source_sha256, features: baselineCsv.feature_names, target: baselineCsv.target_name, classes: baselineCsv.class_names } : null)
      === canonicalValue(candidateCsv ? { sha256: candidateCsv.source_sha256, features: candidateCsv.feature_names, target: candidateCsv.target_name, classes: candidateCsv.class_names } : null)
    && (baselineCustom ? guestCustomPointsEvidenceDataset(baselineCustom) : null) === (candidateCustom ? guestCustomPointsEvidenceDataset(candidateCustom) : null)
    && samePlotBounds
    && canonicalValue(baseline.result.points.X) === canonicalValue(candidate.result.points.X)
    && canonicalValue(baseline.result.points.y) === canonicalValue(candidate.result.points.y)
    && baseline.result.grid.length === candidate.result.grid.length
    && baseline.result.grid[0]?.length === candidate.result.grid[0]?.length;
  if (!sameTask) {
    return {
      compatible: false,
      reason: "Grid difference is available only when task, dataset, seed, noise, sample count, plotted sample coordinates and labels, resolution, and plot bounds match.",
      changed_parameters: changedParameters,
      mean_absolute_grid_change: null,
      grid_change_label: gridChangeLabel,
      embedding_distance_rank_correlation: null,
    };
  }
  const left = baseline.result.grid;
  const right = candidate.result.grid;
  if (gridChangeLabel === "class-grid") {
    let disagreements = 0;
    let cellCount = 0;
    for (let row = 0; row < left.length; row++) {
      if (left[row].length !== right[row].length) {
        return { compatible: false, reason: "Saved grids have different shapes.", changed_parameters: changedParameters, mean_absolute_grid_change: null, class_grid_disagreement_fraction: null, grid_change_label: gridChangeLabel, embedding_distance_rank_correlation: null };
      }
      for (let col = 0; col < left[row].length; col++) {
        if (left[row][col] !== right[row][col]) disagreements++;
        cellCount++;
      }
    }
    return {
      compatible: true,
      changed_parameters: changedParameters,
      mean_absolute_grid_change: null,
      class_grid_disagreement_fraction: cellCount ? disagreements / cellCount : null,
      grid_change_label: gridChangeLabel,
      embedding_distance_rank_correlation: null,
    };
  }
  let absoluteTotal = 0;
  let valueCount = 0;
  for (let row = 0; row < left.length; row++) {
    if (left[row].length !== right[row].length) {
      return { compatible: false, reason: "Saved grids have different shapes.", changed_parameters: changedParameters, mean_absolute_grid_change: null, grid_change_label: gridChangeLabel, embedding_distance_rank_correlation: null };
    }
    for (let col = 0; col < left[row].length; col++) {
      absoluteTotal += Math.abs(left[row][col] - right[row][col]);
      valueCount++;
    }
  }
  return {
    compatible: true,
    changed_parameters: changedParameters,
    mean_absolute_grid_change: valueCount ? absoluteTotal / valueCount : null,
    grid_change_label: gridChangeLabel,
    embedding_distance_rank_correlation: null,
  };
}
