import { z } from "zod";
import { and, count, desc, eq, isNull, lt, ne, or, sql } from "drizzle-orm";
import type { AuthEnvironment, D1Binding } from "./auth.js";
import { workspaceDb } from "./db/client.js";
import { workspaceExperiments, workspaceProjects, workspaceRuns } from "./db/schema.js";
import { LAB_MODULES } from "../../packages/module-registry/index.cjs";

export const MAX_SYNC_BATCH_RUNS = 25;
export const MAX_SYNC_BATCH_BYTES = 12 * 1024 * 1024;
export const MAX_SYNC_RUN_BYTES = 2 * 1024 * 1024;
export const MAX_ACCOUNT_RUN_BYTES = 10 * 1024 * 1024;
export const MAX_ACCOUNT_RUNS = 25;
export const MAX_EXPERIMENTS_PER_PROJECT = 50;
export const MAX_EXPERIMENT_HISTORY_PER_PROJECT = 5_000;
export const DEFAULT_WORKSPACE_PROJECT_ID = "default";
export const DEFAULT_WORKSPACE_PROJECT_NAME = "My experiments";
const SYNC_LEASE_TTL_MS = 30 * 60 * 1000;
const MAX_ACTIVE_SYNC_LEASES = 2;

const Finite = z.number().finite();
const Uuid = z.uuid();
const ProjectId = z.union([z.literal(DEFAULT_WORKSPACE_PROJECT_ID), Uuid]);
const REGISTERED_MODULE_IDS = new Set<string>((LAB_MODULES as Array<{ id: string }>).map(({ id }) => id));
const ModuleId = z.string().min(1).max(80).refine((id) => REGISTERED_MODULE_IDS.has(id));
const Point = z.tuple([Finite, Finite]);
const Grid = z.array(z.array(Finite).max(120)).max(120);
const UPLOADED_CLASSIFIERS = ["logistic-regression", "gaussian-nb", "decision-tree", "knn", "random-forest", "rbf-svm", "linear-svm", "poly-svm", "extra-trees", "adaboost", "gradient-boosting", "qda", "gp-classifier", "perceptron", "mlp"] as const;
const SYNTHETIC_CLASS_COUNTS = {
  blobs: 2, "blobs-3class": 3, "blobs-4class": 4,
  moons: 2, circles: 2, spirals: 2, xor: 2, "linearly-separable": 2, checkerboard: 2,
} as const;
const CLUSTERING_DATASET_CLASS_COUNTS = {
  blobs: 2, "blobs-3class": 3, "blobs-4class": 4,
  moons: 2, circles: 2, spirals: 2, xor: 2, "linearly-separable": 2, checkerboard: 2,
  iris: 3, wine: 3, "breast-cancer": 2,
} as const;
const CLUSTERING_DATASETS = Object.keys(CLUSTERING_DATASET_CLASS_COUNTS) as [keyof typeof CLUSTERING_DATASET_CLASS_COUNTS, ...(keyof typeof CLUSTERING_DATASET_CLASS_COUNTS)[]];
const ClassConfig = z.strictObject({
  family: z.literal("classification"), algorithm: z.enum(UPLOADED_CLASSIFIERS),
  dataset_name: z.enum(["blobs", "blobs-3class", "blobs-4class", "moons", "circles", "spirals", "xor", "linearly-separable", "checkerboard"]), hyperparameters: z.record(z.string(), Finite), noise: Finite,
  n_samples: z.number().int(), resolution: z.number().int(), seed: z.number().int(),
});
const UploadedClassConfig = z.strictObject({
  family: z.literal("classification"), algorithm: z.enum(UPLOADED_CLASSIFIERS),
  dataset_name: z.literal("uploaded-csv"), hyperparameters: z.record(z.string(), Finite), noise: z.literal(0),
  n_samples: z.number().int(), resolution: z.number().int(), seed: z.number().int(),
  source_sha256: z.string().regex(/^[a-f0-9]{64}$/i),
  source_row_count: z.number().int().min(10).max(10_000), excluded_row_count: z.number().int().min(0).max(10_000),
  feature_names: z.array(z.string().min(1).max(128)).min(2).max(10),
  target_name: z.string().min(1).max(128), class_names: z.array(z.string().min(1).max(128)).min(2).max(10),
}).refine((config) => config.feature_names.every((name) => name.trim().length > 0)
  && new Set(config.feature_names.map((name) => name.trim())).size === config.feature_names.length
  && config.target_name.trim().length > 0
  && !config.feature_names.some((name) => name.trim() === config.target_name.trim())
  && config.class_names.every((name) => name.trim().length > 0)
  && new Set(config.class_names.map((name) => name.trim())).size === config.class_names.length
  && config.source_row_count - config.excluded_row_count === config.n_samples
  && config.resolution >= 20);
const CustomPointsClassConfig = z.strictObject({
  family: z.literal("classification"), algorithm: z.enum(UPLOADED_CLASSIFIERS), dataset_name: z.literal("custom-points"),
  hyperparameters: z.record(z.string(), Finite), noise: z.literal(0), n_samples: z.number().int().min(10).max(1000),
  resolution: z.number().int().min(20).max(120), seed: z.literal(42),
  source_X: z.array(Point).min(10).max(1000), source_y: z.array(z.number().int().min(0).max(1)).min(10).max(1000),
  feature_names: z.tuple([z.literal("Feature 1"), z.literal("Feature 2")]),
  class_names: z.tuple([z.literal("Blue class"), z.literal("Red class")]),
}).refine((config) => config.source_X.length === config.n_samples && config.source_y.length === config.n_samples
  && config.source_X.every((point) => point.every((value) => value >= -5 && value <= 5))
  && config.source_y.filter((label) => label === 0).length >= 2
  && config.source_y.filter((label) => label === 1).length >= 2);
const RegressionConfig = z.strictObject({
  family: z.literal("regression"), algorithm: z.enum(["linear-regression", "ridge", "lasso", "elastic-net", "svr-linear", "svr-rbf", "svr-poly", "decision-tree-regressor", "knn-regressor", "random-forest-regressor", "gradient-boosting-regressor", "gaussian-process-regressor", "mlp-regressor"]),
  dataset_name: z.enum(["sine", "diabetes", "diabetes-full"]), hyperparameters: z.record(z.string(), Finite), noise: Finite,
  n_samples: z.number().int(), resolution: z.number().int(), seed: z.number().int(),
});
const DimReductionConfig = z.strictObject({
  family: z.literal("dim-reduction"), algorithm: z.enum(["pca", "tsne", "umap", "isomap", "lda"]),
  dataset_name: z.enum(["blobs", "blobs-3class", "blobs-4class", "moons", "circles", "spirals", "xor", "linearly-separable", "checkerboard", "iris", "wine", "breast-cancer"]),
  hyperparameters: z.record(z.string(), Finite), noise: Finite, n_samples: z.number().int(), resolution: z.number().int(),
  seed: z.number().int(), n_components: z.literal(2),
});
const ClusteringConfig = z.strictObject({
  family: z.literal("clustering"), algorithm: z.enum(["kmeans", "dbscan", "agglomerative", "gmm", "spectral"]), dataset_name: z.enum(CLUSTERING_DATASETS),
  hyperparameters: z.record(z.string(), Finite), noise: Finite, n_samples: z.number().int(),
  resolution: z.number().int(), seed: z.number().int(),
});
const Config = z.union([ClassConfig, UploadedClassConfig, CustomPointsClassConfig, RegressionConfig, DimReductionConfig, ClusteringConfig]);
const GridResult = z.strictObject({
  grid: Grid,
  algorithm: z.string().min(1).max(80),
  cache_hit: z.boolean(),
  points: z.strictObject({ X: z.array(Point).max(1000), y: z.array(Finite).max(1000) }),
  grid_bounds: z.strictObject({ x_min: Finite, x_max: Finite, y_min: Finite, y_max: Finite }),
  viz_metadata: z.strictObject({
    original_features: z.number().int().positive(), displayed_dimensions: z.number().int().positive(), scaled: z.boolean(),
    pca_applied: z.boolean(), explained_variance_ratio: z.array(Finite).max(32).nullable(),
    total_variance_explained: Finite.nullable(), feature_names: z.array(z.string().max(128)).max(10).optional(), class_names: z.array(z.string().max(128)).max(32).optional(),
  }).nullable().optional(),
  contour_lines: z.array(z.array(Point).max(5000)).max(5000).optional(),
  uncertainty_grid: Grid.nullable().optional(),
});
const EmbeddingInfo = z.union([
  z.strictObject({ explained_variance: z.array(Finite).max(2), components: z.array(z.array(Finite).max(2)).max(2) }),
  z.strictObject({ kl_divergence: Finite }),
  z.strictObject({ fallback: z.literal("PCA (UMAP not installed)").optional() }),
  z.strictObject({ reconstruction_error: Finite }),
  z.strictObject({ explained_variance: z.array(Finite).max(2) }),
]);
const EmbeddingResult = z.strictObject({
  embedding: z.array(Point).min(10).max(1000), algorithm: z.enum(["pca", "tsne", "umap", "isomap", "lda"]), cache_hit: z.boolean(),
  points: z.strictObject({ X: z.array(Point).min(10).max(1000), y: z.array(Finite).min(10).max(1000) }),
  info: EmbeddingInfo,
});
const ClusteringResult = z.strictObject({
  label_grid: z.array(z.array(z.number().int().min(-1).max(999)).max(120)).max(120), algorithm: z.enum(["kmeans", "dbscan", "agglomerative", "gmm", "spectral"]), cache_hit: z.boolean(),
  points: z.strictObject({ X: z.array(Point).max(1000), y: z.array(Finite).max(1000) }),
  metrics: z.strictObject({
    grid_assignment: z.enum(["estimator predict()", "5-nearest-neighbor surrogate; DBSCAN noise is treated as a label", "5-nearest-neighbor surrogate for a model without predict()"]), sample_cluster_labels: z.array(z.number().int().min(-1).max(999)).max(1000),
    silhouette: Finite.optional(), davies_bouldin: Finite.optional(), calinski_harabasz: Finite.optional(), inertia: Finite.optional(),
  }),
  grid_bounds: z.strictObject({ x_min: Finite, x_max: Finite, y_min: Finite, y_max: Finite }),
  viz_metadata: z.strictObject({
    original_features: z.literal(2), displayed_dimensions: z.literal(2), scaled: z.boolean(),
    pca_applied: z.literal(false), explained_variance_ratio: z.null(), total_variance_explained: z.null(),
    class_names: z.array(z.string().max(128)).max(32).optional(),
  }),
});
const Result = z.union([GridResult, EmbeddingResult, ClusteringResult]);
const CsvSourceData = z.strictObject({
  X: z.array(z.array(Finite).min(2).max(10)).min(10).max(1000), y: z.array(z.number().int().min(0).max(9)).min(10).max(1000),
  row_ids: z.array(z.string().min(1).max(80)).min(10).max(1000),
});
const Snapshot = z.strictObject({
  schema_version: z.literal(1), id: Uuid, created_at: z.iso.datetime(), title: z.string().trim().min(1).max(80),
  config: Config, result: Result,
  source_data: CsvSourceData.optional(),
  provenance: z.strictObject({
    engine: z.literal("Pyodide Web Worker"), pyodide_version: z.string().min(1).max(40), python_version: z.string().min(1).max(40),
    scikit_learn_version: z.string().min(1).max(40), scikit_image_version: z.string().max(40).nullable(),
    numpy_version: z.string().min(1).max(40), seed: z.number().int(), ml_core_sha256: z.string().regex(/^[a-f0-9]{64}$/i),
    cache_hit: z.boolean().optional(),
    worker_elapsed_ms: z.number().int().min(0).max(86_400_000).optional(),
  }), byte_length: z.number().int().positive().max(MAX_SYNC_RUN_BYTES),
});

export const SyncBatchSchema = z.strictObject({
  project: z.strictObject({ id: ProjectId, name: z.string().trim().min(1).max(60).refine((name) => !/[\u0000-\u001f\u007f]/.test(name)) }),
  runs: z.array(z.strictObject({ run: Snapshot, parentRunId: Uuid.nullable() })).min(1).max(MAX_SYNC_BATCH_RUNS),
});
const ProjectName = z.string().trim().min(1).max(60).refine((name) => !/[\u0000-\u001f\u007f]/.test(name));
export const WorkspaceProjectCreateSchema = z.union([
  z.strictObject({ id: z.literal(DEFAULT_WORKSPACE_PROJECT_ID), name: z.literal(DEFAULT_WORKSPACE_PROJECT_NAME) }),
  z.strictObject({ id: Uuid, name: ProjectName }),
]);
export const WorkspaceProjectRenameSchema = z.strictObject({
  expectedRevision: z.number().int().positive(), name: z.string().trim().min(1).max(60).refine((name) => !/[\u0000-\u001f\u007f]/.test(name)),
});
export const WorkspaceProjectDeleteSchema = z.strictObject({ expectedRevision: z.number().int().positive() });

const WorkspaceProjectManifestSchema = z.strictObject({
  id: Uuid,
  name: z.string().min(1).max(60),
  revision: z.number().int().positive(),
  createdAt: z.iso.datetime(),
});
export const WorkspaceProjectCreateResultSchema = z.strictObject({
  project: z.union([
    z.strictObject({ id: z.literal(DEFAULT_WORKSPACE_PROJECT_ID), name: z.literal(DEFAULT_WORKSPACE_PROJECT_NAME), revision: z.number().int().positive(), createdAt: z.iso.datetime() }),
    WorkspaceProjectManifestSchema,
  ]),
  created: z.boolean(),
});
export const WorkspaceProjectRenameResultSchema = z.strictObject({ project: WorkspaceProjectManifestSchema });
export const WorkspaceProjectDeleteResultSchema = z.strictObject({
  deleted: z.literal(true),
  revision: z.number().int().positive(),
});

export const RunManifestSchema = z.strictObject({
  id: Uuid, projectId: ProjectId, parentRunId: Uuid.nullable(), title: z.string().min(1).max(80),
  schemaVersion: z.literal(1), payloadSha256: z.string().regex(/^[a-f0-9]{64}$/), payloadBytes: z.number().int().positive().max(MAX_SYNC_RUN_BYTES),
  createdAt: z.iso.datetime(), syncedAt: z.iso.datetime(), status: z.enum(["pending", "ready", "deleting"]),
});
export const RunListSchema = z.strictObject({ runs: z.array(RunManifestSchema).max(25), nextCursor: z.string().nullable() });
export const SyncBatchResultSchema = z.strictObject({
  results: z.array(z.strictObject({ id: Uuid, status: z.enum(["synced", "already-synced"]), payloadSha256: z.string().regex(/^[a-f0-9]{64}$/) })).max(MAX_SYNC_BATCH_RUNS),
});
export const WorkspaceProjectListSchema = z.strictObject({
  projects: z.array(z.strictObject({
    id: ProjectId, name: z.string().min(1).max(60), revision: z.number().int().positive(), createdAt: z.iso.datetime(),
    runCount: z.number().int().nonnegative(),
  })).max(11),
});

const ExperimentTitle = z.string().trim().min(1).max(80).refine((value) => !/[\u0000-\u001f\u007f]/.test(value));
const ExperimentNotes = z.string().max(2000).refine((value) => !/[\u0000-\u0008\u000b\u000c\u000e-\u001f\u007f]/.test(value));
const ExperimentTags = z.array(z.string().trim().min(1).max(30).refine((tag) => !/[\u0000-\u001f\u007f,]/.test(tag))).max(10)
  .refine((tags) => new Set(tags.map((tag) => tag.toLowerCase())).size === tags.length);
export const WorkspaceExperimentUpsertSchema = z.strictObject({
  schema_version: z.literal(1),
  project_id: ProjectId,
  module_id: ModuleId,
  title: ExperimentTitle,
  notes: ExperimentNotes,
  tags: ExperimentTags,
  baseline_run_id: Uuid.nullable(),
  parent_experiment_id: Uuid.nullable(),
  created_at: z.iso.datetime(),
  updated_at: z.iso.datetime(),
  expected_revision: z.number().int().positive().nullable(),
}).refine((value) => Date.parse(value.updated_at) >= Date.parse(value.created_at));
export const WorkspaceExperimentManifestSchema = z.strictObject({
  schema_version: z.literal(1),
  id: Uuid,
  project_id: ProjectId,
  module_id: ModuleId,
  title: z.string().min(1).max(80),
  notes: z.string().max(2000),
  tags: ExperimentTags,
  baseline_run_id: Uuid.nullable(),
  parent_experiment_id: Uuid.nullable(),
  created_at: z.iso.datetime(),
  updated_at: z.iso.datetime(),
  revision: z.number().int().positive(),
  deleted_at: z.iso.datetime().nullable(),
});
export const WorkspaceExperimentListSchema = z.strictObject({
  experiments: z.array(WorkspaceExperimentManifestSchema).max(50),
  nextCursor: z.string().nullable(),
});
export const WorkspaceExperimentUpsertResultSchema = z.strictObject({ experiment: WorkspaceExperimentManifestSchema });
export const WorkspaceExperimentDeleteSchema = z.strictObject({ expectedRevision: z.number().int().positive() });
export const WorkspaceExperimentDeleteResultSchema = z.strictObject({
  deleted: z.literal(true), revision: z.number().int().positive(), deleted_at: z.iso.datetime(),
});

export type WorkspaceRun = z.infer<typeof Snapshot>;
export type SyncBatch = z.infer<typeof SyncBatchSchema>;
export type RunManifest = z.infer<typeof RunManifestSchema>;

export class WorkspaceError extends Error {
  constructor(readonly status: number, readonly code: string, message: string, readonly retryable = false) {
    super(message);
  }
}

function verifyRun(run: WorkspaceRun): void {
  const { config, result, provenance } = run;
  const customPointsConfig = config.family === "classification" && config.dataset_name === "custom-points" ? config : null;
  if (run.byte_length > MAX_SYNC_RUN_BYTES || JSON.stringify(run).length > MAX_SYNC_RUN_BYTES) {
    throw new WorkspaceError(413, "RUN_TOO_LARGE", "A run snapshot exceeds the 2 MiB limit.");
  }
  if (config.n_samples < 10 || config.n_samples > 1000 || config.resolution < 10 || config.resolution > 120
    || config.noise < 0 || config.noise > 5 || config.seed !== 42) {
    throw new WorkspaceError(422, "RUN_OUT_OF_BOUNDS", "The run configuration is outside the supported local preview limits.");
  }
  if (config.family === "dim-reduction") {
    const { algorithm, dataset_name, hyperparameters: dimParams } = config;
    const allowed = algorithm === "tsne" ? ["perplexity"] : ["umap", "isomap"].includes(algorithm) ? ["n_neighbors"] : [];
    const unexpected = Object.keys(dimParams).some((key) => !allowed.includes(key));
    const perplexity = dimParams.perplexity ?? 30;
    const neighbors = dimParams.n_neighbors ?? (algorithm === "umap" ? 15 : 5);
    if (unexpected
      || (["tsne", "isomap"].includes(algorithm) && config.n_samples > 400)
      || (algorithm === "tsne" && (!Number.isInteger(perplexity) || perplexity < 1 || perplexity > Math.min(50, config.n_samples - 1)))
      || (["umap", "isomap"].includes(algorithm) && (!Number.isInteger(neighbors) || neighbors < 2 || neighbors > Math.min(50, config.n_samples - 1)))
      || (algorithm === "lda" && !["blobs-3class", "blobs-4class", "iris", "wine"].includes(dataset_name))) {
      throw new WorkspaceError(422, "RUN_OUT_OF_BOUNDS", "The dimensionality-reduction configuration exceeds its reviewed local limits.");
    }
    if (run.source_data !== undefined || !("embedding" in result) || result.algorithm !== algorithm
      || result.points.X.length !== result.points.y.length || result.embedding.length !== result.points.X.length
      || result.points.X.length > config.n_samples
      || result.points.X.some((point) => point.length !== 2)
      || result.points.y.some((label) => !Number.isInteger(label) || label < 0 || label > 3)
      || provenance.seed !== config.seed) {
      throw new WorkspaceError(422, "RUN_INCONSISTENT", "Embedding rows, labels, output dimensions, and provenance do not match.");
    }
    const allowedInfo = algorithm === "pca" ? ["explained_variance", "components"]
      : algorithm === "tsne" ? ["kl_divergence"]
        : algorithm === "umap" ? ["fallback"]
          : algorithm === "isomap" ? ["reconstruction_error"] : ["explained_variance"];
    if (Object.keys(result.info).some((key) => !allowedInfo.includes(key))) {
      throw new WorkspaceError(422, "RUN_INCONSISTENT", "Embedding metadata does not match the selected reducer.");
    }
    if ((algorithm === "pca" && (!("explained_variance" in result.info) || !Array.isArray(result.info.explained_variance) || !("components" in result.info) || !Array.isArray(result.info.components)))
      || (algorithm === "tsne" && (!("kl_divergence" in result.info) || typeof result.info.kl_divergence !== "number"))
      || (algorithm === "isomap" && (!("reconstruction_error" in result.info) || typeof result.info.reconstruction_error !== "number"))
      || (algorithm === "lda" && (!("explained_variance" in result.info) || !Array.isArray(result.info.explained_variance)))) {
      throw new WorkspaceError(422, "RUN_INCONSISTENT", "Embedding metadata is incomplete for the selected reducer.");
    }
    const varianceRatios = "explained_variance" in result.info ? result.info.explained_variance : null;
    const components = "components" in result.info ? result.info.components : null;
    if ((algorithm === "pca" && (!varianceRatios || varianceRatios.length !== 2))
      || (algorithm === "lda" && (!varianceRatios || varianceRatios.length < 1 || varianceRatios.length > 2))
      || (varianceRatios !== null && (varianceRatios.some((value) => value < 0 || value > 1 + 1e-6)
        || varianceRatios.reduce((sum, value) => sum + value, 0) > 1 + 1e-6))) {
      throw new WorkspaceError(422, "RUN_INCONSISTENT", "Explained-variance ratios must be finite, nonnegative, and sum to at most one.");
    }
    if (algorithm === "pca" && (!components || components.length !== 2
      || components.some((row) => row.length !== 2)
      || components.some((row) => Math.abs(row.reduce((sum, value) => sum + value * value, 0) - 1) > 1e-3)
      || Math.abs(components[0].reduce((sum, value, index) => sum + value * components[1][index], 0)) > 1e-3)) {
      throw new WorkspaceError(422, "RUN_INCONSISTENT", "PCA components must be two finite orthonormal vectors for the saved 2D input.");
    }
    if ((algorithm === "tsne" && "kl_divergence" in result.info && result.info.kl_divergence < 0)
      || (algorithm === "isomap" && "reconstruction_error" in result.info && result.info.reconstruction_error < 0)) {
      throw new WorkspaceError(422, "RUN_INCONSISTENT", "Reducer diagnostic values must be nonnegative.");
    }
    return;
  }
  if (config.family === "clustering") {
    const dbscan = config.algorithm === "dbscan";
    const clusters = config.hyperparameters.n_clusters;
    const maxLabel = dbscan ? config.n_samples - 1 : (clusters ?? 3) - 1;
    const minLabel = dbscan ? -1 : 0;
    const expectedAssignment = ["kmeans", "gmm"].includes(config.algorithm) ? "estimator predict()"
      : dbscan ? "5-nearest-neighbor surrogate; DBSCAN noise is treated as a label"
        : "5-nearest-neighbor surrogate for a model without predict()";
    const paramsValid = dbscan
      ? Object.keys(config.hyperparameters).every((key) => ["eps", "min_samples"].includes(key))
        && Number.isFinite(config.hyperparameters.eps ?? 0.5) && (config.hyperparameters.eps ?? 0.5) >= 0.1 && (config.hyperparameters.eps ?? 0.5) <= 5
        && Number.isInteger(config.hyperparameters.min_samples ?? 5) && (config.hyperparameters.min_samples ?? 5) >= 1 && (config.hyperparameters.min_samples ?? 5) <= 20
        && config.n_samples <= 500 && config.n_samples * config.resolution * config.resolution <= 2_000_000
      : Object.keys(config.hyperparameters).every((key) => key === "n_clusters")
        && Number.isInteger(clusters) && (clusters ?? 0) >= 2 && (clusters ?? 11) <= 10 && (clusters ?? config.n_samples) < config.n_samples
        && (config.algorithm === "kmeans" || config.n_samples <= 500)
        && (config.algorithm !== "spectral" || config.n_samples <= 250);
    if (!paramsValid || !("label_grid" in result) || result.algorithm !== config.algorithm
      || run.source_data !== undefined || result.points.X.length !== config.n_samples || result.points.y.length !== config.n_samples
      || result.metrics.sample_cluster_labels.length !== config.n_samples
      || result.label_grid.length !== config.resolution || result.label_grid.some((row) => row.length !== config.resolution)
      || result.label_grid.some((row) => row.some((label) => !Number.isInteger(label) || label < minLabel || label > maxLabel))
      || result.points.y.some((label) => !Number.isInteger(label) || label < 0 || label >= CLUSTERING_DATASET_CLASS_COUNTS[config.dataset_name])
      || result.metrics.grid_assignment !== expectedAssignment
      || result.metrics.sample_cluster_labels.some((label) => label < minLabel || label > maxLabel)
      || result.viz_metadata.original_features !== 2 || result.viz_metadata.displayed_dimensions !== 2
      || (!result.viz_metadata.scaled && config.dataset_name !== "blobs")
      || result.viz_metadata.pca_applied
      || result.viz_metadata.explained_variance_ratio !== null || result.viz_metadata.total_variance_explained !== null
      || (result.viz_metadata.class_names !== undefined && (
        result.viz_metadata.class_names.length !== CLUSTERING_DATASET_CLASS_COUNTS[config.dataset_name]
        || result.viz_metadata.class_names.some((name) => !name.trim())
        || new Set(result.viz_metadata.class_names.map((name) => name.trim())).size !== result.viz_metadata.class_names.length
      ))
      || (result.metrics.silhouette !== undefined && (result.metrics.silhouette < -1 || result.metrics.silhouette > 1))
      || [result.metrics.davies_bouldin, result.metrics.calinski_harabasz, result.metrics.inertia]
        .some((metric) => metric !== undefined && metric < 0)
      || result.grid_bounds.x_min >= result.grid_bounds.x_max || result.grid_bounds.y_min >= result.grid_bounds.y_max
      || provenance.seed !== config.seed) {
      throw new WorkspaceError(422, "RUN_INCONSISTENT", "Clustering labels, prediction grid, inputs, and provenance do not match.");
    }
    return;
  }
  if (!("grid" in result)) throw new WorkspaceError(422, "RUN_INCONSISTENT", "The run does not include a supported prediction grid.");
  const h = config.hyperparameters;
  const classifierParameterKeys: Record<string, string[]> = {
    "logistic-regression": ["C"], "gaussian-nb": ["var_smoothing"], "decision-tree": ["max_depth"],
    knn: ["n_neighbors"], "random-forest": ["n_estimators"], "extra-trees": ["n_estimators"],
    adaboost: ["n_estimators"], "gradient-boosting": ["n_estimators"],
    "rbf-svm": ["C"], "linear-svm": ["C"], "poly-svm": ["C", "degree"],
    qda: ["reg_param"], "gp-classifier": ["length_scale"], perceptron: ["alpha"], mlp: ["hidden_layer_sizes"],
  };
  const allowed = config.family === "classification"
    ? classifierParameterKeys[config.algorithm]
    : config.algorithm === "ridge" || config.algorithm === "lasso" || config.algorithm === "gaussian-process-regressor" ? ["alpha"]
      : config.algorithm === "mlp-regressor" ? ["hidden_layer_sizes"]
      : config.algorithm === "elastic-net" ? ["alpha", "l1_ratio"]
        : config.algorithm === "svr-poly" ? ["C", "degree"]
          : config.algorithm === "decision-tree-regressor" ? ["max_depth"]
            : config.algorithm === "knn-regressor" ? ["n_neighbors"]
              : ["random-forest-regressor", "gradient-boosting-regressor"].includes(config.algorithm) ? ["n_estimators"]
              : ["svr-linear", "svr-rbf"].includes(config.algorithm) ? ["C"] : [];
  if (Object.keys(h).some((key) => !allowed.includes(key))) throw new WorkspaceError(422, "INVALID_HYPERPARAMETERS", "Run hyperparameters do not match the selected algorithm.");
  const inRange = (key: string, min: number, max: number, integer = false) => {
    const value = h[key];
    return value !== undefined && value >= min && value <= max && (!integer || Number.isInteger(value));
  };
  const badParameters = config.family === "classification"
    ? config.algorithm === "logistic-regression" ? !inRange("C", Number.EPSILON, 10_000)
      : config.algorithm === "poly-svm" ? !inRange("C", Number.EPSILON, 100) || !inRange("degree", 2, 5, true)
        : ["rbf-svm", "linear-svm"].includes(config.algorithm) ? !inRange("C", Number.EPSILON, 100)
          : config.algorithm === "gaussian-nb" ? !inRange("var_smoothing", 0, 1)
            : config.algorithm === "qda" ? !inRange("reg_param", 0, 1)
              : config.algorithm === "gp-classifier" ? !inRange("length_scale", 0.1, 10)
                : config.algorithm === "perceptron" ? !inRange("alpha", 0.0001, 1)
                  : config.algorithm === "mlp" ? !inRange("hidden_layer_sizes", 1, 100, true)
                    : config.algorithm === "decision-tree" ? !inRange("max_depth", 1, 20, true)
                      : config.algorithm === "knn" ? !inRange("n_neighbors", 1, Math.min(30, config.n_samples - 1), true)
                        : !inRange("n_estimators", 1, 100, true)
    : config.algorithm === "ridge" ? !inRange("alpha", Number.EPSILON, 100)
      : config.algorithm === "lasso" ? !inRange("alpha", 0.01, 100)
        : config.algorithm === "elastic-net" ? !inRange("alpha", 0.01, 100) || !inRange("l1_ratio", 0, 1)
          : config.algorithm === "svr-poly" ? !inRange("C", 0.01, 100) || !inRange("degree", 2, 5, true)
            : config.algorithm === "svr-linear" || config.algorithm === "svr-rbf" ? !inRange("C", 0.01, 100)
              : config.algorithm === "knn-regressor" ? !inRange("n_neighbors", 1, Math.min(30, config.n_samples), true)
                : config.algorithm === "gaussian-process-regressor" ? !inRange("alpha", 0.0001, 1)
                : config.algorithm === "mlp-regressor" ? !inRange("hidden_layer_sizes", 1, 100, true)
                : ["random-forest-regressor", "gradient-boosting-regressor"].includes(config.algorithm) ? !inRange("n_estimators", 1, 100, true)
                : config.algorithm === "decision-tree-regressor" ? !inRange("max_depth", 1, 20, true)
                  : false;
  if (badParameters) throw new WorkspaceError(422, "INVALID_HYPERPARAMETERS", "Run hyperparameters are outside the supported bounds.");
  if (config.family === "classification" && (config.dataset_name === "uploaded-csv" || config.dataset_name === "custom-points")) {
    const expensiveGrid = ["rbf-svm", "linear-svm", "poly-svm"].includes(config.algorithm);
    const ensemble = ["random-forest", "extra-trees", "adaboost", "gradient-boosting"].includes(config.algorithm);
    const limits = config.algorithm === "gp-classifier" ? { rows: 30, grid: 20, classes: 2 }
      : config.algorithm === "mlp" ? { rows: 250, grid: 40, classes: 10 }
        : expensiveGrid ? { rows: 400, grid: 60, classes: 10 }
          : ensemble ? { rows: 400, grid: 60, classes: 10 }
            : { rows: 1000, grid: 120, classes: 10 };
    const classCount = config.dataset_name === "uploaded-csv" ? config.class_names.length : 2;
    if (config.n_samples > limits.rows || config.resolution > limits.grid || classCount > limits.classes) {
      throw new WorkspaceError(422, "RUN_OUT_OF_BOUNDS", "The uploaded classifier exceeds its reviewed local compute limits.");
    }
    const estimators = config.hyperparameters.n_estimators ?? (config.algorithm === "adaboost" ? 50 : 100);
    if ((config.algorithm === "knn" && config.n_samples * config.resolution * config.resolution * 2 > 15_000_000)
      || (ensemble && config.n_samples * config.resolution * config.resolution * estimators > 150_000_000)) {
      throw new WorkspaceError(422, "RUN_OUT_OF_BOUNDS", "The uploaded classifier exceeds its reviewed prediction-work limit.");
    }
  }
  if (config.family === "classification" && Object.hasOwn(SYNTHETIC_CLASS_COUNTS, config.dataset_name)) {
    const supportVector = ["rbf-svm", "linear-svm", "poly-svm"].includes(config.algorithm);
    const ensemble = ["extra-trees", "adaboost", "gradient-boosting"].includes(config.algorithm);
    const limits = config.algorithm === "gp-classifier" ? { rows: 30, grid: 20 }
      : config.algorithm === "mlp" ? { rows: 250, grid: 40 }
        : supportVector || ensemble ? { rows: 400, grid: 60 }
          : { rows: 1000, grid: 120 };
    const estimators = config.hyperparameters.n_estimators ?? (config.algorithm === "adaboost" ? 50 : 100);
    const classCount = SYNTHETIC_CLASS_COUNTS[config.dataset_name as keyof typeof SYNTHETIC_CLASS_COUNTS];
    if (config.n_samples < Math.max(10, classCount * 4)
      || config.n_samples > limits.rows || config.resolution > limits.grid
      || (config.algorithm === "knn" && config.n_samples * config.resolution * config.resolution * 2 > 15_000_000)
      || (["extra-trees", "adaboost", "gradient-boosting"].includes(config.algorithm)
        && config.n_samples * config.resolution * config.resolution * estimators > 150_000_000)) {
      throw new WorkspaceError(422, "RUN_OUT_OF_BOUNDS", "The synthetic classifier exceeds its reviewed local compute limits.");
    }
  }
  if (config.family === "regression" && ["svr-linear", "svr-rbf", "svr-poly"].includes(config.algorithm)
    && config.n_samples * config.resolution * config.resolution * 2 > 15_000_000) {
    throw new WorkspaceError(422, "RUN_OUT_OF_BOUNDS", "The saved SVR preview exceeds its validated prediction-work limit.");
  }
  if (config.family === "regression" && config.algorithm === "knn-regressor"
    && config.n_samples * config.resolution * config.resolution * 2 > 15_000_000) {
    throw new WorkspaceError(422, "RUN_OUT_OF_BOUNDS", "The saved KNN regression preview exceeds its validated prediction-work limit.");
  }
  if (config.family === "regression" && config.algorithm === "gaussian-process-regressor"
    && (config.n_samples > 200 || config.resolution > 60
      || config.n_samples ** 3 + config.resolution ** 2 * config.n_samples ** 2 > 150_000_000)) {
    throw new WorkspaceError(422, "RUN_OUT_OF_BOUNDS", "The saved Gaussian Process regression preview exceeds its cubic-fit and posterior-grid limits.");
  }
  if (config.family === "regression" && config.dataset_name !== "sine" && config.n_samples > 442) {
    throw new WorkspaceError(422, "RUN_OUT_OF_BOUNDS", "The saved sklearn Diabetes preview exceeds the bundled 442-row dataset.");
  }
  if (config.family === "regression" && config.dataset_name !== "sine" && config.noise !== 0) {
    throw new WorkspaceError(422, "RUN_OUT_OF_BOUNDS", "Noise applies only to the synthetic sine regression dataset; Diabetes observations are unchanged.");
  }
  if (config.family === "regression" && config.algorithm === "mlp-regressor"
    && (config.n_samples > 250 || config.resolution > 60
      || 3 * (config.n_samples * config.hyperparameters.hidden_layer_sizes! * 500 + config.resolution ** 2 * config.hyperparameters.hidden_layer_sizes!) > 30_000_000)) {
    throw new WorkspaceError(422, "RUN_OUT_OF_BOUNDS", "The saved MLP regression preview exceeds its validated training and prediction-work limit.");
  }
  if (config.family === "regression" && ["random-forest-regressor", "gradient-boosting-regressor"].includes(config.algorithm)
    && config.n_samples * config.resolution * config.resolution * config.hyperparameters.n_estimators! > 150_000_000) {
    throw new WorkspaceError(422, "RUN_OUT_OF_BOUNDS", "The saved tree ensemble regression preview exceeds its validated prediction-work limit.");
  }
  if (result.algorithm !== config.algorithm || result.grid.length !== config.resolution
    || result.grid.some((row) => row.length !== config.resolution)
    || result.points.X.length !== config.n_samples || result.points.y.length !== config.n_samples
    || result.grid_bounds.x_min >= result.grid_bounds.x_max || result.grid_bounds.y_min >= result.grid_bounds.y_max
    || provenance.seed !== config.seed) {
    throw new WorkspaceError(422, "RUN_INCONSISTENT", "Run inputs, output shapes, and provenance do not match.");
  }
  const uploadedCsvConfig = config.family === "classification" && config.dataset_name === "uploaded-csv" ? config : null;
  if (Boolean(uploadedCsvConfig) !== Boolean(run.source_data)) {
    throw new WorkspaceError(422, "RUN_INCONSISTENT", "Uploaded CSV runs must include their bounded mapped source rows, and other runs cannot include them.");
  }
  if (uploadedCsvConfig && run.source_data) {
    const source = run.source_data;
    const metadata = result.viz_metadata;
    if (source.X.length !== config.n_samples || source.y.length !== config.n_samples || source.row_ids.length !== config.n_samples
      || source.y.some((label) => label >= uploadedCsvConfig.class_names.length)
      || new Set(source.y).size !== uploadedCsvConfig.class_names.length
      || source.y.some((label, index) => label !== result.points.y[index])
      || new Set(source.row_ids).size !== config.n_samples
      || source.row_ids.some((rowId) => {
        const prefix = `${uploadedCsvConfig.source_sha256}:`;
        if (!rowId.startsWith(prefix)) return true;
        const sourceRowIndex = rowId.slice(prefix.length);
        return !/^\d+$/.test(sourceRowIndex) || Number(sourceRowIndex) >= uploadedCsvConfig.source_row_count;
      })
      || source.X.some((row) => row.length !== uploadedCsvConfig.feature_names.length)
      || metadata?.original_features !== uploadedCsvConfig.feature_names.length
      || metadata?.displayed_dimensions !== 2
      || !metadata?.scaled
      || metadata?.pca_applied !== (uploadedCsvConfig.feature_names.length > 2)
      || (metadata?.pca_applied && (!metadata.explained_variance_ratio || metadata.explained_variance_ratio.length !== 2
        || metadata.explained_variance_ratio.some((value) => value < 0 || value > 1)
        || metadata.total_variance_explained === null
        || metadata.total_variance_explained < 0 || metadata.total_variance_explained > 1 + 1e-8
        || Math.abs(metadata.total_variance_explained - metadata.explained_variance_ratio.reduce((sum, value) => sum + value, 0)) > 1e-8))
      || (!metadata?.pca_applied && (metadata.explained_variance_ratio !== null || metadata.total_variance_explained !== null))
      || JSON.stringify(metadata?.feature_names) !== JSON.stringify(uploadedCsvConfig.feature_names)
      || JSON.stringify(metadata?.class_names) !== JSON.stringify(uploadedCsvConfig.class_names)) {
      throw new WorkspaceError(422, "RUN_INCONSISTENT", "Mapped source data, plotted feature axes, stable row IDs, and encoded target classes do not match the CSV run manifest.");
    }
  }
  const customPointMeans = customPointsConfig ? [0, 1].map((column) => customPointsConfig.source_X.reduce((sum, point) => sum + point[column], 0) / customPointsConfig.n_samples) : null;
  const customPointScales = customPointsConfig && customPointMeans ? [0, 1].map((column) => {
    const variance = customPointsConfig.source_X.reduce((sum, point) => sum + (point[column] - customPointMeans[column]) ** 2, 0) / customPointsConfig.n_samples;
    return Math.sqrt(variance) || 1;
  }) : null;
  if (customPointsConfig && (run.source_data !== undefined
    || customPointsConfig.source_y.some((label, index) => label !== result.points.y[index])
    || result.points.X.length !== customPointsConfig.n_samples
    || result.points.X.some((point, index) => point.length !== 2 || point.some((value, column) =>
      Math.abs(value - (customPointsConfig.source_X[index][column] - customPointMeans![column]) / customPointScales![column]) > 1e-5))
    || result.viz_metadata?.original_features !== 2
    || result.viz_metadata?.displayed_dimensions !== 2
    || !result.viz_metadata?.scaled
    || result.viz_metadata?.pca_applied !== false
    || result.viz_metadata?.explained_variance_ratio !== null
    || result.viz_metadata?.total_variance_explained !== null
    || JSON.stringify(result.viz_metadata?.feature_names) !== JSON.stringify(customPointsConfig.feature_names)
    || JSON.stringify(result.viz_metadata?.class_names) !== JSON.stringify(customPointsConfig.class_names))) {
    throw new WorkspaceError(422, "RUN_INCONSISTENT", "Custom point input, transformed feature metadata, and encoded labels do not match the saved run.");
  }
  if ((config.family === "classification") !== Array.isArray(result.contour_lines)
    || (config.family === "regression" && result.contour_lines !== undefined)
    || (config.family === "classification" && result.uncertainty_grid !== undefined)
    || (config.family === "regression" && (Array.isArray(result.uncertainty_grid) !== (config.algorithm === "gaussian-process-regressor")))) {
    throw new WorkspaceError(422, "RUN_INCONSISTENT", "The result representation does not match its task family.");
  }
  const syntheticClassCount = config.family === "classification" && Object.hasOwn(SYNTHETIC_CLASS_COUNTS, config.dataset_name)
    ? SYNTHETIC_CLASS_COUNTS[config.dataset_name as keyof typeof SYNTHETIC_CLASS_COUNTS]
    : null;
  const classificationClassCount = uploadedCsvConfig?.class_names.length ?? syntheticClassCount;
  if (config.family === "classification"
    ? classificationClassCount !== null && classificationClassCount > 2
      ? result.grid.some((row) => row.some((value) => !Number.isInteger(value) || value < 0 || value >= classificationClassCount))
        || result.points.y.some((value) => !Number.isInteger(value) || value < 0 || value >= classificationClassCount)
      : result.grid.some((row) => row.some((value) => value < 0 || value > 1)) || result.points.y.some((value) => value !== 0 && value !== 1)
    : result.points.y.some((value) => !Number.isFinite(value))
      || (result.uncertainty_grid != null && (result.uncertainty_grid.length !== config.resolution
        || result.uncertainty_grid.some((row) => row.some((value) => value < 0) || row.length !== config.resolution)))) {
    throw new WorkspaceError(422, "RUN_INVALID_VALUES", "The run contains values outside its supported scientific output range.");
  }
  if (config.family === "regression" && config.dataset_name !== "sine") {
    const metadata = result.viz_metadata;
    const usesPca = config.dataset_name === "diabetes-full";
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
      throw new WorkspaceError(422, "RUN_INCONSISTENT", "Diabetes preview metadata must describe its two-feature standardized view or measured all-feature PCA projection.");
    }
  }
  if (syntheticClassCount !== null && syntheticClassCount > 2) {
    const expectedNames = Array.from({ length: syntheticClassCount }, (_, index) => `Class ${index}`);
    if (JSON.stringify(result.viz_metadata?.class_names) !== JSON.stringify(expectedNames)
      || result.points.y.some((value) => !Number.isInteger(value) || value < 0 || value >= syntheticClassCount)
      || new Set(result.points.y).size !== syntheticClassCount) {
      throw new WorkspaceError(422, "RUN_INCONSISTENT", "Synthetic multi-class labels must match the fixed encoded class order.");
    }
  }
}

export function parseSyncBatch(input: unknown): SyncBatch {
  const parsed = SyncBatchSchema.safeParse(input);
  if (!parsed.success) throw new WorkspaceError(422, "INVALID_SYNC_BATCH", "The sync batch does not match the supported workspace schema.");
  for (const entry of parsed.data.runs) verifyRun(entry.run);
  const ids = new Set<string>();
  for (const { run } of parsed.data.runs) {
    if (ids.has(run.id)) throw new WorkspaceError(422, "DUPLICATE_RUN_ID", "A sync batch cannot contain a run ID more than once.");
    ids.add(run.id);
  }
  return parsed.data;
}

async function digest(value: string): Promise<string> {
  const bytes = await crypto.subtle.digest("SHA-256", new TextEncoder().encode(value));
  return [...new Uint8Array(bytes)].map((byte) => byte.toString(16).padStart(2, "0")).join("");
}

type DbRun = {
  id: string; projectId: string; parentRunId: string | null; title: string; schemaVersion: number;
  payloadSha256: string; payloadBytes: number; objectKey: string; status: "pending" | "ready" | "deleting" | "deleted";
  createdAt: number; syncedAt: number; deletedAt: number | null;
};

function assertStorage(env: AuthEnvironment): asserts env is AuthEnvironment & { DB: D1Binding; WORKSPACE_RUNS: NonNullable<AuthEnvironment["WORKSPACE_RUNS"]> } {
  if (!env.DB || !env.WORKSPACE_RUNS) throw new WorkspaceError(503, "PERSISTENCE_NOT_CONFIGURED", "Private workspace sync is not configured for this environment.", true);
}

async function ensureProject(env: AuthEnvironment & { DB: D1Binding }, ownerId: string, project: SyncBatch["project"]): Promise<void> {
  const now = Date.now();
  try {
    await env.DB.prepare(`INSERT INTO workspace_projects (ownerId, id, name, revision, createdAt, updatedAt)
      SELECT ?, ?, ?, 1, ?, ? WHERE EXISTS (
        SELECT 1 FROM workspace_account_state WHERE ownerId = ? AND status = 'active'
      ) ON CONFLICT(ownerId, id) DO NOTHING`).bind(ownerId, project.id, project.name, now, now, ownerId).run();
  } catch (error) {
    if (await accountIsDeleting(env, ownerId)) throw accountDeletionConflict();
    if (error instanceof Error && error.message.includes("workspace project quota exceeded")) {
      throw new WorkspaceError(409, "PROJECT_LIMIT_REACHED", "The account project limit has been reached.");
    }
    throw error;
  }
  if (await accountIsDeleting(env, ownerId)) throw accountDeletionConflict();
  let saved = await env.DB.prepare("SELECT name, deletedAt, revision FROM workspace_projects WHERE ownerId = ? AND id = ?")
    .bind(ownerId, project.id).first<{ name: string; deletedAt: number | null; revision: number }>();
  if (saved?.deletedAt !== null && saved?.name === project.name) {
    const expectedRevision = saved.revision;
    const revived = await env.DB.prepare(`UPDATE workspace_projects SET deletedAt = NULL, revision = revision + 1, updatedAt = ?
      WHERE ownerId = ? AND id = ? AND name = ? AND deletedAt IS NOT NULL AND revision = ?
        AND NOT EXISTS (SELECT 1 FROM workspace_runs WHERE ownerId = ? AND projectId = ? AND status != 'deleted')
        AND (SELECT count(*) FROM workspace_projects WHERE ownerId = ? AND deletedAt IS NULL) < 11
        AND EXISTS (SELECT 1 FROM workspace_account_state WHERE ownerId = ? AND status = 'active')`)
      .bind(Date.now(), ownerId, project.id, project.name, saved.revision, ownerId, project.id, ownerId, ownerId).run();
    if (revived.meta.changes !== 1) {
      if (await accountIsDeleting(env, ownerId)) throw accountDeletionConflict();
      // Concurrent syncs with identical project metadata converge on the same live project.
      saved = await env.DB.prepare("SELECT name, deletedAt, revision FROM workspace_projects WHERE ownerId = ? AND id = ?")
        .bind(ownerId, project.id).first<{ name: string; deletedAt: number | null; revision: number }>();
      if (saved && saved.deletedAt !== null && saved.name === project.name && saved.revision === expectedRevision) {
        const liveRuns = await env.DB.prepare("SELECT count(*) AS count FROM workspace_runs WHERE ownerId = ? AND projectId = ? AND status != 'deleted'")
          .bind(ownerId, project.id).first<{ count: number }>();
        const activeCount = await env.DB.prepare("SELECT count(*) AS count FROM workspace_projects WHERE ownerId = ? AND deletedAt IS NULL")
          .bind(ownerId).first<{ count: number }>();
        if (Number(liveRuns?.count ?? 0) === 0 && Number(activeCount?.count ?? 0) >= 11) {
          throw new WorkspaceError(409, "PROJECT_LIMIT_REACHED", "The account project limit has been reached.");
        }
      }
    } else {
      return;
    }
  }
  if (!saved || saved.deletedAt !== null || saved.name !== project.name) {
    throw new WorkspaceError(409, "PROJECT_CONFLICT", "The cloud project ID already belongs to different project metadata.");
  }
}

async function accountIsDeleting(env: AuthEnvironment & { DB: D1Binding }, ownerId: string): Promise<boolean> {
  const state = await env.DB.prepare("SELECT status FROM workspace_account_state WHERE ownerId = ?")
    .bind(ownerId).first<{ status: string }>();
  return state?.status === "deleting";
}

/** Keep private workspace reads closed after account deletion has been requested. */
async function assertAccountNotDeleting(env: AuthEnvironment & { DB: D1Binding }, ownerId: string): Promise<void> {
  if (await accountIsDeleting(env, ownerId)) throw accountDeletionConflict();
}

function accountDeletionConflict(): WorkspaceError {
  return new WorkspaceError(409, "ACCOUNT_DELETION_IN_PROGRESS", "Private workspace deletion is in progress. Retry account deletion to finish removing stored data.");
}

async function ensureAccountActive(env: AuthEnvironment & { DB: D1Binding }, ownerId: string): Promise<void> {
  await env.DB.prepare(`INSERT INTO workspace_account_state (ownerId, status, updatedAt) VALUES (?, 'active', ?)
    ON CONFLICT(ownerId) DO NOTHING`).bind(ownerId, Date.now()).run();
  if (await accountIsDeleting(env, ownerId)) throw accountDeletionConflict();
}

async function readParent(env: AuthEnvironment & { DB: D1Binding }, ownerId: string, parentRunId: string, projectId: string): Promise<void> {
  const parent = await env.DB.prepare("SELECT projectId, status FROM workspace_runs WHERE ownerId = ? AND id = ?")
    .bind(ownerId, parentRunId).first<{ projectId: string; status: string }>();
  if (!parent || parent.status !== "ready" || parent.projectId !== projectId) {
    throw new WorkspaceError(409, "PARENT_NOT_SYNCED", "Sync the parent run in the same project before syncing this child run.");
  }
}

async function acquireSyncLease(env: AuthEnvironment & { DB: D1Binding }, ownerId: string): Promise<string> {
  const leaseId = crypto.randomUUID();
  const now = Date.now();
  await env.DB.prepare("DELETE FROM workspace_sync_leases WHERE ownerId = ? AND expiresAt <= ?").bind(ownerId, now).run();
  const result = await env.DB.prepare(`INSERT INTO workspace_sync_leases (ownerId, leaseId, expiresAt, createdAt)
    SELECT ?, ?, ?, ? WHERE EXISTS (SELECT 1 FROM workspace_account_state WHERE ownerId = ? AND status = 'active')
    AND (SELECT count(*) FROM workspace_sync_leases WHERE ownerId = ? AND expiresAt > ?) < ?`)
    .bind(ownerId, leaseId, now + SYNC_LEASE_TTL_MS, now, ownerId, ownerId, now, MAX_ACTIVE_SYNC_LEASES).run();
  if (result.meta.changes !== 1) {
    if (await accountIsDeleting(env, ownerId)) throw accountDeletionConflict();
    throw new WorkspaceError(429, "SYNC_CONCURRENCY_LIMIT", "Two private sync batches are already active for this account. Retry after one completes.", true);
  }
  return leaseId;
}

async function renewSyncLease(env: AuthEnvironment & { DB: D1Binding }, ownerId: string, leaseId: string): Promise<void> {
  const result = await env.DB.prepare(`UPDATE workspace_sync_leases SET expiresAt = ? WHERE ownerId = ? AND leaseId = ?
    AND expiresAt > ? AND EXISTS (SELECT 1 FROM workspace_account_state WHERE ownerId = ? AND status = 'active')`)
    .bind(Date.now() + SYNC_LEASE_TTL_MS, ownerId, leaseId, Date.now(), ownerId).run();
  if (result.meta.changes !== 1) throw accountDeletionConflict();
}

async function releaseSyncLease(env: AuthEnvironment & { DB: D1Binding }, ownerId: string, leaseId: string): Promise<void> {
  await env.DB.prepare("DELETE FROM workspace_sync_leases WHERE ownerId = ? AND leaseId = ?").bind(ownerId, leaseId).run();
}

export async function syncBatch(env: AuthEnvironment, ownerId: string, batch: SyncBatch): Promise<{ results: Array<{ id: string; status: "synced" | "already-synced"; payloadSha256: string }> }> {
  assertStorage(env);
  await ensureAccountActive(env, ownerId);
  const leaseId = await acquireSyncLease(env, ownerId);
  try {
    await ensureProject(env, ownerId, batch.project);
    const results: Array<{ id: string; status: "synced" | "already-synced"; payloadSha256: string }> = [];
    for (const { run, parentRunId } of batch.runs) {
      await renewSyncLease(env, ownerId, leaseId);
      if (parentRunId) await readParent(env, ownerId, parentRunId, batch.project.id);
      const payload = JSON.stringify(run);
      const payloadBytes = new TextEncoder().encode(payload).byteLength;
      if (payloadBytes > MAX_SYNC_RUN_BYTES) throw new WorkspaceError(413, "RUN_TOO_LARGE", "A run snapshot exceeds the 2 MiB limit.");
      const payloadSha256 = await digest(payload);
      const objectKey = `private/${ownerId}/runs/${run.id}/${payloadSha256}.json`;
      let existing = await env.DB.prepare("SELECT * FROM workspace_runs WHERE ownerId = ? AND id = ?")
        .bind(ownerId, run.id).first<DbRun>();
      if (existing?.status === "deleted") throw new WorkspaceError(410, "RUN_DELETED", "A deleted cloud run ID cannot be reused.");
      if (existing?.status === "deleting") throw new WorkspaceError(409, "RUN_DELETING", "This run is being removed from private storage; retry deletion before syncing it again.");
      if (existing && (existing.payloadSha256 !== payloadSha256
        || existing.projectId !== batch.project.id
        || existing.parentRunId !== parentRunId)) {
        throw new WorkspaceError(409, "RUN_ID_CONFLICT", "This immutable run ID already exists with different content, project, or parent lineage.");
      }
      if (!existing) {
        const now = Date.now();
        try {
          const inserted = await env.DB.prepare(`INSERT INTO workspace_runs
            (ownerId, id, projectId, parentRunId, title, schemaVersion, payloadSha256, payloadBytes, objectKey, status, createdAt, syncedAt)
            SELECT ?, ?, ?, ?, ?, 1, ?, ?, ?, 'pending', ?, ? WHERE EXISTS (
              SELECT 1 FROM workspace_projects WHERE ownerId = ? AND id = ? AND deletedAt IS NULL
            )`)
            .bind(ownerId, run.id, batch.project.id, parentRunId, run.title, payloadSha256, payloadBytes, objectKey, Date.parse(run.created_at), now, ownerId, batch.project.id).run();
          if (inserted.meta.changes !== 1) throw new WorkspaceError(409, "PROJECT_NOT_FOUND", "The cloud project was removed or changed before this run could sync.");
        } catch (error) {
          if (error instanceof WorkspaceError) throw error;
          const raced = await env.DB.prepare("SELECT payloadSha256, projectId, parentRunId, status FROM workspace_runs WHERE ownerId = ? AND id = ?")
            .bind(ownerId, run.id).first<{ payloadSha256: string; projectId: string; parentRunId: string | null; status: string }>();
          if (await accountIsDeleting(env, ownerId)) throw accountDeletionConflict();
          if (!raced || raced.payloadSha256 !== payloadSha256 || raced.projectId !== batch.project.id
            || raced.parentRunId !== parentRunId || raced.status === "deleted" || raced.status === "deleting") {
            throw new WorkspaceError(409, "SYNC_CONFLICT", "The account quota was reached or another device saved conflicting run content, project, or parent lineage.");
          }
        }
        existing = await env.DB.prepare("SELECT * FROM workspace_runs WHERE ownerId = ? AND id = ?")
          .bind(ownerId, run.id).first<DbRun>();
      }
      if (!existing) throw new WorkspaceError(503, "SYNC_METADATA_UNAVAILABLE", "The run metadata could not be confirmed; retry this sync.", true);
      const storedObject = await env.WORKSPACE_RUNS.get(existing.objectKey);
      if (existing.status !== "ready" || !storedObject) {
        await env.WORKSPACE_RUNS.put(objectKey, payload, {
          httpMetadata: { contentType: "application/json", cacheControl: "private, no-store" },
          customMetadata: { sha256: payloadSha256, ownerId, runId: run.id },
        });
        await env.DB.prepare("UPDATE workspace_runs SET status = 'ready', syncedAt = ? WHERE ownerId = ? AND id = ? AND payloadSha256 = ? AND status = 'pending'")
          .bind(Date.now(), ownerId, run.id, payloadSha256).run();
        const ready = await env.DB.prepare("SELECT status FROM workspace_runs WHERE ownerId = ? AND id = ?").bind(ownerId, run.id).first<{ status: string }>();
        if (ready?.status !== "ready") {
          await env.WORKSPACE_RUNS.delete(objectKey);
          throw new WorkspaceError(409, "RUN_DELETE_RACE", "This run was deleted while sync was in progress.");
        }
        results.push({ id: run.id, status: "synced", payloadSha256 });
      } else {
        results.push({ id: run.id, status: "already-synced", payloadSha256 });
      }
    }
    return SyncBatchResultSchema.parse({ results });
  } finally {
    await releaseSyncLease(env, ownerId, leaseId);
  }
}

export async function listRuns(env: AuthEnvironment, ownerId: string, url: URL): Promise<{ runs: RunManifest[]; nextCursor: string | null }> {
  assertStorage(env);
  await assertAccountNotDeleting(env, ownerId);
  const allowedQueryKeys = new Set(["projectId", "limit", "cursor"]);
  for (const key of url.searchParams.keys()) {
    if (!allowedQueryKeys.has(key) || url.searchParams.getAll(key).length !== 1) {
      throw new WorkspaceError(400, "INVALID_QUERY", "Run listing accepts one projectId, limit, and cursor value at most.");
    }
  }
  const projectId = url.searchParams.get("projectId");
  if (projectId !== null && projectId !== "default" && !Uuid.safeParse(projectId).success) throw new WorkspaceError(400, "INVALID_PROJECT_ID", "The project filter is invalid.");
  const rawLimit = url.searchParams.get("limit") ?? "25";
  if (!/^\d{1,2}$/.test(rawLimit) || Number(rawLimit) < 1 || Number(rawLimit) > 25) throw new WorkspaceError(400, "INVALID_PAGE_SIZE", "Page size must be from 1 to 25.");
  const limit = Number(rawLimit);
  const cursor = url.searchParams.get("cursor");
  let cursorDate: number | null = null;
  let cursorId: string | null = null;
  if (cursor) {
    const match = /^([0-9]{1,16}):([0-9a-f-]{36})$/i.exec(cursor);
    if (!match) throw new WorkspaceError(400, "INVALID_CURSOR", "The run page cursor is invalid.");
    cursorDate = Number(match[1]); cursorId = match[2];
  }
  const cursorPredicate = cursorDate === null || cursorId === null
    ? undefined
    : or(
      lt(workspaceRuns.createdAt, cursorDate),
      and(eq(workspaceRuns.createdAt, cursorDate), lt(workspaceRuns.id, cursorId)),
    );
  const db = workspaceDb(env.DB);
  const rows = await db.select({
    id: workspaceRuns.id,
    projectId: workspaceRuns.projectId,
    parentRunId: workspaceRuns.parentRunId,
    title: workspaceRuns.title,
    schemaVersion: workspaceRuns.schemaVersion,
    payloadSha256: workspaceRuns.payloadSha256,
    payloadBytes: workspaceRuns.payloadBytes,
    createdAt: workspaceRuns.createdAt,
    syncedAt: workspaceRuns.syncedAt,
    status: workspaceRuns.status,
  }).from(workspaceRuns).where(and(
    eq(workspaceRuns.ownerId, ownerId),
    ne(workspaceRuns.status, "deleted"),
    projectId === null ? undefined : eq(workspaceRuns.projectId, projectId),
    cursorPredicate,
  )).orderBy(desc(workspaceRuns.createdAt), desc(workspaceRuns.id)).limit(limit + 1);
  const more = rows.length > limit;
  const selected = rows.slice(0, limit).map((row) => ({
    id: row.id, projectId: row.projectId, parentRunId: row.parentRunId,
    title: row.title, schemaVersion: row.schemaVersion as 1, payloadSha256: row.payloadSha256, payloadBytes: row.payloadBytes,
    createdAt: new Date(row.createdAt).toISOString(), syncedAt: new Date(row.syncedAt).toISOString(),
    status: row.status as "pending" | "ready" | "deleting",
  }));
  const last = selected.at(-1);
  return RunListSchema.parse({ runs: selected, nextCursor: more && last ? `${Date.parse(last.createdAt)}:${last.id}` : null });
}

export async function listProjects(env: AuthEnvironment, ownerId: string): Promise<z.infer<typeof WorkspaceProjectListSchema>> {
  assertMetadataStorage(env);
  await assertAccountNotDeleting(env, ownerId);
  const rows = await workspaceDb(env.DB).select({
    id: workspaceProjects.id,
    name: workspaceProjects.name,
    revision: workspaceProjects.revision,
    createdAt: workspaceProjects.createdAt,
    runCount: count(sql`CASE WHEN ${workspaceRuns.status} != 'deleted' THEN 1 END`).mapWith(Number),
  }).from(workspaceProjects).leftJoin(workspaceRuns, and(
    eq(workspaceRuns.ownerId, workspaceProjects.ownerId),
    eq(workspaceRuns.projectId, workspaceProjects.id),
  )).where(and(
    eq(workspaceProjects.ownerId, ownerId),
    isNull(workspaceProjects.deletedAt),
  )).groupBy(workspaceProjects.ownerId, workspaceProjects.id, workspaceProjects.name, workspaceProjects.createdAt)
    .orderBy(workspaceProjects.createdAt, workspaceProjects.id).limit(11);
  return WorkspaceProjectListSchema.parse({ projects: rows.map((row) => ({
    id: row.id, name: row.name, revision: row.revision, createdAt: new Date(row.createdAt).toISOString(), runCount: row.runCount,
  })) });
}

type WorkspaceProjectRecord = { id: string; name: string; revision: number; createdAt: number; updatedAt: number; deletedAt: number | null };

function projectConflict(): WorkspaceError {
  return new WorkspaceError(409, "PROJECT_REVISION_CONFLICT", "The project changed on another device. Refresh the project list and retry with its latest revision.");
}

function projectLimitError(error: unknown): WorkspaceError | null {
  return error instanceof Error && error.message.includes("workspace project quota exceeded")
    ? new WorkspaceError(409, "PROJECT_LIMIT_REACHED", "The account project limit has been reached.")
    : null;
}

export async function createProject(env: AuthEnvironment, ownerId: string, input: unknown): Promise<z.infer<typeof WorkspaceProjectCreateResultSchema>> {
  assertMetadataStorage(env);
  const parsed = WorkspaceProjectCreateSchema.safeParse(input);
  if (!parsed.success) throw new WorkspaceError(422, "INVALID_PROJECT", "Project ID or name is invalid.");
  await ensureAccountActive(env, ownerId);
  const now = Date.now();
  let created = false;
  try {
    const inserted = await env.DB.prepare(`INSERT INTO workspace_projects (ownerId, id, name, revision, createdAt, updatedAt)
      SELECT ?, ?, ?, 1, ?, ? WHERE EXISTS (
        SELECT 1 FROM workspace_account_state WHERE ownerId = ? AND status = 'active'
      ) ON CONFLICT(ownerId, id) DO NOTHING`).bind(ownerId, parsed.data.id, parsed.data.name, now, now, ownerId).run();
    created = inserted.meta.changes === 1;
  } catch (error) {
    if (await accountIsDeleting(env, ownerId)) throw accountDeletionConflict();
    const limitError = projectLimitError(error);
    if (limitError) throw limitError;
    throw error;
  }
  if (await accountIsDeleting(env, ownerId)) throw accountDeletionConflict();
  const row = await env.DB.prepare("SELECT id, name, revision, createdAt, updatedAt, deletedAt FROM workspace_projects WHERE ownerId = ? AND id = ?")
    .bind(ownerId, parsed.data.id).first<WorkspaceProjectRecord>();
  if (!row || row.deletedAt !== null || row.name !== parsed.data.name) {
    throw new WorkspaceError(409, "PROJECT_ID_CONFLICT", "The project ID already exists with different or deleted metadata.");
  }
  return WorkspaceProjectCreateResultSchema.parse({
    project: { id: row.id, name: row.name, revision: row.revision, createdAt: new Date(row.createdAt).toISOString() }, created,
  });
}

export async function renameProject(env: AuthEnvironment, ownerId: string, projectId: string, input: unknown): Promise<z.infer<typeof WorkspaceProjectRenameResultSchema>> {
  assertMetadataStorage(env);
  const parsed = WorkspaceProjectRenameSchema.safeParse(input);
  if (!parsed.success) throw new WorkspaceError(422, "INVALID_PROJECT", "Project name or expected revision is invalid.");
  if (projectId === "default") throw new WorkspaceError(409, "DEFAULT_PROJECT_IMMUTABLE", "The default project cannot be renamed or deleted.");
  if (!Uuid.safeParse(projectId).success) throw new WorkspaceError(404, "PROJECT_NOT_FOUND", "No accessible project exists.");
  const now = Date.now();
  await ensureAccountActive(env, ownerId);
  const changed = await env.DB.prepare(`UPDATE workspace_projects SET name = ?, revision = revision + 1, updatedAt = ?
    WHERE ownerId = ? AND id = ? AND deletedAt IS NULL AND revision = ?
      AND EXISTS (SELECT 1 FROM workspace_account_state WHERE ownerId = ? AND status = 'active')`)
    .bind(parsed.data.name, now, ownerId, projectId, parsed.data.expectedRevision, ownerId).run();
  if (changed.meta.changes !== 1) {
    if (await accountIsDeleting(env, ownerId)) throw accountDeletionConflict();
    const current = await env.DB.prepare("SELECT id, name, revision, createdAt, updatedAt, deletedAt FROM workspace_projects WHERE ownerId = ? AND id = ?")
      .bind(ownerId, projectId).first<WorkspaceProjectRecord>();
    if (!current || current.deletedAt !== null) throw new WorkspaceError(404, "PROJECT_NOT_FOUND", "No accessible project exists.");
    throw projectConflict();
  }
  const row = await env.DB.prepare("SELECT id, name, revision, createdAt, updatedAt, deletedAt FROM workspace_projects WHERE ownerId = ? AND id = ?")
    .bind(ownerId, projectId).first<WorkspaceProjectRecord>();
  if (!row || row.deletedAt !== null) throw new WorkspaceError(404, "PROJECT_NOT_FOUND", "No accessible project exists.");
  return WorkspaceProjectRenameResultSchema.parse({
    project: { id: row.id, name: row.name, revision: row.revision, createdAt: new Date(row.createdAt).toISOString() },
  });
}

export async function deleteProject(env: AuthEnvironment, ownerId: string, projectId: string, input: unknown): Promise<z.infer<typeof WorkspaceProjectDeleteResultSchema>> {
  assertMetadataStorage(env);
  const parsed = WorkspaceProjectDeleteSchema.safeParse(input);
  if (!parsed.success) throw new WorkspaceError(422, "INVALID_PROJECT_REVISION", "A positive expected revision is required.");
  if (projectId === "default") throw new WorkspaceError(409, "DEFAULT_PROJECT_IMMUTABLE", "The default project cannot be renamed or deleted.");
  if (!Uuid.safeParse(projectId).success) throw new WorkspaceError(404, "PROJECT_NOT_FOUND", "No accessible project exists.");
  const now = Date.now();
  await ensureAccountActive(env, ownerId);
  const changed = await env.DB.prepare(`UPDATE workspace_projects SET deletedAt = ?, revision = revision + 1, updatedAt = ?
    WHERE ownerId = ? AND id = ? AND deletedAt IS NULL AND revision = ?
      AND EXISTS (SELECT 1 FROM workspace_account_state WHERE ownerId = ? AND status = 'active')
      AND NOT EXISTS (SELECT 1 FROM workspace_runs WHERE ownerId = ? AND projectId = ? AND status != 'deleted')
      AND NOT EXISTS (SELECT 1 FROM workspace_experiments WHERE ownerId = ? AND projectId = ? AND deletedAt IS NULL)`)
    .bind(now, now, ownerId, projectId, parsed.data.expectedRevision, ownerId, ownerId, projectId, ownerId, projectId).run();
  if (changed.meta.changes !== 1) {
    if (await accountIsDeleting(env, ownerId)) throw accountDeletionConflict();
    const current = await env.DB.prepare("SELECT id, name, revision, createdAt, updatedAt, deletedAt FROM workspace_projects WHERE ownerId = ? AND id = ?")
      .bind(ownerId, projectId).first<WorkspaceProjectRecord>();
    if (!current || current.deletedAt !== null) throw new WorkspaceError(404, "PROJECT_NOT_FOUND", "No accessible project exists.");
    if (current.revision !== parsed.data.expectedRevision) throw projectConflict();
    throw new WorkspaceError(409, "PROJECT_NOT_EMPTY", "Delete the project's cloud runs and experiments before deleting it.");
  }
  return WorkspaceProjectDeleteResultSchema.parse({ deleted: true, revision: parsed.data.expectedRevision + 1 });
}

type DbExperiment = {
  id: string; projectId: string; moduleId: string; title: string; notes: string; tagsJson: string; baselineRunId: string | null;
  parentExperimentId: string | null; revision: number; createdAt: number; updatedAt: number; deletedAt: number | null;
};

function assertMetadataStorage(env: AuthEnvironment): asserts env is AuthEnvironment & { DB: D1Binding } {
  if (!env.DB) throw new WorkspaceError(503, "PERSISTENCE_NOT_CONFIGURED", "Private experiment metadata is not configured for this environment.", true);
}

function experimentManifest(row: DbExperiment, projectId: string): z.infer<typeof WorkspaceExperimentManifestSchema> {
  let tags: unknown;
  try { tags = JSON.parse(row.tagsJson); } catch { throw new WorkspaceError(503, "EXPERIMENT_METADATA_INVALID", "Stored experiment metadata could not be read safely."); }
  return WorkspaceExperimentManifestSchema.parse({
    schema_version: 1, id: row.id, project_id: projectId, module_id: row.moduleId, title: row.title, notes: row.notes, tags,
    baseline_run_id: row.baselineRunId, parent_experiment_id: row.parentExperimentId,
    created_at: new Date(row.createdAt).toISOString(), updated_at: new Date(row.updatedAt).toISOString(),
    revision: row.revision, deleted_at: row.deletedAt === null ? null : new Date(row.deletedAt).toISOString(),
  });
}

function sameExperiment(row: DbExperiment, input: z.infer<typeof WorkspaceExperimentUpsertSchema>): boolean {
  return row.projectId === input.project_id && row.moduleId === input.module_id && row.title === input.title && row.notes === input.notes
    && row.tagsJson === JSON.stringify(input.tags) && row.baselineRunId === input.baseline_run_id
    && row.parentExperimentId === input.parent_experiment_id && row.createdAt === Date.parse(input.created_at)
    && row.updatedAt === Date.parse(input.updated_at);
}

async function validateExperimentReferences(
  env: AuthEnvironment & { DB: D1Binding }, ownerId: string, input: z.infer<typeof WorkspaceExperimentUpsertSchema>,
): Promise<void> {
  const project = await env.DB.prepare("SELECT id FROM workspace_projects WHERE ownerId = ? AND id = ? AND deletedAt IS NULL")
    .bind(ownerId, input.project_id).first<{ id: string }>();
  if (!project) throw new WorkspaceError(404, "PROJECT_NOT_FOUND", "No accessible project exists.");
  if (input.baseline_run_id) {
    const baseline = await env.DB.prepare("SELECT projectId, status FROM workspace_runs WHERE ownerId = ? AND id = ?")
      .bind(ownerId, input.baseline_run_id).first<{ projectId: string; status: string }>();
    if (!baseline || baseline.projectId !== input.project_id || baseline.status !== "ready") {
      throw new WorkspaceError(409, "BASELINE_RUN_NOT_SYNCED", "The baseline must reference a ready cloud run in the same project.");
    }
  }
  if (input.parent_experiment_id) {
    const parent = await env.DB.prepare("SELECT projectId, deletedAt FROM workspace_experiments WHERE ownerId = ? AND id = ?")
      .bind(ownerId, input.parent_experiment_id).first<{ projectId: string; deletedAt: number | null }>();
    if (!parent || parent.projectId !== input.project_id || parent.deletedAt !== null) {
      throw new WorkspaceError(409, "PARENT_EXPERIMENT_NOT_SYNCED", "The parent experiment must be active in the same cloud project before syncing a branch.");
    }
  }
}

export async function listExperiments(env: AuthEnvironment, ownerId: string, url: URL): Promise<z.infer<typeof WorkspaceExperimentListSchema>> {
  assertMetadataStorage(env);
  await assertAccountNotDeleting(env, ownerId);
  const allowedQueryKeys = new Set(["projectId", "limit", "cursor"]);
  for (const key of url.searchParams.keys()) {
    if (!allowedQueryKeys.has(key) || url.searchParams.getAll(key).length !== 1) {
      throw new WorkspaceError(400, "INVALID_QUERY", "Experiment listing accepts one projectId, limit, and cursor value at most.");
    }
  }
  const projectId = url.searchParams.get("projectId");
  if (!projectId || !ProjectId.safeParse(projectId).success) throw new WorkspaceError(400, "INVALID_PROJECT_ID", "A cloud project ID is required.");
  const rawLimit = url.searchParams.get("limit") ?? "50";
  if (!/^\d{1,2}$/.test(rawLimit) || Number(rawLimit) < 1 || Number(rawLimit) > 50) throw new WorkspaceError(400, "INVALID_PAGE_SIZE", "Experiment page size must be from 1 to 50.");
  const limit = Number(rawLimit);
  const rawCursor = url.searchParams.get("cursor");
  let cursorDate: number | null = null;
  let cursorId: string | null = null;
  if (rawCursor) {
    const match = /^([0-9]{1,16}):([0-9a-f-]{36})$/i.exec(rawCursor);
    if (!match) throw new WorkspaceError(400, "INVALID_CURSOR", "The experiment page cursor is invalid.");
    cursorDate = Number(match[1]); cursorId = match[2];
  }
  const project = await env.DB.prepare("SELECT id FROM workspace_projects WHERE ownerId = ? AND id = ? AND deletedAt IS NULL")
    .bind(ownerId, projectId).first<{ id: string }>();
  if (!project) throw new WorkspaceError(404, "PROJECT_NOT_FOUND", "No accessible project exists.");
  const rows = await workspaceDb(env.DB).select().from(workspaceExperiments).where(and(
    eq(workspaceExperiments.ownerId, ownerId), eq(workspaceExperiments.projectId, projectId),
    cursorDate === null || cursorId === null ? undefined : or(
      lt(workspaceExperiments.updatedAt, cursorDate),
      and(eq(workspaceExperiments.updatedAt, cursorDate), lt(workspaceExperiments.id, cursorId)),
    ),
  )).orderBy(desc(workspaceExperiments.updatedAt), desc(workspaceExperiments.id)).limit(limit + 1);
  const more = rows.length > limit;
  const selected = rows.slice(0, limit).map((row) => experimentManifest(row, projectId));
  const last = selected.at(-1);
  return WorkspaceExperimentListSchema.parse({ experiments: selected, nextCursor: more && last ? `${Date.parse(last.updated_at)}:${last.id}` : null });
}

export async function upsertExperiment(
  env: AuthEnvironment, ownerId: string, experimentId: string, input: unknown,
): Promise<{ result: z.infer<typeof WorkspaceExperimentUpsertResultSchema>; created: boolean }> {
  assertMetadataStorage(env);
  if (!Uuid.safeParse(experimentId).success) throw new WorkspaceError(422, "INVALID_EXPERIMENT", "The experiment ID is invalid.");
  const parsed = WorkspaceExperimentUpsertSchema.safeParse(input);
  if (!parsed.success) throw new WorkspaceError(422, "INVALID_EXPERIMENT", "Experiment metadata or expected revision is invalid.");
  const value = parsed.data;
  await ensureAccountActive(env, ownerId);
  await validateExperimentReferences(env, ownerId, value);
  const now = Date.now();
  const current = await env.DB.prepare("SELECT * FROM workspace_experiments WHERE ownerId = ? AND id = ?")
    .bind(ownerId, experimentId).first<DbExperiment>();
  let created = false;
  if (!current) {
    if (value.expected_revision !== null) throw new WorkspaceError(409, "EXPERIMENT_REVISION_CONFLICT", "The experiment does not exist at the expected revision. Refresh cloud metadata before retrying.");
    try {
      const inserted = await env.DB.prepare(`INSERT INTO workspace_experiments
        (ownerId, id, projectId, moduleId, title, notes, tagsJson, baselineRunId, parentExperimentId, revision, createdAt, updatedAt)
        SELECT ?, ?, ?, ?, ?, ?, ?, ?, ?, 1, ?, ? WHERE EXISTS (
          SELECT 1 FROM workspace_projects WHERE ownerId = ? AND id = ? AND deletedAt IS NULL
        ) AND EXISTS (SELECT 1 FROM workspace_account_state WHERE ownerId = ? AND status = 'active')
        AND (? IS NULL OR EXISTS (SELECT 1 FROM workspace_runs WHERE ownerId = ? AND id = ? AND projectId = ? AND status = 'ready'))
        AND (? IS NULL OR EXISTS (SELECT 1 FROM workspace_experiments WHERE ownerId = ? AND id = ? AND projectId = ? AND deletedAt IS NULL))
        ON CONFLICT(ownerId, id) DO NOTHING`)
        .bind(ownerId, experimentId, value.project_id, value.module_id, value.title, value.notes, JSON.stringify(value.tags), value.baseline_run_id,
          value.parent_experiment_id, Date.parse(value.created_at), Date.parse(value.updated_at), ownerId, value.project_id, ownerId,
          value.baseline_run_id, ownerId, value.baseline_run_id, value.project_id,
          value.parent_experiment_id, ownerId, value.parent_experiment_id, value.project_id).run();
      created = inserted.meta.changes === 1;
    } catch (error) {
      if (await accountIsDeleting(env, ownerId)) throw accountDeletionConflict();
      if (error instanceof Error && error.message.includes("workspace experiment quota exceeded")) throw new WorkspaceError(409, "EXPERIMENT_LIMIT_REACHED", "A project can contain at most 50 active experiments.");
      if (error instanceof Error && error.message.includes("workspace experiment history limit exceeded")) throw new WorkspaceError(409, "EXPERIMENT_HISTORY_LIMIT_REACHED", "This project reached the 5,000-record experiment metadata history limit. Cloud tombstones are retained until account deletion so offline devices cannot restore deleted metadata.");
      if (error instanceof Error && (error.message.includes("workspace_experiments_project_title_uq") || error.message.includes("workspace_experiments.ownerId, workspace_experiments.projectId"))) throw new WorkspaceError(409, "EXPERIMENT_TITLE_CONFLICT", "An experiment with this title already exists in the project.");
      throw error;
    }
  } else {
    if (current.deletedAt !== null) throw new WorkspaceError(410, "EXPERIMENT_DELETED", "A deleted cloud experiment ID cannot be reused.");
    if (current.projectId !== value.project_id || current.moduleId !== value.module_id) throw new WorkspaceError(409, "EXPERIMENT_PROJECT_CONFLICT", "An experiment cannot move between cloud projects or modules.");
    if (current.createdAt !== Date.parse(value.created_at) || current.parentExperimentId !== value.parent_experiment_id) {
      throw new WorkspaceError(409, "EXPERIMENT_LINEAGE_IMMUTABLE", "An experiment's creation time and parent branch cannot be changed after creation.");
    }
    if (Date.parse(value.updated_at) < current.updatedAt) throw new WorkspaceError(409, "EXPERIMENT_REVISION_CONFLICT", "The experiment timestamp is older than its current cloud revision.");
    if (sameExperiment(current, value)) return { result: WorkspaceExperimentUpsertResultSchema.parse({ experiment: experimentManifest(current, current.projectId) }), created: false };
    if (value.expected_revision === null) {
      throw new WorkspaceError(409, "EXPERIMENT_REVISION_CONFLICT", "The experiment already exists. Refresh cloud metadata before updating it.");
    }
    let changed: { meta: { changes: number } };
    try {
      changed = await env.DB.prepare(`UPDATE workspace_experiments SET title = ?, notes = ?, tagsJson = ?, baselineRunId = ?,
      parentExperimentId = ?, updatedAt = ?, revision = revision + 1
      WHERE ownerId = ? AND id = ? AND projectId = ? AND revision = ? AND deletedAt IS NULL
      AND EXISTS (SELECT 1 FROM workspace_projects WHERE ownerId = ? AND id = ? AND deletedAt IS NULL)
      AND EXISTS (SELECT 1 FROM workspace_account_state WHERE ownerId = ? AND status = 'active')
      AND (? IS NULL OR EXISTS (SELECT 1 FROM workspace_runs WHERE ownerId = ? AND id = ? AND projectId = ? AND status = 'ready'))
      AND (? IS NULL OR EXISTS (SELECT 1 FROM workspace_experiments WHERE ownerId = ? AND id = ? AND projectId = ? AND deletedAt IS NULL))`)
      .bind(value.title, value.notes, JSON.stringify(value.tags), value.baseline_run_id, value.parent_experiment_id,
        Date.parse(value.updated_at), ownerId, experimentId, value.project_id, value.expected_revision, ownerId, value.project_id, ownerId,
        value.baseline_run_id, ownerId, value.baseline_run_id, value.project_id,
        value.parent_experiment_id, ownerId, value.parent_experiment_id, value.project_id).run();
    } catch (error) {
      if (await accountIsDeleting(env, ownerId)) throw accountDeletionConflict();
      if (error instanceof Error && (error.message.includes("workspace_experiments_project_title_uq") || error.message.includes("workspace_experiments.ownerId, workspace_experiments.projectId"))) throw new WorkspaceError(409, "EXPERIMENT_TITLE_CONFLICT", "An experiment with this title already exists in the project.");
      throw error;
    }
    if (changed.meta.changes !== 1) {
      if (await accountIsDeleting(env, ownerId)) throw accountDeletionConflict();
      const latest = await env.DB.prepare("SELECT * FROM workspace_experiments WHERE ownerId = ? AND id = ?")
        .bind(ownerId, experimentId).first<DbExperiment>();
      if (latest && latest.deletedAt === null && sameExperiment(latest, value)) {
        return { result: WorkspaceExperimentUpsertResultSchema.parse({ experiment: experimentManifest(latest, latest.projectId) }), created: false };
      }
      if (!latest || latest.deletedAt !== null) throw new WorkspaceError(404, "EXPERIMENT_NOT_FOUND", "No active cloud experiment exists.");
      throw new WorkspaceError(409, "EXPERIMENT_REVISION_CONFLICT", "The experiment changed on another device. Refresh cloud metadata and resolve the conflict before retrying.");
    }
  }
  if (await accountIsDeleting(env, ownerId)) throw accountDeletionConflict();
  const row = await env.DB.prepare("SELECT * FROM workspace_experiments WHERE ownerId = ? AND id = ?")
    .bind(ownerId, experimentId).first<DbExperiment>();
  if (!row && value.expected_revision === null) {
    const titleOwner = await env.DB.prepare("SELECT id FROM workspace_experiments WHERE ownerId = ? AND projectId = ? AND lower(title) = lower(?) AND deletedAt IS NULL")
      .bind(ownerId, value.project_id, value.title).first<{ id: string }>();
    if (titleOwner) throw new WorkspaceError(409, "EXPERIMENT_TITLE_CONFLICT", "An experiment with this title already exists in the project.");
    const project = await env.DB.prepare("SELECT id FROM workspace_projects WHERE ownerId = ? AND id = ? AND deletedAt IS NULL")
      .bind(ownerId, value.project_id).first<{ id: string }>();
    if (!project) throw new WorkspaceError(404, "PROJECT_NOT_FOUND", "No accessible project exists.");
    throw new WorkspaceError(409, "EXPERIMENT_SYNC_RACE", "Another device changed this experiment during sync. Refresh cloud metadata before retrying.");
  }
  if (!row) throw new WorkspaceError(503, "EXPERIMENT_METADATA_UNAVAILABLE", "The experiment metadata could not be confirmed; retry this sync.", true);
  if (row.deletedAt !== null) throw new WorkspaceError(410, "EXPERIMENT_DELETED", "A deleted cloud experiment ID cannot be reused.");
  if (!sameExperiment(row, value)) throw new WorkspaceError(409, "EXPERIMENT_REVISION_CONFLICT", "The experiment changed while sync was in progress. Refresh cloud metadata before retrying.");
  return { result: WorkspaceExperimentUpsertResultSchema.parse({ experiment: experimentManifest(row, row.projectId) }), created };
}

export async function deleteExperiment(
  env: AuthEnvironment, ownerId: string, experimentId: string, input: unknown,
): Promise<z.infer<typeof WorkspaceExperimentDeleteResultSchema>> {
  assertMetadataStorage(env);
  if (!Uuid.safeParse(experimentId).success) throw new WorkspaceError(404, "EXPERIMENT_NOT_FOUND", "No accessible experiment exists.");
  const parsed = WorkspaceExperimentDeleteSchema.safeParse(input);
  if (!parsed.success) throw new WorkspaceError(422, "INVALID_EXPERIMENT_REVISION", "A positive expected revision is required.");
  await ensureAccountActive(env, ownerId);
  const now = Date.now();
  const changed = await env.DB.prepare(`UPDATE workspace_experiments SET deletedAt = ?, updatedAt = ?, revision = revision + 1
    WHERE ownerId = ? AND id = ? AND deletedAt IS NULL AND revision = ?
      AND EXISTS (SELECT 1 FROM workspace_account_state WHERE ownerId = ? AND status = 'active')
      AND NOT EXISTS (SELECT 1 FROM workspace_experiments WHERE ownerId = ? AND parentExperimentId = ? AND deletedAt IS NULL)`)
    .bind(now, now, ownerId, experimentId, parsed.data.expectedRevision, ownerId, ownerId, experimentId).run();
  if (changed.meta.changes !== 1) {
    if (await accountIsDeleting(env, ownerId)) throw accountDeletionConflict();
    const current = await env.DB.prepare("SELECT revision, deletedAt FROM workspace_experiments WHERE ownerId = ? AND id = ?")
      .bind(ownerId, experimentId).first<{ revision: number; deletedAt: number | null }>();
    if (!current) throw new WorkspaceError(404, "EXPERIMENT_NOT_FOUND", "No accessible experiment exists.");
    if (current.deletedAt !== null && current.revision === parsed.data.expectedRevision + 1) {
      return WorkspaceExperimentDeleteResultSchema.parse({ deleted: true, revision: current.revision, deleted_at: new Date(current.deletedAt).toISOString() });
    }
    if (current.deletedAt !== null) throw new WorkspaceError(410, "EXPERIMENT_DELETED", "The cloud experiment was already deleted at a different revision.");
    if (current.revision !== parsed.data.expectedRevision) throw new WorkspaceError(409, "EXPERIMENT_REVISION_CONFLICT", "The experiment changed on another device. Refresh cloud metadata before retrying.");
    throw new WorkspaceError(409, "EXPERIMENT_HAS_BRANCHES", "Delete or reparent active child experiments before deleting this experiment.");
  }
  return WorkspaceExperimentDeleteResultSchema.parse({ deleted: true, revision: parsed.data.expectedRevision + 1, deleted_at: new Date(now).toISOString() });
}

async function findRun(env: AuthEnvironment & { DB: D1Binding }, ownerId: string, runId: string): Promise<DbRun> {
  if (!Uuid.safeParse(runId).success) throw new WorkspaceError(404, "RUN_NOT_FOUND", "No accessible run exists.");
  const row = await env.DB.prepare("SELECT * FROM workspace_runs WHERE ownerId = ? AND id = ?")
    .bind(ownerId, runId).first<DbRun>();
  if (!row) throw new WorkspaceError(404, "RUN_NOT_FOUND", "No accessible run exists.");
  return row;
}

export async function getRun(env: AuthEnvironment, ownerId: string, runId: string): Promise<WorkspaceRun> {
  assertStorage(env);
  await assertAccountNotDeleting(env, ownerId);
  const row = await findRun(env, ownerId, runId);
  if (row.status !== "ready" || row.deletedAt !== null) throw new WorkspaceError(404, "RUN_NOT_FOUND", "No accessible run exists.");
  const object = await env.WORKSPACE_RUNS.get(row.objectKey);
  if (!object) throw new WorkspaceError(503, "RUN_OBJECT_MISSING", "The private run artifact is temporarily unavailable.", true);
  if (object.customMetadata?.sha256 !== row.payloadSha256 || object.customMetadata?.ownerId !== ownerId || object.customMetadata?.runId !== runId) {
    throw new WorkspaceError(503, "RUN_OBJECT_MISMATCH", "The private run artifact could not be verified.", true);
  }
  const payload = await object.text();
  if (new TextEncoder().encode(payload).byteLength !== row.payloadBytes || await digest(payload) !== row.payloadSha256) {
    throw new WorkspaceError(503, "RUN_OBJECT_MISMATCH", "The private run artifact failed its integrity check.", true);
  }
  return Snapshot.parse(JSON.parse(payload));
}

export async function deleteRun(env: AuthEnvironment, ownerId: string, runId: string): Promise<{ objectDeleted: boolean }> {
  assertStorage(env);
  const row = await findRun(env, ownerId, runId);
  if (row.status !== "deleted" && row.status !== "deleting") {
    await env.DB.prepare("UPDATE workspace_runs SET status = 'deleting', deletedAt = ?, syncedAt = ? WHERE ownerId = ? AND id = ? AND status IN ('pending', 'ready')")
      .bind(Date.now(), Date.now(), ownerId, runId).run();
  }
  try {
    await env.WORKSPACE_RUNS.delete(row.objectKey);
    await env.DB.prepare("UPDATE workspace_runs SET status = 'deleted', syncedAt = ? WHERE ownerId = ? AND id = ? AND status = 'deleting'")
      .bind(Date.now(), ownerId, runId).run();
    return { objectDeleted: true };
  } catch {
    return { objectDeleted: false };
  }
}

export async function deletePrivateAccount(env: AuthEnvironment, ownerId: string): Promise<{ accountDeleted: boolean; cleanupPending: number; syncsInFlight: number }> {
  assertMetadataStorage(env);
  if (!env.WORKSPACE_RUNS) {
    const remaining = await env.DB.prepare("SELECT id FROM workspace_runs WHERE ownerId = ? AND status != 'deleted'")
      .bind(ownerId).all<{ id: string }>();
    if (remaining.results.length > 0) {
      throw new WorkspaceError(503, "RUN_STORAGE_NOT_CONFIGURED", "Run storage must be available to safely remove existing private run objects before deleting this account.", true);
    }
    await env.DB.prepare('DELETE FROM "user" WHERE id = ?').bind(ownerId).run();
    return { accountDeleted: true, cleanupPending: 0, syncsInFlight: 0 };
  }
  const now = Date.now();
  await env.DB.prepare(`INSERT INTO workspace_account_state (ownerId, status, updatedAt) VALUES (?, 'deleting', ?)
    ON CONFLICT(ownerId) DO UPDATE SET status = 'deleting', updatedAt = excluded.updatedAt`).bind(ownerId, now).run();
  await env.DB.prepare(`UPDATE workspace_runs SET status = 'deleting', deletedAt = COALESCE(deletedAt, ?), syncedAt = ?
    WHERE ownerId = ? AND status != 'deleted'`).bind(now, now, ownerId).run();
  await env.DB.prepare("DELETE FROM workspace_sync_leases WHERE ownerId = ? AND expiresAt <= ?").bind(ownerId, now).run();
  const leases = await env.DB.prepare("SELECT leaseId, expiresAt FROM workspace_sync_leases WHERE ownerId = ? AND expiresAt > ?")
    .bind(ownerId, now).all<{ leaseId: string; expiresAt: number }>();
  if (leases.results.length > 0) {
    const remaining = await env.DB.prepare("SELECT id FROM workspace_runs WHERE ownerId = ? AND status != 'deleted'")
      .bind(ownerId).all<{ id: string }>();
    return { accountDeleted: false, cleanupPending: remaining.results.length, syncsInFlight: leases.results.length };
  }
  const objects = await env.DB.prepare("SELECT id, objectKey FROM workspace_runs WHERE ownerId = ? AND status != 'deleted'")
    .bind(ownerId).all<{ id: string; objectKey: string }>();
  let cleanupPending = 0;
  for (const run of objects.results) {
    try {
      await env.WORKSPACE_RUNS.delete(run.objectKey);
      await env.DB.prepare("UPDATE workspace_runs SET status = 'deleted', syncedAt = ? WHERE ownerId = ? AND id = ?")
        .bind(Date.now(), ownerId, run.id).run();
    } catch {
      cleanupPending++;
    }
  }
  if (cleanupPending > 0) return { accountDeleted: false, cleanupPending, syncsInFlight: 0 };
  await env.DB.prepare('DELETE FROM "user" WHERE id = ?').bind(ownerId).run();
  return { accountDeleted: true, cleanupPending: 0, syncsInFlight: 0 };
}
