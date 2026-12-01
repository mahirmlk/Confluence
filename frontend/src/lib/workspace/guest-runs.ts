
export const GUEST_RUN_SCHEMA_VERSION = 1;
export const GUEST_RUN_LIMIT = 25;
export const GUEST_DRAFT_LIMIT = 25;
export const GUEST_RUN_BYTES_LIMIT = 2 * 1024 * 1024;
export const GUEST_WORKSPACE_BYTES_LIMIT = 10 * 1024 * 1024;
export const GUEST_SYNC_OUTBOX_BYTES_LIMIT = 32 * 1024;

const DB_NAME = "confluence-guest-workspace";
const STORE_NAME = "runs";
const ANNOTATION_STORE_NAME = "annotations";
const WORKSPACE_STORE_NAME = "workspace";
const PROJECT_STORE_NAME = "projects";
const LINEAGE_STORE_NAME = "lineage";
const DRAFT_STORE_NAME = "drafts";
const SYNC_OUTBOX_STORE_NAME = "sync_outbox";
const DB_VERSION = 7;
export const DEFAULT_GUEST_PROJECT_ID = "default";

export interface GuestClassificationRunConfig {
  family: "classification";
  algorithm: "logistic-regression" | "gaussian-nb" | "decision-tree" | "knn" | "random-forest";
  dataset_name: "blobs";
  hyperparameters: { C?: number; var_smoothing?: number; max_depth?: number; n_neighbors?: number; n_estimators?: number };
  noise: number;
  n_samples: number;
  resolution: number;
  seed: number;
}

export interface GuestRegressionRunConfig {
  family: "regression";
  algorithm: "linear-regression" | "ridge" | "lasso" | "elastic-net" | "svr-linear" | "svr-rbf" | "svr-poly" | "decision-tree-regressor";
  dataset_name: "sine";
  hyperparameters: { alpha?: number; l1_ratio?: number; C?: number; degree?: number; max_depth?: number };
  noise: number;
  n_samples: number;
  resolution: number;
  seed: number;
}

export type GuestRunConfig = GuestClassificationRunConfig | GuestRegressionRunConfig;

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
    class_names?: string[];
  } | null;
}

export interface GuestClassificationRunResult extends GuestRunResultBase {
  contour_lines: number[][][];
}

export interface GuestRegressionRunResult extends GuestRunResultBase {
  uncertainty_grid?: number[][] | null;
}

export type GuestRunResult = GuestClassificationRunResult | GuestRegressionRunResult;

export interface GuestRunProvenance {
  engine: "Pyodide Web Worker";
  pyodide_version: string;
  python_version: string;
  scikit_learn_version: string;
  scikit_image_version: string | null;
  numpy_version: string;
  seed: number;
  ml_core_sha256: string;
}

export interface GuestRunSnapshot {
  schema_version: typeof GUEST_RUN_SCHEMA_VERSION;
  id: string;
  created_at: string;
  title: string;
  config: GuestRunConfig;
  result: GuestRunResult;
  provenance: GuestRunProvenance;
  byte_length: number;
}

export interface GuestRunAnnotation {
  schema_version: 1;
  run_id: string;
  notes: string;
  tags: string[];
  project_id: string;
  updated_at: string;
}

export interface GuestProject {
  schema_version: 1;
  id: string;
  name: string;
  created_at: string;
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
  schema_version: 1;
  id: string;
  project_id: string;
  parent_run_id: string;
  title: string;
  config: GuestRunConfig;
  created_at: string;
  updated_at: string;
}

export interface CreateGuestRunInput {
  title?: string;
  config: GuestRunConfig;
  result: GuestRunResult;
  provenance: GuestRunProvenance;
}

export interface GuestRunAnnotationInput {
  notes: string;
  tags: string[];
  project_id?: string;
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
  const supportedConfig = config.family === "classification"
    ? config.dataset_name === "blobs" && (["logistic-regression", "gaussian-nb", "decision-tree", "knn", "random-forest"] as const).includes(config.algorithm)
    : config.dataset_name === "sine" && (["linear-regression", "ridge", "lasso", "elastic-net", "svr-linear", "svr-rbf", "svr-poly", "decision-tree-regressor"] as const).includes(config.algorithm);
  if (!supportedConfig) {
    throw new Error("Only supported local blobs classification and sine regression previews can be saved in this workspace version.");
  }
  const h = config.hyperparameters as {
    C?: number; alpha?: number; l1_ratio?: number; degree?: number; max_depth?: number;
    n_neighbors?: number; n_estimators?: number; var_smoothing?: number;
  };
  const allowedHyperparameters = config.family === "classification"
    ? config.algorithm === "logistic-regression" ? ["C"]
      : config.algorithm === "gaussian-nb" ? ["var_smoothing"]
        : config.algorithm === "decision-tree" ? ["max_depth"]
          : config.algorithm === "knn" ? ["n_neighbors"]
            : ["n_estimators"]
    : config.algorithm === "ridge" || config.algorithm === "lasso" ? ["alpha"]
      : config.algorithm === "elastic-net" ? ["alpha", "l1_ratio"]
        : config.algorithm === "svr-poly" ? ["C", "degree"]
          : ["svr-linear", "svr-rbf"].includes(config.algorithm) ? ["C"]
            : config.algorithm === "decision-tree-regressor" ? ["max_depth"] : [];
  const hasUnexpectedHyperparameters = Object.keys(h).some((name) => !allowedHyperparameters.includes(name));
  const invalidClassificationParameters = config.family === "classification" && (
    (config.algorithm === "logistic-regression" && (!Number.isFinite(h.C) || h.C! <= 0 || h.C! > 10000))
    || (config.algorithm === "gaussian-nb" && (!Number.isFinite(h.var_smoothing) || h.var_smoothing! < 0 || h.var_smoothing! > 1))
    || (config.algorithm === "decision-tree" && (!Number.isInteger(h.max_depth) || h.max_depth! < 1 || h.max_depth! > 20))
    || (config.algorithm === "knn" && (!Number.isInteger(h.n_neighbors) || h.n_neighbors! < 1 || h.n_neighbors! > 30 || h.n_neighbors! >= config.n_samples))
    || (config.algorithm === "random-forest" && (!Number.isInteger(h.n_estimators) || h.n_estimators! < 1 || h.n_estimators! > 100))
  );
  const invalidRegressionParameters = config.family === "regression" && (
    (["ridge", "lasso", "elastic-net"].includes(config.algorithm) && (!Number.isFinite(h.alpha) || h.alpha! < (config.algorithm === "ridge" ? Number.EPSILON : 0.01) || h.alpha! > 100))
    || (config.algorithm === "elastic-net" && (!Number.isFinite(h.l1_ratio) || h.l1_ratio! < 0 || h.l1_ratio! > 1))
    || (["svr-linear", "svr-rbf", "svr-poly"].includes(config.algorithm) && (!Number.isFinite(h.C) || h.C! < 0.01 || h.C! > 100))
    || (config.algorithm === "svr-poly" && (!Number.isInteger(h.degree) || h.degree! < 2 || h.degree! > 5))
    || (config.algorithm === "decision-tree-regressor" && (!Number.isInteger(h.max_depth) || h.max_depth! < 1 || h.max_depth! > 20))
    || (["svr-linear", "svr-rbf", "svr-poly"].includes(config.algorithm) && config.n_samples * config.resolution * config.resolution * 2 > 15_000_000)
  );
  if (hasUnexpectedHyperparameters || invalidClassificationParameters || invalidRegressionParameters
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
    schema_version: 1,
    id: crypto.randomUUID(),
    project_id: projectId,
    parent_run_id: parentRunId,
    title: title.trim(),
    config,
    created_at: now,
    updated_at: now,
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
  request: { hyperparameters: Record<string, unknown>; noise: number; n_samples: number; resolution: number };
}

export interface GuestRunComparison {
  compatible: boolean;
  reason?: string;
  changed_parameters: { name: string; baseline: unknown; candidate: unknown }[];
  mean_absolute_grid_change: number | null;
  grid_change_label: "probability-grid" | "prediction-grid";
}

function isFiniteGrid(grid: unknown): grid is number[][] {
  return Array.isArray(grid)
    && grid.length >= 2
    && grid.length <= 120
    && grid.every((row) => Array.isArray(row)
      && row.length === grid.length
      && row.every((value) => typeof value === "number" && Number.isFinite(value)));
}

function estimateBytes(value: unknown): number {
  return new Blob([JSON.stringify(value)]).size;
}

export function estimateGuestWorkspaceBytes(
  runs: GuestRunSnapshot[],
  annotations: GuestRunAnnotation[],
  lineage: GuestRunLineage[],
  drafts: GuestRunDraft[] = [],
): number {
  return runs.reduce((sum, run) => sum + (run.byte_length || estimateBytes(run)), 0)
    + annotations.reduce((sum, annotation) => sum + estimateBytes(annotation), 0)
    + lineage.reduce((sum, link) => sum + estimateBytes(link), 0)
    + drafts.reduce((sum, draft) => sum + estimateBytes(draft), 0);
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
  return Boolean(config
    && evidence
    && evidence.algorithm === config.algorithm
    && evidence.dataset === `synthetic ${config.dataset_name}`
    && canonicalRecord(evidence.request.hyperparameters) === canonicalRecord(config.hyperparameters)
    && evidence.request.noise === config.noise
    && evidence.request.n_samples === config.n_samples
    && evidence.request.resolution === config.resolution);
}

export function createGuestRunSnapshot(input: CreateGuestRunInput): GuestRunSnapshot {
  validateGuestRunConfig(input.config);
  if (!isFiniteGrid(input.result?.grid)) {
    throw new Error("This result has an unsupported grid shape.");
  }
  const resultMatchesFamily = ("contour_lines" in input.result) === (input.config.family === "classification");
  const validOutputRange = input.config.family === "regression"
    ? input.result.grid.every((row) => row.every(Number.isFinite))
      && input.result.points.y.every(Number.isFinite)
      && (!("uncertainty_grid" in input.result) || input.result.uncertainty_grid == null || isFiniteGrid(input.result.uncertainty_grid))
    : input.result.grid.every((row) => row.every((value) => value >= 0 && value <= 1))
      && input.result.points.y.every((value) => value === 0 || value === 1);
  if (input.result.algorithm !== input.config.algorithm
    || !resultMatchesFamily
    || !validOutputRange) {
    throw new Error("The result and saved configuration do not match the validated local preview contract.");
  }
  if (input.result.grid.length !== input.config.resolution) {
    throw new Error("This run is outside the guest workspace preview limits or its grid does not match the saved configuration.");
  }
  if (input.result.points.X.length !== input.config.n_samples
    || input.result.points.y.length !== input.result.points.X.length
    || input.result.points.X.some((point) => point.length !== 2 || point.some((value) => !Number.isFinite(value)))
    || (input.config.family === "classification" && input.result.points.y.some((value) => value !== 0 && value !== 1))) {
    throw new Error("The saved sample rows do not match the guest workspace configuration.");
  }
  if (![input.result.grid_bounds.x_min, input.result.grid_bounds.x_max, input.result.grid_bounds.y_min, input.result.grid_bounds.y_max].every(Number.isFinite)
    || input.result.grid_bounds.x_min >= input.result.grid_bounds.x_max
    || input.result.grid_bounds.y_min >= input.result.grid_bounds.y_max) {
    throw new Error("The saved plot bounds are invalid.");
  }
  if (input.provenance.engine !== "Pyodide Web Worker"
    || input.provenance.seed !== input.config.seed
    || !input.provenance.pyodide_version
    || !input.provenance.python_version
    || !input.provenance.scikit_learn_version
    || !input.provenance.numpy_version
    || !/^[a-f0-9]{64}$/i.test(input.provenance.ml_core_sha256)) {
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
    byte_length: 0,
  } satisfies GuestRunSnapshot;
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
    || (projectId !== DEFAULT_GUEST_PROJECT_ID && !/^[0-9a-f-]{36}$/i.test(projectId))) {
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
    updated_at: new Date().toISOString(),
  };
}

function validateSavedRunForExport(run: GuestRunSnapshot): void {
  if (run.schema_version !== GUEST_RUN_SCHEMA_VERSION
    || !/^[0-9a-f-]{36}$/i.test(run.id)
    || !Number.isFinite(Date.parse(run.created_at))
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
  });
}

export function guestRunRowsCsv(run: GuestRunSnapshot): string {
  validateSavedRunForExport(run);
  return [
    "feature_1,feature_2,target",
    ...run.result.points.X.map((point, index) => `${point[0]},${point[1]},${run.result.points.y[index]}`),
    "",
  ].join("\n");
}

export function guestRunGridCsv(run: GuestRunSnapshot): string {
  validateSavedRunForExport(run);
  const { grid_bounds: bounds, grid } = run.result;
  const resolution = run.config.resolution;
  const xAxis = Array.from({ length: resolution }, (_, index) => bounds.x_min + ((bounds.x_max - bounds.x_min) * index) / (resolution - 1));
  const yAxis = Array.from({ length: resolution }, (_, index) => bounds.y_min + ((bounds.y_max - bounds.y_min) * index) / (resolution - 1));
  const outputName = run.config.family === "classification" ? "probability" : "prediction";
  return [
    `x,y,${outputName}`,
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
  const { config, result } = run;
  // Snapshot validation has already enforced the per-algorithm parameter allowlist.
  const h = config.hyperparameters as Record<string, number>;
  let estimator: string;
  let prediction: string;
  if (config.family === "classification") {
    estimator = config.algorithm === "logistic-regression"
      ? `LogisticRegression(C=${h.C}, max_iter=1000, random_state=42)`
      : config.algorithm === "gaussian-nb" ? `GaussianNB(var_smoothing=${h.var_smoothing})`
        : config.algorithm === "decision-tree" ? `DecisionTreeClassifier(max_depth=${h.max_depth}, random_state=42)`
          : config.algorithm === "knn" ? `KNeighborsClassifier(n_neighbors=${h.n_neighbors})`
            : `RandomForestClassifier(n_estimators=${h.n_estimators}, random_state=42)`;
    prediction = "model.predict_proba(grid_points)[:, 1]";
  } else {
    estimator = config.algorithm === "linear-regression" ? "LinearRegression()"
      : config.algorithm === "ridge" ? `Ridge(alpha=${h.alpha})`
        : config.algorithm === "lasso" ? `Lasso(alpha=${h.alpha}, max_iter=5000)`
          : config.algorithm === "elastic-net" ? `ElasticNet(alpha=${h.alpha}, l1_ratio=${h.l1_ratio}, max_iter=5000)`
            : config.algorithm === "svr-linear" ? `SVR(C=${h.C}, kernel="linear")`
              : config.algorithm === "svr-rbf" ? `SVR(C=${h.C}, kernel="rbf")`
                : config.algorithm === "svr-poly" ? `SVR(C=${h.C}, kernel="poly", degree=${h.degree})`
                  : `DecisionTreeRegressor(max_depth=${h.max_depth}, random_state=42)`;
    prediction = "model.predict(grid_points)";
  }
  const imports = config.family === "classification"
    ? "from sklearn.ensemble import RandomForestClassifier\nfrom sklearn.linear_model import LogisticRegression\nfrom sklearn.naive_bayes import GaussianNB\nfrom sklearn.neighbors import KNeighborsClassifier\nfrom sklearn.tree import DecisionTreeClassifier"
    : "from sklearn.linear_model import ElasticNet, Lasso, LinearRegression, Ridge\nfrom sklearn.svm import SVR\nfrom sklearn.tree import DecisionTreeRegressor";
  return [
    "# Refit and verify one immutable Confluence guest run.",
    "# Install pinned dependencies with: python -m pip install -r confluence-guest-run.requirements.txt",
    "# Features are the exact 2D values used by the browser worker after its recorded preprocessing.",
    `# Run ID: ${run.id} | Saved: ${new Date(run.created_at).toISOString()} | Algorithm: ${config.algorithm} | Family: ${config.family}`,
    `# Dataset: ${config.dataset_name} | Seed: ${config.seed} | Engine: ${run.provenance.engine} | Pyodide: ${run.provenance.pyodide_version} | Python: ${run.provenance.python_version}`,
    `# NumPy: ${run.provenance.numpy_version} | scikit-learn: ${run.provenance.scikit_learn_version} | ml-core SHA-256: ${run.provenance.ml_core_sha256}`,
    "import numpy as np",
    imports,
    "",
    `X = np.asarray(${JSON.stringify(result.points.X)}, dtype=np.float64)`,
    `targets = np.asarray(${JSON.stringify(result.points.y)}, dtype=np.float64)`,
    `resolution = ${config.resolution}`,
    `x_axis = np.linspace(${JSON.stringify(result.grid_bounds.x_min)}, ${JSON.stringify(result.grid_bounds.x_max)}, resolution)`,
    `y_axis = np.linspace(${JSON.stringify(result.grid_bounds.y_min)}, ${JSON.stringify(result.grid_bounds.y_max)}, resolution)`,
    "xx, yy = np.meshgrid(x_axis, y_axis)",
    "grid_points = np.column_stack([xx.ravel(), yy.ravel()])",
    `model = ${estimator}`,
    "model.fit(X, targets)",
    `prediction_grid = ${prediction}.reshape(xx.shape)`,
    `reference_grid = np.asarray(${JSON.stringify(result.grid)}, dtype=np.float64)`,
    "max_absolute_difference = float(np.max(np.abs(prediction_grid - reference_grid)))",
    "print(f\"Maximum absolute prediction-grid difference: {max_absolute_difference:.8g}\")",
    "# Documented cross-runtime tolerance: rtol=1e-5, atol=1e-6.",
    "np.testing.assert_allclose(prediction_grid, reference_grid, rtol=1e-5, atol=1e-6)",
    "print(\"Recomputed grid agrees with the saved run within tolerance.\")",
    "",
  ].join("\n");
}

export function guestRunNotebook(run: GuestRunSnapshot): string {
  const source = guestRunPythonSource(run);
  const dependencies = guestRunRequirements(run).trim().replaceAll("\n", ", ");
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
    "This notebook fits the saved estimator to the exact transformed feature values retained by the browser, recreates the original prediction grid, and checks it against the saved grid. The comparison uses rtol=1e-5 and atol=1e-6 to allow small cross-runtime floating-point differences. This verifies the saved computation; it is not a quality metric or held-out evaluation.",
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
    request.onupgradeneeded = () => {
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
    };
    request.onsuccess = () => {
      request.result.onversionchange = () => request.result.close();
      resolve(request.result);
    };
    request.onerror = () => reject(request.error ?? new Error("Could not open local guest storage."));
    request.onblocked = () => reject(new Error("Guest storage is open in another tab. Close older Confluence tabs and retry."));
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
    request.onerror = () => reject(request.error ?? new Error("Could not read guest run lineage."));
    tx.oncomplete = () => db.close();
    tx.onerror = () => reject(tx.error ?? new Error("Could not read guest run lineage."));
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
    request.onerror = () => reject(request.error ?? new Error("Could not read the local sync outbox."));
    tx.oncomplete = () => db.close();
    tx.onerror = () => reject(tx.error ?? new Error("Could not read the local sync outbox."));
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
    tx.onabort = () => { db.close(); reject(failure ?? tx.error ?? new Error("Could not queue the explicit workspace sync.")); };
    tx.onerror = () => { db.close(); reject(failure ?? tx.error ?? new Error("Could not queue the explicit workspace sync.")); };
  });
}

export async function removeGuestSyncOutbox(projectId: string): Promise<void> {
  const db = await openDatabase();
  return new Promise((resolve, reject) => {
    const tx = db.transaction(SYNC_OUTBOX_STORE_NAME, "readwrite");
    tx.objectStore(SYNC_OUTBOX_STORE_NAME).delete(projectId);
    tx.oncomplete = () => { db.close(); resolve(); };
    tx.onabort = () => { db.close(); reject(tx.error ?? new Error("Could not clear the local sync outbox entry.")); };
    tx.onerror = () => { db.close(); reject(tx.error ?? new Error("Could not clear the local sync outbox entry.")); };
  });
}

export async function clearGuestSyncOutbox(): Promise<void> {
  const db = await openDatabase();
  return new Promise((resolve, reject) => {
    const tx = db.transaction(SYNC_OUTBOX_STORE_NAME, "readwrite");
    tx.objectStore(SYNC_OUTBOX_STORE_NAME).clear();
    tx.oncomplete = () => { db.close(); resolve(); };
    tx.onabort = () => { db.close(); reject(tx.error ?? new Error("Could not clear pending local sync intents.")); };
    tx.onerror = () => { db.close(); reject(tx.error ?? new Error("Could not clear pending local sync intents.")); };
  });
}

export async function listGuestRunDrafts(): Promise<GuestRunDraft[]> {
  const db = await openDatabase();
  return new Promise((resolve, reject) => {
    const tx = db.transaction([DRAFT_STORE_NAME, STORE_NAME, ANNOTATION_STORE_NAME], "readonly");
    const request = tx.objectStore(DRAFT_STORE_NAME).getAll();
    const runsRequest = tx.objectStore(STORE_NAME).getAll();
    const annotationsRequest = tx.objectStore(ANNOTATION_STORE_NAME).getAll();
    let storedDrafts: GuestRunDraft[] | null = null;
    let storedRuns: GuestRunSnapshot[] | null = null;
    let storedAnnotations: GuestRunAnnotation[] | null = null;
    const resolveIfReady = () => {
      if (storedDrafts === null || storedRuns === null || storedAnnotations === null) return;
      const runIds = new Set(storedRuns.map((run) => run.id));
      const projectByRun = new Map(storedAnnotations.map((annotation) => [annotation.run_id, annotation.project_id ?? DEFAULT_GUEST_PROJECT_ID]));
      const valid: GuestRunDraft[] = [];
      for (const saved of storedDrafts) {
        if (!saved || typeof saved !== "object" || saved.schema_version !== 1
          || !/^[0-9a-f-]{36}$/i.test(saved.id)
          || (saved.project_id !== DEFAULT_GUEST_PROJECT_ID && !/^[0-9a-f-]{36}$/i.test(saved.project_id))
          || !/^[0-9a-f-]{36}$/i.test(saved.parent_run_id)
          || typeof saved.title !== "string" || !saved.title.trim() || saved.title.length > 80
          || !Number.isFinite(Date.parse(saved.created_at)) || !Number.isFinite(Date.parse(saved.updated_at))
          || !runIds.has(saved.parent_run_id)
          || (projectByRun.get(saved.parent_run_id) ?? DEFAULT_GUEST_PROJECT_ID) !== saved.project_id) continue;
        try {
          validateGuestRunConfig(saved.config);
          valid.push(saved);
        } catch {
          // Treat malformed same-origin draft data as untrusted and omit it from the editor.
        }
      }
      resolve(valid.sort((left, right) => right.updated_at.localeCompare(left.updated_at)));
    };
    request.onsuccess = () => { storedDrafts = request.result as GuestRunDraft[]; resolveIfReady(); };
    runsRequest.onsuccess = () => { storedRuns = runsRequest.result as GuestRunSnapshot[]; resolveIfReady(); };
    annotationsRequest.onsuccess = () => { storedAnnotations = annotationsRequest.result as GuestRunAnnotation[]; resolveIfReady(); };
    request.onerror = () => reject(request.error ?? new Error("Could not read guest drafts."));
    runsRequest.onerror = () => reject(runsRequest.error ?? new Error("Could not verify draft parent runs."));
    annotationsRequest.onerror = () => reject(annotationsRequest.error ?? new Error("Could not verify draft project metadata."));
    tx.oncomplete = () => db.close();
    tx.onerror = () => reject(tx.error ?? new Error("Could not read guest drafts."));
    tx.onabort = () => reject(tx.error ?? new Error("Could not read guest drafts."));
  });
}

export async function saveGuestRunDraft(draft: GuestRunDraft): Promise<GuestRunDraft> {
  validateGuestRunConfig(draft.config);
  if (draft.schema_version !== 1 || !/^[0-9a-f-]{36}$/i.test(draft.id)
    || (draft.project_id !== DEFAULT_GUEST_PROJECT_ID && !/^[0-9a-f-]{36}$/i.test(draft.project_id))
    || !/^[0-9a-f-]{36}$/i.test(draft.parent_run_id)
    || typeof draft.title !== "string" || !draft.title.trim() || draft.title.trim().length > 80
    || /[\u0000-\u001F\u007F]/.test(draft.title)
    || !Number.isFinite(Date.parse(draft.created_at))) {
    throw new Error("This local draft is malformed or outside the supported workspace contract.");
  }
  const db = await openDatabase();
  return new Promise((resolve, reject) => {
    const tx = db.transaction([DRAFT_STORE_NAME, STORE_NAME, ANNOTATION_STORE_NAME, PROJECT_STORE_NAME, LINEAGE_STORE_NAME], "readwrite");
    const draftsStore = tx.objectStore(DRAFT_STORE_NAME);
    const savedDraftLookup = draftsStore.get(draft.id);
    const allDraftsLookup = draftsStore.getAll();
    const runsStore = tx.objectStore(STORE_NAME);
    const parentLookup = runsStore.get(draft.parent_run_id);
    const parentAnnotationLookup = tx.objectStore(ANNOTATION_STORE_NAME).get(draft.parent_run_id);
    const allRunsLookup = runsStore.getAll();
    const allAnnotationsLookup = tx.objectStore(ANNOTATION_STORE_NAME).getAll();
    const allLineageLookup = tx.objectStore(LINEAGE_STORE_NAME).getAll();
    const projectLookup = draft.project_id === DEFAULT_GUEST_PROJECT_ID ? null : tx.objectStore(PROJECT_STORE_NAME).get(draft.project_id);
    const now = new Date().toISOString();
    let savedDraft: GuestRunDraft | undefined;
    let savedDraftReady = false;
    let existingDrafts: GuestRunDraft[] | null = null;
    let existingRuns: GuestRunSnapshot[] | null = null;
    let existingAnnotations: GuestRunAnnotation[] | null = null;
    let existingLineage: GuestRunLineage[] | null = null;
    let parentExists: boolean | null = null;
    let parentProjectId = DEFAULT_GUEST_PROJECT_ID;
    let projectExists: boolean | null = draft.project_id === DEFAULT_GUEST_PROJECT_ID;
    let failure: Error | null = null;
    let committed = false;
    const commitIfReady = () => {
      if (!savedDraftReady || committed || existingDrafts === null || existingRuns === null || existingAnnotations === null
        || existingLineage === null || parentExists === null || projectExists === null) return;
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
    if (projectLookup) {
      projectLookup.onsuccess = () => { projectExists = Boolean(projectLookup.result); commitIfReady(); };
      projectLookup.onerror = () => { failure = projectLookup.error ?? new Error("Could not verify the guest project."); tx.abort(); };
    }
    tx.oncomplete = () => { db.close(); resolve(savedDraft!); };
    tx.onabort = () => { db.close(); reject(failure ?? tx.error ?? new Error("Could not save the guest draft.")); };
    tx.onerror = () => { db.close(); reject(failure ?? tx.error ?? new Error("Could not save the guest draft.")); };
  });
}

export async function deleteGuestRunDraft(draftId: string): Promise<void> {
  if (!/^[0-9a-f-]{36}$/i.test(draftId)) throw new Error("Select a valid local draft to delete.");
  const db = await openDatabase();
  return new Promise((resolve, reject) => {
    const tx = db.transaction(DRAFT_STORE_NAME, "readwrite");
    tx.objectStore(DRAFT_STORE_NAME).delete(draftId);
    tx.oncomplete = () => { db.close(); resolve(); };
    tx.onabort = () => { db.close(); reject(tx.error ?? new Error("Could not delete the guest draft.")); };
    tx.onerror = () => { db.close(); reject(tx.error ?? new Error("Could not delete the guest draft.")); };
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
      resolve([{ schema_version: 1 as const, id: DEFAULT_GUEST_PROJECT_ID, name: "My experiments", created_at: "1970-01-01T00:00:00.000Z" }, ...projects]
        .sort((left, right) => left.id === DEFAULT_GUEST_PROJECT_ID ? -1 : right.id === DEFAULT_GUEST_PROJECT_ID ? 1 : left.name.localeCompare(right.name)));
    };
    request.onerror = () => reject(request.error ?? new Error("Could not read guest projects."));
    tx.oncomplete = () => db.close();
    tx.onerror = () => reject(tx.error ?? new Error("Could not read guest projects."));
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
    tx.onabort = () => { db.close(); reject(failure ?? tx.error ?? new Error("Could not save the guest project.")); };
    tx.onerror = () => { db.close(); reject(failure ?? tx.error ?? new Error("Could not save the guest project.")); };
  });
}

export async function deleteGuestProject(projectId: string): Promise<void> {
  if (projectId === DEFAULT_GUEST_PROJECT_ID || !/^[0-9a-f-]{36}$/i.test(projectId)) {
    throw new Error("The default project cannot be deleted.");
  }
  const db = await openDatabase();
  return new Promise((resolve, reject) => {
    const tx = db.transaction([PROJECT_STORE_NAME, ANNOTATION_STORE_NAME, WORKSPACE_STORE_NAME, DRAFT_STORE_NAME], "readwrite");
    const projects = tx.objectStore(PROJECT_STORE_NAME);
    const projectRequest = projects.get(projectId);
    const annotationsRequest = tx.objectStore(ANNOTATION_STORE_NAME).getAll();
    const draftsRequest = tx.objectStore(DRAFT_STORE_NAME).getAll();
    let projectExists = false;
    let projectReady = false;
    let annotations: GuestRunAnnotation[] | null = null;
    let drafts: GuestRunDraft[] | null = null;
    let failure: Error | null = null;
    const deleteIfReady = () => {
      if (!projectReady || annotations === null || drafts === null) return;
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
      projects.delete(projectId);
      tx.objectStore(WORKSPACE_STORE_NAME).delete(`baseline:${projectId}`);
    };
    projectRequest.onsuccess = () => { projectExists = Boolean(projectRequest.result); projectReady = true; deleteIfReady(); };
    projectRequest.onerror = () => { failure = projectRequest.error ?? new Error("Could not find the guest project."); tx.abort(); };
    annotationsRequest.onsuccess = () => { annotations = annotationsRequest.result as GuestRunAnnotation[]; deleteIfReady(); };
    annotationsRequest.onerror = () => { failure = annotationsRequest.error ?? new Error("Could not inspect guest project runs."); tx.abort(); };
    draftsRequest.onsuccess = () => { drafts = draftsRequest.result as GuestRunDraft[]; deleteIfReady(); };
    draftsRequest.onerror = () => { failure = draftsRequest.error ?? new Error("Could not inspect guest project drafts."); tx.abort(); };
    tx.oncomplete = () => { db.close(); resolve(); };
    tx.onabort = () => { db.close(); reject(failure ?? tx.error ?? new Error("Could not delete the guest project.")); };
    tx.onerror = () => { db.close(); reject(failure ?? tx.error ?? new Error("Could not delete the guest project.")); };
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
      runRequest.onerror = () => reject(runRequest.error ?? new Error("Could not verify the saved baseline run."));
      annotationRequest.onsuccess = () => {
        const annotation = annotationRequest.result as GuestRunAnnotation | undefined;
        runProjectId = annotation?.project_id ?? DEFAULT_GUEST_PROJECT_ID;
        annotationReady = true;
        complete();
      };
      annotationRequest.onerror = () => reject(annotationRequest.error ?? new Error("Could not verify the baseline project."));
    };
    settingsRequest.onsuccess = () => {
      const saved = settingsRequest.result as GuestWorkspaceSettings | undefined;
      if (saved || projectId !== DEFAULT_GUEST_PROJECT_ID) {
        verifyBaseline(saved);
        return;
      }
      const legacyRequest = settingsStore.get("workspace");
      legacyRequest.onsuccess = () => verifyBaseline(legacyRequest.result as GuestWorkspaceSettings | undefined);
      legacyRequest.onerror = () => reject(legacyRequest.error ?? new Error("Could not read the saved guest baseline."));
    };
    settingsRequest.onerror = () => reject(settingsRequest.error ?? new Error("Could not read the saved guest baseline."));
    tx.oncomplete = () => { db.close(); resolve(exists ? baselineId : null); };
    tx.onerror = () => { db.close(); reject(tx.error ?? new Error("Could not read the saved guest baseline.")); };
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
    tx.onabort = () => { db.close(); reject(failure ?? tx.error ?? new Error("Could not save the guest baseline.")); };
    tx.onerror = () => { db.close(); reject(failure ?? tx.error ?? new Error("Could not save the guest baseline.")); };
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
          const withProject = createGuestRunAnnotation(saved.run_id, { notes: saved.notes, tags: saved.tags, project_id: saved.project_id ?? DEFAULT_GUEST_PROJECT_ID });
          valid.push([saved.run_id, { ...withProject, updated_at: saved.updated_at }]);
        } catch {
          // Treat malformed same-origin storage as untrusted local input and omit it from the editor.
        }
      }
      resolve(Object.fromEntries(valid));
    };
    request.onerror = () => reject(request.error ?? new Error("Could not read guest run notes and tags."));
    tx.oncomplete = () => db.close();
    tx.onerror = () => reject(tx.error ?? new Error("Could not read guest run notes and tags."));
  });
}

export async function saveGuestRunAnnotation(runId: string, input: GuestRunAnnotationInput): Promise<GuestRunAnnotation> {
  const annotation = createGuestRunAnnotation(runId, input);
  const db = await openDatabase();
  return new Promise((resolve, reject) => {
    const tx = db.transaction([STORE_NAME, ANNOTATION_STORE_NAME, LINEAGE_STORE_NAME, DRAFT_STORE_NAME], "readwrite");
    const runs = tx.objectStore(STORE_NAME);
    const lookup = runs.get(runId);
    let failure: Error | null = null;
    let existingRuns: GuestRunSnapshot[] | null = null;
    let existingAnnotations: GuestRunAnnotation[] | null = null;
    let foundRun = false;
    const annotations = tx.objectStore(ANNOTATION_STORE_NAME);
    const allRunsRequest = runs.getAll();
    const allAnnotationsRequest = annotations.getAll();
    const allLineageRequest = tx.objectStore(LINEAGE_STORE_NAME).getAll();
    const allDraftsRequest = tx.objectStore(DRAFT_STORE_NAME).getAll();
    let existingLineage: GuestRunLineage[] | null = null;
    let existingDrafts: GuestRunDraft[] | null = null;
    const commitIfReady = () => {
      if (!foundRun || existingRuns === null || existingAnnotations === null || existingLineage === null || existingDrafts === null) return;
      const usedBytes = estimateGuestWorkspaceBytes(
        existingRuns,
        existingAnnotations.filter((item) => item.run_id !== runId),
        existingLineage,
        existingDrafts,
      );
      if (usedBytes + estimateBytes(annotation) > GUEST_WORKSPACE_BYTES_LIMIT) {
        failure = new Error("Guest history reached its 10 MB storage budget. Export a run or clear local history before saving notes.");
        tx.abort();
        return;
      }
      annotations.put(annotation);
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
    tx.oncomplete = () => { db.close(); resolve(annotation); };
    tx.onabort = () => { db.close(); reject(failure ?? tx.error ?? new Error("Could not save guest run notes.")); };
    tx.onerror = () => { db.close(); reject(failure ?? tx.error ?? new Error("Could not save guest run notes.")); };
  });
}

export async function setGuestRunProject(runId: string, projectId: string): Promise<GuestRunAnnotation> {
  if (!/^[0-9a-f-]{36}$/i.test(runId)
    || (projectId !== DEFAULT_GUEST_PROJECT_ID && !/^[0-9a-f-]{36}$/i.test(projectId))) {
    throw new Error("Select a valid saved run and guest project.");
  }
  const db = await openDatabase();
  return new Promise((resolve, reject) => {
    const tx = db.transaction([STORE_NAME, ANNOTATION_STORE_NAME, PROJECT_STORE_NAME, LINEAGE_STORE_NAME, DRAFT_STORE_NAME], "readwrite");
    const runs = tx.objectStore(STORE_NAME);
    const annotations = tx.objectStore(ANNOTATION_STORE_NAME);
    const runRequest = runs.get(runId);
    const annotationRequest = annotations.get(runId);
    const allRunsRequest = runs.getAll();
    const allAnnotationsRequest = annotations.getAll();
    const allLineageRequest = tx.objectStore(LINEAGE_STORE_NAME).getAll();
    const allDraftsRequest = tx.objectStore(DRAFT_STORE_NAME).getAll();
    const projectRequest = projectId === DEFAULT_GUEST_PROJECT_ID ? null : tx.objectStore(PROJECT_STORE_NAME).get(projectId);
    let runExists = false;
    let runReady = false;
    let annotation: GuestRunAnnotation | undefined;
    let annotationReady = false;
    let existingRuns: GuestRunSnapshot[] | null = null;
    let existingAnnotations: GuestRunAnnotation[] | null = null;
    let existingLineage: GuestRunLineage[] | null = null;
    let existingDrafts: GuestRunDraft[] | null = null;
    let projectExists = projectId === DEFAULT_GUEST_PROJECT_ID;
    let projectReady = projectId === DEFAULT_GUEST_PROJECT_ID;
    let failure: Error | null = null;
    const commitIfReady = () => {
      if (!runReady || !annotationReady || !projectReady || existingRuns === null || existingAnnotations === null || existingLineage === null || existingDrafts === null) return;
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
    if (projectRequest) {
      projectRequest.onsuccess = () => { projectExists = Boolean(projectRequest.result); projectReady = true; commitIfReady(); };
      projectRequest.onerror = () => { failure = projectRequest.error ?? new Error("Could not verify guest project."); tx.abort(); };
    }
    tx.oncomplete = () => { db.close(); resolve(annotation!); };
    tx.onabort = () => { db.close(); reject(failure ?? tx.error ?? new Error("Could not move the saved run.")); };
    tx.onerror = () => { db.close(); reject(failure ?? tx.error ?? new Error("Could not move the saved run.")); };
  });
}

export async function listGuestRuns(): Promise<GuestRunSnapshot[]> {
  const db = await openDatabase();
  return new Promise((resolve, reject) => {
    const tx = db.transaction(STORE_NAME, "readonly");
    const request = tx.objectStore(STORE_NAME).getAll();
    request.onsuccess = () => resolve((request.result as GuestRunSnapshot[])
      .filter((run) => run.schema_version === GUEST_RUN_SCHEMA_VERSION)
      .sort((a, b) => b.created_at.localeCompare(a.created_at)));
    request.onerror = () => reject(request.error ?? new Error("Could not read guest run history."));
    tx.oncomplete = () => db.close();
    tx.onerror = () => reject(tx.error ?? new Error("Could not read guest run history."));
  });
}

export async function saveGuestRun(input: CreateGuestRunInput, projectId = DEFAULT_GUEST_PROJECT_ID, parentRunId: string | null = null, replacingDraftId: string | null = null): Promise<GuestRunSnapshot> {
  if (projectId !== DEFAULT_GUEST_PROJECT_ID && !/^[0-9a-f-]{36}$/i.test(projectId)) throw new Error("Select a valid guest project before saving this run.");
  const snapshot = createGuestRunSnapshot(input);
  const initialAnnotation = createGuestRunAnnotation(snapshot.id, { notes: "", tags: [], project_id: projectId });
  const lineage = createGuestRunLineage(snapshot.id, parentRunId);
  const db = await openDatabase();
  return new Promise((resolve, reject) => {
    const tx = db.transaction([STORE_NAME, ANNOTATION_STORE_NAME, PROJECT_STORE_NAME, LINEAGE_STORE_NAME, DRAFT_STORE_NAME], "readwrite");
    const store = tx.objectStore(STORE_NAME);
    const getAll = store.getAll();
    const getAnnotations = tx.objectStore(ANNOTATION_STORE_NAME).getAll();
    const lineageStore = tx.objectStore(LINEAGE_STORE_NAME);
    const getLineage = lineageStore.getAll();
    const draftsStore = tx.objectStore(DRAFT_STORE_NAME);
    const getDrafts = draftsStore.getAll();
    const getProject = projectId === DEFAULT_GUEST_PROJECT_ID ? null : tx.objectStore(PROJECT_STORE_NAME).get(projectId);
    const parentLookup = parentRunId ? store.get(parentRunId) : null;
    const parentAnnotationLookup = parentRunId ? tx.objectStore(ANNOTATION_STORE_NAME).get(parentRunId) : null;
    let existingRuns: GuestRunSnapshot[] | null = null;
    let existingAnnotations: GuestRunAnnotation[] | null = null;
    let existingLineage: GuestRunLineage[] | null = null;
    let existingDrafts: GuestRunDraft[] | null = null;
    let projectExists: boolean | null = projectId === DEFAULT_GUEST_PROJECT_ID;
    let parentExists: boolean | null = parentRunId === null;
    let parentProjectId = DEFAULT_GUEST_PROJECT_ID;
    let failure: Error | null = null;
    const addIfReady = () => {
      if (existingRuns === null || existingAnnotations === null || existingLineage === null || existingDrafts === null || projectExists === null || parentExists === null) return;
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
      const replacingDraft = replacingDraftId ? existingDrafts.find((draft) => draft.id === replacingDraftId) : undefined;
      if (replacingDraftId && (!replacingDraft || replacingDraft.parent_run_id !== parentRunId || replacingDraft.project_id !== projectId)) {
        failure = new Error("The selected draft no longer matches this project and parent. Refresh before saving.");
        tx.abort();
        return;
      }
      const usedBytes = estimateGuestWorkspaceBytes(existingRuns, existingAnnotations, existingLineage,
        existingDrafts.filter((draft) => draft.id !== replacingDraftId));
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
    tx.oncomplete = () => { db.close(); resolve(snapshot); };
    tx.onabort = () => {
      db.close();
      reject(failure ?? tx.error ?? new Error("Could not save this guest run."));
    };
    tx.onerror = () => {
      db.close();
      reject(failure ?? tx.error ?? new Error("Could not save this guest run."));
    };
  });
}

/** Import an explicitly downloaded cloud snapshot without recomputing or changing its immutable run ID. */
export async function importGuestRunSnapshot(run: GuestRunSnapshot, parentRunId: string | null = null, project?: GuestProject): Promise<void> {
  validateSavedRunForExport(run);
  const destination = project ?? { schema_version: 1 as const, id: DEFAULT_GUEST_PROJECT_ID, name: "My experiments", created_at: "1970-01-01T00:00:00.000Z" };
  if (destination.schema_version !== 1 || (destination.id !== DEFAULT_GUEST_PROJECT_ID && !/^[0-9a-f-]{36}$/i.test(destination.id))
    || !destination.name.trim() || destination.name.length > 60 || !Number.isFinite(Date.parse(destination.created_at))) {
    throw new Error("The downloaded cloud project does not match the local project contract.");
  }
  if (parentRunId !== null && (!/^[0-9a-f-]{36}$/i.test(parentRunId) || parentRunId === run.id)) {
    throw new Error("The downloaded run has invalid lineage metadata.");
  }
  const snapshotBytes = estimateBytes(run);
  if (snapshotBytes > GUEST_RUN_BYTES_LIMIT) throw new Error("This downloaded run exceeds the local 2 MB per-run limit.");
  const annotation = createGuestRunAnnotation(run.id, { notes: "", tags: [], project_id: destination.id });
  const lineage = createGuestRunLineage(run.id, parentRunId);
  const db = await openDatabase();
  return new Promise((resolve, reject) => {
    const tx = db.transaction([STORE_NAME, ANNOTATION_STORE_NAME, LINEAGE_STORE_NAME, DRAFT_STORE_NAME, PROJECT_STORE_NAME], "readwrite");
    const runs = tx.objectStore(STORE_NAME);
    const existing = runs.get(run.id);
    const allRuns = runs.getAll();
    const allAnnotations = tx.objectStore(ANNOTATION_STORE_NAME).getAll();
    const allLineage = tx.objectStore(LINEAGE_STORE_NAME).getAll();
    const allDrafts = tx.objectStore(DRAFT_STORE_NAME).getAll();
    const projects = tx.objectStore(PROJECT_STORE_NAME);
    const existingProject = destination.id === DEFAULT_GUEST_PROJECT_ID ? null : projects.get(destination.id);
    const allProjects = projects.getAll();
    let savedRuns: GuestRunSnapshot[] | null = null;
    let savedAnnotations: GuestRunAnnotation[] | null = null;
    let savedLineage: GuestRunLineage[] | null = null;
    let savedDrafts: GuestRunDraft[] | null = null;
    let savedProjects: GuestProject[] | null = null;
    let projectReady = destination.id === DEFAULT_GUEST_PROJECT_ID;
    let projectExists = projectReady;
    let existingRun: GuestRunSnapshot | undefined;
    let failure: Error | null = null;
    let complete = false;
    const commit = () => {
      if (complete || savedRuns === null || savedAnnotations === null || savedLineage === null || savedDrafts === null || savedProjects === null || !projectReady) return;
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
      if (savedRuns.length >= GUEST_RUN_LIMIT) {
        failure = new Error("Guest history is full (25 runs). Export or clear local history before importing.");
        tx.abort();
        return;
      }
      const usedBytes = estimateGuestWorkspaceBytes(savedRuns, savedAnnotations, savedLineage, savedDrafts);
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
    tx.oncomplete = () => { db.close(); resolve(); };
    tx.onabort = () => { db.close(); reject(failure ?? tx.error ?? new Error("Could not import the cloud run into this browser.")); };
    tx.onerror = () => { db.close(); reject(failure ?? tx.error ?? new Error("Could not import the cloud run into this browser.")); };
  });
}

export async function clearGuestRuns(): Promise<void> {
  const db = await openDatabase();
  return new Promise((resolve, reject) => {
    const tx = db.transaction([STORE_NAME, ANNOTATION_STORE_NAME, WORKSPACE_STORE_NAME, LINEAGE_STORE_NAME, DRAFT_STORE_NAME, SYNC_OUTBOX_STORE_NAME], "readwrite");
    tx.objectStore(STORE_NAME).clear();
    tx.objectStore(ANNOTATION_STORE_NAME).clear();
    tx.objectStore(WORKSPACE_STORE_NAME).clear();
    tx.objectStore(LINEAGE_STORE_NAME).clear();
    tx.objectStore(DRAFT_STORE_NAME).clear();
    tx.objectStore(SYNC_OUTBOX_STORE_NAME).clear();
    tx.oncomplete = () => { db.close(); resolve(); };
    tx.onerror = () => { db.close(); reject(tx.error ?? new Error("Could not clear guest history.")); };
    tx.onabort = () => { db.close(); reject(tx.error ?? new Error("Could not clear guest history.")); };
  });
}

export function compareGuestRuns(baseline: GuestRunSnapshot, candidate: GuestRunSnapshot): GuestRunComparison {
  const fields = ["family", "algorithm", "dataset_name", "noise", "n_samples", "resolution", "seed"] as const;
  const changedParameters: { name: string; baseline: unknown; candidate: unknown }[] = fields.flatMap((name) => baseline.config[name] === candidate.config[name]
    ? [] : [{ name, baseline: baseline.config[name], candidate: candidate.config[name] }]);
  const hyperparameterNames = new Set([...Object.keys(baseline.config.hyperparameters), ...Object.keys(candidate.config.hyperparameters)]);
  for (const name of hyperparameterNames) {
    const before = baseline.config.hyperparameters[name as keyof typeof baseline.config.hyperparameters];
    const after = candidate.config.hyperparameters[name as keyof typeof candidate.config.hyperparameters];
    if (before !== after) changedParameters.push({ name, baseline: before, candidate: after });
  }
  const gridChangeLabel = baseline.config.family === "classification" ? "probability-grid" : "prediction-grid";
  const boundNames: (keyof GuestRunResult["grid_bounds"])[] = ["x_min", "x_max", "y_min", "y_max"];
  const samePlotBounds = boundNames.every((name) => Math.abs(baseline.result.grid_bounds[name] - candidate.result.grid_bounds[name]) <= 1e-12);
  const sameTask = baseline.config.family === candidate.config.family
    && baseline.config.algorithm === candidate.config.algorithm
    && baseline.config.dataset_name === candidate.config.dataset_name
    && baseline.config.noise === candidate.config.noise
    && baseline.config.n_samples === candidate.config.n_samples
    && baseline.config.seed === candidate.config.seed
    && baseline.config.resolution === candidate.config.resolution
    && samePlotBounds
    && baseline.result.grid.length === candidate.result.grid.length
    && baseline.result.grid[0]?.length === candidate.result.grid[0]?.length;
  if (!sameTask) {
    return {
      compatible: false,
      reason: "Grid difference is available only when task, dataset, seed, noise, sample count, resolution and plot bounds match.",
      changed_parameters: changedParameters,
      mean_absolute_grid_change: null,
      grid_change_label: gridChangeLabel,
    };
  }
  const left = baseline.result.grid;
  const right = candidate.result.grid;
  let absoluteTotal = 0;
  let valueCount = 0;
  for (let row = 0; row < left.length; row++) {
    if (left[row].length !== right[row].length) {
      return { compatible: false, reason: "Saved grids have different shapes.", changed_parameters: changedParameters, mean_absolute_grid_change: null, grid_change_label: gridChangeLabel };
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
  };
}
