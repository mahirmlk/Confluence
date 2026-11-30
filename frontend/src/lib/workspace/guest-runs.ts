
export const GUEST_RUN_SCHEMA_VERSION = 1;
export const GUEST_RUN_LIMIT = 25;
export const GUEST_RUN_BYTES_LIMIT = 2 * 1024 * 1024;
export const GUEST_WORKSPACE_BYTES_LIMIT = 10 * 1024 * 1024;

const DB_NAME = "confluence-guest-workspace";
const STORE_NAME = "runs";
const DB_VERSION = 1;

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

export interface CreateGuestRunInput {
  title?: string;
  config: GuestRunConfig;
  result: GuestRunResult;
  provenance: GuestRunProvenance;
}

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

function canonicalRecord(value: object): string {
  return JSON.stringify(Object.fromEntries(Object.entries(value).sort(([left], [right]) => left.localeCompare(right))));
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
  const supportedConfig = input.config.family === "classification"
    ? input.config.dataset_name === "blobs" && (["logistic-regression", "gaussian-nb", "decision-tree", "knn", "random-forest"] as const).includes(input.config.algorithm)
    : input.config.dataset_name === "sine" && (["linear-regression", "ridge", "lasso", "elastic-net", "svr-linear", "svr-rbf", "svr-poly", "decision-tree-regressor"] as const).includes(input.config.algorithm);
  if (!supportedConfig) {
    throw new Error("Only supported local blobs classification and sine regression previews can be saved in this workspace version.");
  }
  if (!isFiniteGrid(input.result?.grid)) {
    throw new Error("This result has an unsupported grid shape.");
  }
  const h = input.config.hyperparameters as {
    C?: number; alpha?: number; l1_ratio?: number; degree?: number; max_depth?: number;
    n_neighbors?: number; n_estimators?: number; var_smoothing?: number;
  };
  const allowedHyperparameters = input.config.family === "classification"
    ? input.config.algorithm === "logistic-regression" ? ["C"]
      : input.config.algorithm === "gaussian-nb" ? ["var_smoothing"]
        : input.config.algorithm === "decision-tree" ? ["max_depth"]
          : input.config.algorithm === "knn" ? ["n_neighbors"]
            : ["n_estimators"]
    : input.config.algorithm === "ridge" || input.config.algorithm === "lasso" ? ["alpha"]
      : input.config.algorithm === "elastic-net" ? ["alpha", "l1_ratio"]
        : input.config.algorithm === "svr-poly" ? ["C", "degree"]
          : ["svr-linear", "svr-rbf"].includes(input.config.algorithm) ? ["C"]
            : input.config.algorithm === "decision-tree-regressor" ? ["max_depth"] : [];
  const hasUnexpectedHyperparameters = Object.keys(h).some((name) => !allowedHyperparameters.includes(name));
  const invalidClassificationParameters = input.config.family === "classification" && (
    (input.config.algorithm === "logistic-regression" && (!Number.isFinite(h.C) || h.C! <= 0 || h.C! > 10000))
    || (input.config.algorithm === "gaussian-nb" && (!Number.isFinite(h.var_smoothing) || h.var_smoothing! < 0 || h.var_smoothing! > 1))
    || (input.config.algorithm === "decision-tree" && (!Number.isInteger(h.max_depth) || h.max_depth! < 1 || h.max_depth! > 20))
    || (input.config.algorithm === "knn" && (!Number.isInteger(h.n_neighbors) || h.n_neighbors! < 1 || h.n_neighbors! > 30 || h.n_neighbors! >= input.config.n_samples))
    || (input.config.algorithm === "random-forest" && (!Number.isInteger(h.n_estimators) || h.n_estimators! < 1 || h.n_estimators! > 100))
  );
  const invalidRegressionParameters = input.config.family === "regression" && (
    (["ridge", "lasso", "elastic-net"].includes(input.config.algorithm) && (!Number.isFinite(h.alpha) || h.alpha! < (input.config.algorithm === "ridge" ? Number.EPSILON : 0.01) || h.alpha! > 100))
    || (input.config.algorithm === "elastic-net" && (!Number.isFinite(h.l1_ratio) || h.l1_ratio! < 0 || h.l1_ratio! > 1))
    || (["svr-linear", "svr-rbf", "svr-poly"].includes(input.config.algorithm) && (!Number.isFinite(h.C) || h.C! < 0.01 || h.C! > 100))
    || (input.config.algorithm === "svr-poly" && (!Number.isInteger(h.degree) || h.degree! < 2 || h.degree! > 5))
    || (input.config.algorithm === "decision-tree-regressor" && (!Number.isInteger(h.max_depth) || h.max_depth! < 1 || h.max_depth! > 20))
    || (["svr-linear", "svr-rbf", "svr-poly"].includes(input.config.algorithm) && input.config.n_samples * input.config.resolution * input.config.resolution * 2 > 15_000_000)
  );
  const resultMatchesFamily = ("contour_lines" in input.result) === (input.config.family === "classification");
  const validOutputRange = input.config.family === "regression"
    ? input.result.grid.every((row) => row.every(Number.isFinite))
      && input.result.points.y.every(Number.isFinite)
      && (!("uncertainty_grid" in input.result) || input.result.uncertainty_grid == null || isFiniteGrid(input.result.uncertainty_grid))
    : input.result.grid.every((row) => row.every((value) => value >= 0 && value <= 1))
      && input.result.points.y.every((value) => value === 0 || value === 1);
  if (input.result.algorithm !== input.config.algorithm
    || !resultMatchesFamily
    || hasUnexpectedHyperparameters
    || invalidClassificationParameters
    || invalidRegressionParameters
    || !Number.isFinite(input.config.noise) || input.config.noise < 0 || input.config.noise > 5
    || input.config.seed !== 42
    || !validOutputRange) {
    throw new Error("The result and saved configuration do not match the validated local preview contract.");
  }
  if (!Number.isInteger(input.config.n_samples) || input.config.n_samples < 10 || input.config.n_samples > 1000
    || !Number.isInteger(input.config.resolution) || input.config.resolution < 10 || input.config.resolution > 120
    || input.result.grid.length !== input.config.resolution) {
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
    };
    request.onsuccess = () => {
      request.result.onversionchange = () => request.result.close();
      resolve(request.result);
    };
    request.onerror = () => reject(request.error ?? new Error("Could not open local guest storage."));
    request.onblocked = () => reject(new Error("Guest storage is open in another tab. Close older Confluence tabs and retry."));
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

export async function saveGuestRun(input: CreateGuestRunInput): Promise<GuestRunSnapshot> {
  const snapshot = createGuestRunSnapshot(input);
  const db = await openDatabase();
  return new Promise((resolve, reject) => {
    const tx = db.transaction(STORE_NAME, "readwrite");
    const store = tx.objectStore(STORE_NAME);
    const getAll = store.getAll();
    let failure: Error | null = null;
    getAll.onsuccess = () => {
      const existing = getAll.result as GuestRunSnapshot[];
      const usedBytes = existing.reduce((sum, run) => sum + (run.byte_length || estimateBytes(run)), 0);
      if (existing.length >= GUEST_RUN_LIMIT) {
        failure = new Error("Guest history is full (25 runs). Export a run or clear local history before saving again.");
        tx.abort();
        return;
      }
      if (usedBytes + snapshot.byte_length > GUEST_WORKSPACE_BYTES_LIMIT) {
        failure = new Error("Guest history reached its 10 MB storage budget. Export a run or clear local history before saving again.");
        tx.abort();
        return;
      }
      store.add(snapshot);
    };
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

export async function clearGuestRuns(): Promise<void> {
  const db = await openDatabase();
  return new Promise((resolve, reject) => {
    const tx = db.transaction(STORE_NAME, "readwrite");
    tx.objectStore(STORE_NAME).clear();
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
