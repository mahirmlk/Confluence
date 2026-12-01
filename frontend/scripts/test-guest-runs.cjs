const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const { spawnSync } = require("node:child_process");
const test = require("node:test");
const vm = require("node:vm");
const ts = require("typescript");

const sourcePath = path.join(__dirname, "../src/lib/workspace/guest-runs.ts");
const source = fs.readFileSync(sourcePath, "utf8");
const { outputText } = ts.transpileModule(source, {
  compilerOptions: { module: ts.ModuleKind.CommonJS, target: ts.ScriptTarget.ES2022 },
});
const loadedModule = { exports: {} };
vm.runInNewContext(outputText, {
  module: loadedModule,
  exports: loadedModule.exports,
  require,
  crypto: require("node:crypto").webcrypto,
  Blob,
  Date,
  indexedDB: undefined,
});
const {
  createGuestRunSnapshot,
  compareGuestRuns,
  guestRunRequestMatchesConfig,
  guestRunRowsCsv,
  guestRunGridCsv,
  guestRunPythonSource,
  guestRunNotebook,
  guestRunRequirements,
  createGuestRunAnnotation,
  createGuestWorkspaceSettings,
  createGuestProject,
  createGuestRunLineage,
  createGuestRunDraft,
  estimateGuestWorkspaceBytes,
  createGuestSyncOutboxEntry,
  GUEST_RUN_SCHEMA_VERSION,
} = loadedModule.exports;

function plainJson(value) {
  return JSON.parse(JSON.stringify(value));
}

function makeRun(overrides = {}) {
  const config = {
    family: "classification",
    algorithm: "logistic-regression",
    dataset_name: "blobs",
    hyperparameters: { C: 1 },
    noise: 0.5,
    n_samples: 10,
    resolution: 10,
    seed: 42,
    ...overrides.config,
  };
  const grid = Array.from({ length: 10 }, (_, row) => Array.from({ length: 10 }, (_, col) => (row + col) / 20));
  return createGuestRunSnapshot({
    config,
    result: {
      grid,
      contour_lines: [],
      points: { X: Array.from({ length: 10 }, (_, i) => [i, i]), y: Array.from({ length: 10 }, (_, i) => i % 2) },
      algorithm: config.algorithm,
      cache_hit: false,
      grid_bounds: { x_min: -1, x_max: 1, y_min: -1, y_max: 1 },
    },
    provenance: {
      engine: "Pyodide Web Worker",
      pyodide_version: "0.27.7",
      python_version: "3.12.7",
      scikit_learn_version: "1.6.1",
      scikit_image_version: "0.25.0",
      numpy_version: "2.0.2",
      seed: 42,
      ml_core_sha256: "a".repeat(64),
    },
    ...overrides.input,
  });
}

function makeRegressionRun(overrides = {}) {
  const config = {
    family: "regression",
    algorithm: "svr-rbf",
    dataset_name: "sine",
    hyperparameters: { C: 1 },
    noise: 0.5,
    n_samples: 10,
    resolution: 10,
    seed: 42,
    ...overrides.config,
  };
  const grid = Array.from({ length: 10 }, (_, row) => Array.from({ length: 10 }, (_, col) => ((row + col) / 10) - 1));
  return createGuestRunSnapshot({
    config,
    result: {
      grid,
      uncertainty_grid: null,
      points: { X: Array.from({ length: 10 }, (_, i) => [i / 10, i / 20]), y: Array.from({ length: 10 }, (_, i) => Math.sin(i / 2)) },
      algorithm: config.algorithm,
      cache_hit: false,
      grid_bounds: { x_min: -1, x_max: 1, y_min: -1, y_max: 1 },
    },
    provenance: {
      engine: "Pyodide Web Worker",
      pyodide_version: "0.27.7",
      python_version: "3.12.7",
      scikit_learn_version: "1.6.1",
      scikit_image_version: null,
      numpy_version: "2.0.2",
      seed: 42,
      ml_core_sha256: "a".repeat(64),
    },
    ...overrides.input,
  });
}

test("saved run snapshots carry a version and encoded byte size", () => {
  const run = makeRun();
  assert.equal(run.schema_version, GUEST_RUN_SCHEMA_VERSION);
  assert.match(run.id, /^[0-9a-f-]{36}$/i);
  assert.ok(run.byte_length > 0);
  assert.equal(run.result.points.y.length, 10);
});

test("explicit sync outbox stores only a bounded list of run references", () => {
  const project = { schema_version: 1, id: "default", name: " My experiments ", created_at: "1970-01-01T00:00:00.000Z" };
  const id = "d73cb2f2-46bf-4af4-8f21-a26a3c778e01";
  const entry = createGuestSyncOutboxEntry(project, [id, id]);
  assert.deepEqual(plainJson(entry.run_ids), [id]);
  assert.equal(entry.project_name, "My experiments");
  assert.equal(entry.schema_version, 1);
  assert.match(entry.queued_at, /^\d{4}-\d{2}-\d{2}T/u);
  assert.throws(() => createGuestSyncOutboxEntry(project, []), /sync contract/u);
  assert.throws(() => createGuestSyncOutboxEntry(project, ["not-a-uuid"]), /sync contract/u);
  assert.throws(() => createGuestSyncOutboxEntry({ ...project, name: "invalid\nproject" }, [id]), /sync contract/u);
});

test("compatible comparison reports surface change, not a quality score", () => {
  const baseline = makeRun();
  const changedGrid = Array.from({ length: 10 }, (_, row) => Array.from({ length: 10 }, (_, col) => ((row + col) / 20) + (row === 0 && col === 0 ? 0.4 : 0)));
  const candidate = makeRun({ input: { result: {
    grid: changedGrid, contour_lines: [],
    points: { X: Array.from({ length: 10 }, (_, i) => [i, i]), y: Array.from({ length: 10 }, (_, i) => i % 2) }, algorithm: "logistic-regression",
    cache_hit: false, grid_bounds: { x_min: -1, x_max: 1, y_min: -1, y_max: 1 },
  } } });
  const result = compareGuestRuns(baseline, candidate);
  assert.equal(result.compatible, true);
  assert.ok(Math.abs(result.mean_absolute_grid_change - 0.004) < 1e-12);
  assert.equal(result.changed_parameters.length, 0);
});

test("GaussianNB snapshots validate and compare var_smoothing", () => {
  const baseline = makeRun({ config: { algorithm: "gaussian-nb", hyperparameters: { var_smoothing: 1e-9 } } });
  const candidate = makeRun({ config: { algorithm: "gaussian-nb", hyperparameters: { var_smoothing: 1e-6 } } });
  const result = compareGuestRuns(baseline, candidate);
  assert.equal(baseline.config.algorithm, "gaussian-nb");
  assert.equal(result.compatible, true);
  assert.deepEqual(plainJson(result.changed_parameters), [{ name: "var_smoothing", baseline: 1e-9, candidate: 1e-6 }]);
  assert.equal(result.mean_absolute_grid_change, 0);
});

test("decision-tree snapshots validate and compare max_depth", () => {
  const baseline = makeRun({ config: { algorithm: "decision-tree", hyperparameters: { max_depth: 3 } } });
  const candidate = makeRun({ config: { algorithm: "decision-tree", hyperparameters: { max_depth: 6 } } });
  const result = compareGuestRuns(baseline, candidate);
  assert.equal(baseline.config.algorithm, "decision-tree");
  assert.equal(result.compatible, true);
  assert.deepEqual(plainJson(result.changed_parameters), [{ name: "max_depth", baseline: 3, candidate: 6 }]);
  assert.equal(result.mean_absolute_grid_change, 0);
});

test("KNN snapshots validate and compare neighbor count", () => {
  const baseline = makeRun({ config: { algorithm: "knn", hyperparameters: { n_neighbors: 5 } } });
  const candidate = makeRun({ config: { algorithm: "knn", hyperparameters: { n_neighbors: 9 } } });
  const result = compareGuestRuns(baseline, candidate);
  assert.equal(baseline.config.algorithm, "knn");
  assert.deepEqual(plainJson(result.changed_parameters), [{ name: "n_neighbors", baseline: 5, candidate: 9 }]);
  assert.equal(result.compatible, true);
  assert.throws(() => makeRun({ config: { algorithm: "knn", hyperparameters: { n_neighbors: 30 }, n_samples: 10 } }), /validated local preview contract/);
});

test("Random Forest snapshots validate and compare tree count", () => {
  const baseline = makeRun({ config: { algorithm: "random-forest", hyperparameters: { n_estimators: 20 } } });
  const candidate = makeRun({ config: { algorithm: "random-forest", hyperparameters: { n_estimators: 32 } } });
  const result = compareGuestRuns(baseline, candidate);
  assert.equal(baseline.config.algorithm, "random-forest");
  assert.equal(result.compatible, true);
  assert.deepEqual(plainJson(result.changed_parameters), [{ name: "n_estimators", baseline: 20, candidate: 32 }]);
  assert.throws(() => makeRun({ config: { algorithm: "random-forest", hyperparameters: { n_estimators: 101 } } }), /validated local preview contract/);
});

test("incompatible plot resolution does not fabricate a grid comparison", () => {
  const candidate = makeRun();
  candidate.config.resolution = 20;
  const result = compareGuestRuns(makeRun(), candidate);
  assert.equal(result.compatible, false);
  assert.equal(result.mean_absolute_grid_change, null);
  assert.match(result.reason, /task, dataset, seed, noise, sample count, resolution and plot bounds match/);
});

test("unsupported dataset snapshots are rejected", () => {
  assert.throws(() => makeRun({ config: { dataset_name: "private-upload" } }), /Only supported local blobs classification and sine regression previews/);
});

test("regression snapshots accept finite signed grids and provenance without scikit-image", () => {
  const run = makeRegressionRun({ config: { algorithm: "svr-poly", hyperparameters: { C: 2, degree: 4 } } });
  assert.equal(run.config.family, "regression");
  assert.equal(run.result.grid[0][0], -1);
  assert.equal(run.provenance.scikit_image_version, null);
});

test("regression comparison labels prediction surfaces and reports changed parameters", () => {
  const baseline = makeRegressionRun();
  const candidate = makeRegressionRun({
    config: { hyperparameters: { C: 2 } },
    input: { result: {
      grid: Array.from({ length: 10 }, (_, row) => Array.from({ length: 10 }, (_, col) => ((row + col) / 10) - 0.8)),
      uncertainty_grid: null,
      points: { X: Array.from({ length: 10 }, (_, i) => [i / 10, i / 20]), y: Array.from({ length: 10 }, (_, i) => Math.sin(i / 2)) },
      algorithm: "svr-rbf",
      cache_hit: false,
      grid_bounds: { x_min: -1, x_max: 1, y_min: -1, y_max: 1 },
    } },
  });
  const result = compareGuestRuns(baseline, candidate);
  assert.equal(result.compatible, true);
  assert.equal(result.grid_change_label, "prediction-grid");
  assert.ok(Math.abs(result.mean_absolute_grid_change - 0.2) < 1e-12);
  assert.deepEqual(plainJson(result.changed_parameters), [{ name: "C", baseline: 1, candidate: 2 }]);
});

test("regression snapshots reject invalid parameters, excessive work, and non-finite grids", () => {
  assert.throws(() => makeRegressionRun({ config: { algorithm: "svr-poly", hyperparameters: { C: 1, degree: 6 } } }), /validated local preview contract/);
  assert.throws(() => makeRegressionRun({ config: { algorithm: "ridge", hyperparameters: { alpha: 0 } } }), /validated local preview contract/);
  assert.throws(() => makeRegressionRun({ config: { n_samples: 1000, resolution: 120 }, input: { result: {
    grid: Array.from({ length: 120 }, () => Array(120).fill(1)),
    points: { X: Array.from({ length: 1000 }, () => [0, 0]), y: Array(1000).fill(0) },
    algorithm: "svr-rbf", cache_hit: false, grid_bounds: { x_min: -1, x_max: 1, y_min: -1, y_max: 1 },
  } } }), /validated local preview contract/);
  assert.throws(() => makeRegressionRun({ input: { result: {
    grid: Array.from({ length: 10 }, () => Array(10).fill(Number.NaN)),
    points: { X: Array.from({ length: 10 }, () => [0, 0]), y: Array(10).fill(0) },
    algorithm: "svr-rbf", cache_hit: false, grid_bounds: { x_min: -1, x_max: 1, y_min: -1, y_max: 1 },
  } } }), /grid shape/);
});

test("regression grid comparison blocks different data settings", () => {
  const result = compareGuestRuns(makeRegressionRun(), makeRegressionRun({ config: { noise: 0.75 } }));
  assert.equal(result.compatible, false);
  assert.equal(result.mean_absolute_grid_change, null);
});

test("save eligibility requires the local result request to match current settings", () => {
  const run = makeRegressionRun({ config: { algorithm: "svr-poly", hyperparameters: { C: 2, degree: 4 } } });
  const evidence = {
    algorithm: "svr-poly",
    dataset: "synthetic sine",
    request: { hyperparameters: { degree: 4, C: 2 }, noise: 0.5, n_samples: 10, resolution: 10 },
  };
  assert.equal(guestRunRequestMatchesConfig(run.config, evidence), true);
  assert.equal(guestRunRequestMatchesConfig(run.config, { ...evidence, request: { ...evidence.request, noise: 1 } }), false);
  assert.equal(guestRunRequestMatchesConfig(run.config, { ...evidence, request: { ...evidence.request, hyperparameters: { C: 3, degree: 4 } } }), false);
  assert.equal(guestRunRequestMatchesConfig(null, evidence), false);
});

test("Python and notebook exports pin dependencies and reproduce the saved regression grid", () => {
  const config = {
    family: "regression",
    algorithm: "linear-regression",
    dataset_name: "sine",
    hyperparameters: {},
    noise: 0.5,
    n_samples: 10,
    resolution: 10,
    seed: 42,
  };
  const X = Array.from({ length: 10 }, (_, i) => [-1 + i / 5, ((i * 3) % 7) / 3 - 1]);
  const targets = X.map(([x, y]) => 2 * x - 0.5 * y + 0.2);
  const grid = Array.from({ length: 10 }, (_, row) => Array.from({ length: 10 }, (_, col) => 2 * (-1 + (2 * col) / 9) - 0.5 * (-1 + (2 * row) / 9) + 0.2));
  const run = createGuestRunSnapshot({
    config,
    result: {
      grid,
      uncertainty_grid: null,
      points: { X, y: targets },
      algorithm: config.algorithm,
      cache_hit: false,
      grid_bounds: { x_min: -1, x_max: 1, y_min: -1, y_max: 1 },
    },
    provenance: {
      engine: "Pyodide Web Worker",
      pyodide_version: "0.27.7",
      python_version: "3.12.7",
      scikit_learn_version: "1.6.1",
      scikit_image_version: null,
      numpy_version: "2.0.2",
      seed: 42,
      ml_core_sha256: "a".repeat(64),
    },
  });
  const pythonSource = guestRunPythonSource(run);
  const executed = spawnSync("python", ["-c", pythonSource], { encoding: "utf8", timeout: 60_000 });
  assert.equal(executed.error, undefined, executed.error?.message);
  assert.equal(executed.status, 0, executed.stderr || executed.stdout);
  assert.match(executed.stdout, /Recomputed grid agrees with the saved run within tolerance/);
  assert.match(guestRunRequirements(run), /numpy==2\.0\.2\nscikit-learn==1\.6\.1/);
  assert.equal(guestRunRowsCsv(run).split("\n").length, 12);
  assert.match(guestRunGridCsv(run), /^x,y,prediction\n/);
  assert.equal(guestRunGridCsv(run).split("\n").length, 102);
  const notebook = JSON.parse(guestRunNotebook(run));
  assert.equal(notebook.nbformat, 4);
  assert.match(notebook.cells[0].source.join(""), /not a quality metric/);
  assert.equal(notebook.cells[1].source.join("").trimEnd(), pythonSource.trimEnd());
});

test("Python export uses fixed estimator constructors and rejects tampered manifests", () => {
  const classificationRun = makeRun({ config: { algorithm: "random-forest", hyperparameters: { n_estimators: 12 } } });
  assert.match(guestRunPythonSource(classificationRun), /RandomForestClassifier\(n_estimators=12, random_state=42\)/);
  assert.match(guestRunNotebook(classificationRun), /execution_count/);
  assert.match(guestRunGridCsv(classificationRun), /^x,y,probability\n/);
  assert.throws(() => guestRunPythonSource({ ...classificationRun, id: "bad\nprint(123)" }), /unsupported snapshot manifest/);
});

test("local run annotations are bounded, normalized, and separate from immutable run snapshots", () => {
  const annotation = createGuestRunAnnotation("123e4567-e89b-42d3-a456-426614174000", {
    notes: "Compare this with the baseline after changing alpha.",
    tags: ["baseline", " Research ", "research"],
  });
  assert.equal(annotation.schema_version, 1);
  assert.equal(annotation.run_id, "123e4567-e89b-42d3-a456-426614174000");
  assert.equal(annotation.notes, "Compare this with the baseline after changing alpha.");
  assert.deepEqual(plainJson(annotation.tags), ["baseline", "Research"]);
  assert.equal(annotation.project_id, "default");
  assert.equal(createGuestRunAnnotation(annotation.run_id, { notes: "", tags: [], project_id: "123e4567-e89b-42d3-a456-426614174001" }).project_id, "123e4567-e89b-42d3-a456-426614174001");
  assert.equal(Number.isFinite(Date.parse(annotation.updated_at)), true);
  assert.throws(() => createGuestRunAnnotation("bad-id", { notes: "", tags: [] }), /Run notes must be/);
  assert.throws(() => createGuestRunAnnotation("123e4567-e89b-42d3-a456-426614174000", { notes: "n".repeat(2001), tags: [] }), /Run notes must be/);
  assert.throws(() => createGuestRunAnnotation("123e4567-e89b-42d3-a456-426614174000", { notes: "", tags: Array.from({ length: 11 }, (_, i) => `tag-${i}`) }), /Run notes must be/);
  assert.throws(() => createGuestRunAnnotation("123e4567-e89b-42d3-a456-426614174000", { notes: "", tags: ["tag,with,commas"] }), /Run notes must be/);
});

test("workspace baseline references are versioned and accept only saved-run-shaped IDs", () => {
  const settings = createGuestWorkspaceSettings("123e4567-e89b-42d3-a456-426614174000");
  assert.equal(settings.key, "baseline:default");
  assert.equal(settings.schema_version, 1);
  assert.equal(settings.baseline_run_id, "123e4567-e89b-42d3-a456-426614174000");
  assert.equal(createGuestWorkspaceSettings("123e4567-e89b-42d3-a456-426614174000", "123e4567-e89b-42d3-a456-426614174001").key, "baseline:123e4567-e89b-42d3-a456-426614174001");
  assert.equal(Number.isFinite(Date.parse(settings.updated_at)), true);
  assert.throws(() => createGuestWorkspaceSettings("invalid"), /valid saved run/);
  assert.throws(() => createGuestWorkspaceSettings("123e4567-e89b-42d3-a456-426614174000", "bad-project"), /valid saved run/);
});

test("local project names are bounded and normalized without remote identifiers", () => {
  const project = createGuestProject("  Regression research  ");
  assert.equal(project.name, "Regression research");
  assert.match(project.id, /^[0-9a-f-]{36}$/i);
  assert.equal(project.schema_version, 1);
  assert.equal(Number.isFinite(Date.parse(project.created_at)), true);
  assert.throws(() => createGuestProject("  "), /Project names must/);
  assert.throws(() => createGuestProject("x".repeat(61)), /Project names must/);
  assert.throws(() => createGuestProject("bad\nname"), /Project names must/);
});

test("guest run lineage accepts roots and distinct existing-run-shaped parents", () => {
  const runId = "123e4567-e89b-42d3-a456-426614174010";
  const parentId = "123e4567-e89b-42d3-a456-426614174011";
  assert.equal(createGuestRunLineage(runId, null).parent_run_id, null);
  const child = createGuestRunLineage(runId, parentId);
  assert.equal(child.run_id, runId);
  assert.equal(child.parent_run_id, parentId);
  assert.equal(child.schema_version, 1);
  assert.equal(Number.isFinite(Date.parse(child.created_at)), true);
  assert.throws(() => createGuestRunLineage(runId, runId), /distinct valid/);
  assert.throws(() => createGuestRunLineage(runId, "invalid"), /distinct valid/);
});

test("guest workspace quota includes persisted lineage metadata", () => {
  const lineage = createGuestRunLineage("123e4567-e89b-42d3-a456-426614174010", null);
  assert.equal(estimateGuestWorkspaceBytes([], [], []), 0);
  assert.equal(estimateGuestWorkspaceBytes([], [], [lineage]), Buffer.byteLength(JSON.stringify(lineage)));
});

test("guest fork drafts are versioned config-only records tied to a saved-run-shaped parent", () => {
  const parentId = "123e4567-e89b-42d3-a456-426614174010";
  const draft = createGuestRunDraft(makeRun().config, "default", parentId, "  Try a deeper tree  ");
  assert.equal(draft.schema_version, 1);
  assert.equal(draft.parent_run_id, parentId);
  assert.equal(draft.project_id, "default");
  assert.equal(draft.title, "Try a deeper tree");
  assert.deepEqual(plainJson(draft.config), plainJson(makeRun().config));
  assert.equal("result" in draft, false);
  assert.throws(() => createGuestRunDraft({ ...makeRun().config, noise: Number.NaN }, "default", parentId, "Bad draft"), /validated local preview contract/);
  assert.throws(() => createGuestRunDraft(makeRun().config, "default", "missing-parent", "Bad draft"), /valid project, saved parent/);
});

test("guest workspace quota includes saved draft metadata", () => {
  const draft = createGuestRunDraft(makeRun().config, "default", "123e4567-e89b-42d3-a456-426614174010", "Local draft");
  assert.equal(estimateGuestWorkspaceBytes([], [], [], []), 0);
  assert.equal(estimateGuestWorkspaceBytes([], [], [], [draft]), Buffer.byteLength(JSON.stringify(draft)));
});
