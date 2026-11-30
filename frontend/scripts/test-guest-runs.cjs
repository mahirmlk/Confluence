const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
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
const { createGuestRunSnapshot, compareGuestRuns, guestRunRequestMatchesConfig, GUEST_RUN_SCHEMA_VERSION } = loadedModule.exports;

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
