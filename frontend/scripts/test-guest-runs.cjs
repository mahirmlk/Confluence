const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const { spawnSync } = require("node:child_process");
const test = require("node:test");
const ts = require("typescript");
const { LAB_MODULES } = require("../../packages/module-registry/index.cjs");

const sourcePath = path.join(__dirname, "../../packages/storage-core/src/guest-runs.ts");
const source = fs.readFileSync(sourcePath, "utf8");
require.extensions[".ts"] = (loadedModule, filename) => {
  const moduleSource = fs.readFileSync(filename, "utf8");
  const { outputText } = ts.transpileModule(moduleSource, {
  compilerOptions: { module: ts.ModuleKind.CommonJS, target: ts.ScriptTarget.ES2022 },
});
  loadedModule._compile(outputText, filename);
};
const loadedModule = require(sourcePath);
const {
  createGuestRunSnapshot,
  compareGuestRuns,
  guestRunRequestMatchesConfig,
  guestRunRowsCsv,
  guestRunGridCsv,
  guestRunPythonSource,
  guestRunNotebook,
  guestRunRequirements,
  guestUploadedCsvEvidenceDataset,
  guestCustomPointsEvidenceDataset,
  createGuestRunAnnotation,
  createGuestWorkspaceSettings,
  createGuestProject,
  importRemoteGuestProject,
  createGuestExperiment,
  markGuestExperimentCloudSynced,
  importRemoteGuestExperiment,
  createGuestExperimentManifest,
  canAddGuestExperimentWithinBudget,
  createGuestRunLineage,
  createGuestRunDraft,
  migrateGuestRunDraftRecord,
  GUEST_RUN_CONFIG_MODULE_ID,
  GUEST_RUN_CONFIG_SCHEMA_VERSION,
  GUEST_RUN_DRAFT_SCHEMA_VERSION,
  estimateGuestWorkspaceBytes,
  createGuestSyncOutboxEntry,
  GUEST_RUN_SCHEMA_VERSION,
} = loadedModule;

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
      worker_elapsed_ms: 1250,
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
      points: { X: Array.from({ length: config.n_samples }, (_, i) => [i / 10, i / 20]), y: Array.from({ length: config.n_samples }, (_, i) => Math.sin(i / 2)) },
      algorithm: config.algorithm,
      cache_hit: false,
      grid_bounds: { x_min: -1, x_max: 1, y_min: -1, y_max: 1 },
      ...(config.dataset_name === "sine" ? {} : { viz_metadata: {
        original_features: config.dataset_name === "diabetes-full" ? 10 : 2,
        displayed_dimensions: 2,
        scaled: true,
        pca_applied: config.dataset_name === "diabetes-full",
        explained_variance_ratio: config.dataset_name === "diabetes-full" ? [0.4, 0.2] : null,
        total_variance_explained: config.dataset_name === "diabetes-full" ? 0.6 : null,
        feature_names: config.dataset_name === "diabetes-full" ? ["Principal component 1", "Principal component 2"] : ["BMI (standardized)", "S5 (standardized)"],
      } }),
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

function makeDimReductionRun({ algorithm = "pca", dataset_name = "moons", hyperparameters = {}, noise = 0.1, ...overrides } = {}) {
  const config = {
    family: "dim-reduction", algorithm, dataset_name, hyperparameters, n_components: 2,
    noise, n_samples: 12, resolution: 10, seed: 42, ...overrides.config,
  };
  const points = Array.from({ length: 12 }, (_, index) => [index / 4, Math.sin(index / 3)]);
  const labels = Array.from({ length: 12 }, (_, index) => index % 2);
  const embedding = points.map(([x, y], index) => [x + index * 0.01, y - index * 0.02]);
  const info = algorithm === "pca" ? { explained_variance: [0.8, 0.2], components: [[1, 0], [0, 1]] }
    : algorithm === "tsne" ? { kl_divergence: 0.25 }
      : algorithm === "umap" ? { fallback: "PCA (UMAP not installed)" }
        : algorithm === "isomap" ? { reconstruction_error: 0.12 } : { explained_variance: [1] };
  return createGuestRunSnapshot({
    config,
    result: { embedding, algorithm, cache_hit: false, points: { X: points, y: labels }, info },
    provenance: {
      engine: "Pyodide Web Worker", pyodide_version: "0.27.7", python_version: "3.12.7",
      scikit_learn_version: "1.6.1", scikit_image_version: null, numpy_version: "2.0.2",
      seed: 42, ml_core_sha256: "a".repeat(64),
    },
    ...overrides.input,
  });
}

function makeClusteringRun({ clusterCount = 3, labels = Array.from({ length: 12 }, (_, index) => index % clusterCount), sourceLabels, ...overrides } = {}) {
  const config = {
    family: "clustering", algorithm: "kmeans", dataset_name: "blobs",
    hyperparameters: { n_clusters: clusterCount }, noise: 0.5, n_samples: 12, resolution: 10, seed: 42,
    ...overrides.config,
  };
  const classCount = config.dataset_name === "blobs-3class" || ["iris", "wine"].includes(config.dataset_name) ? 3
    : config.dataset_name === "blobs-4class" ? 4 : 2;
  const sourceClassNames = config.dataset_name === "iris" ? ["setosa", "versicolor", "virginica"]
    : config.dataset_name === "wine" ? ["class_0", "class_1", "class_2"]
      : config.dataset_name === "breast-cancer" ? ["malignant", "benign"]
        : Array.from({ length: classCount }, (_, index) => `Class ${index}`);
  const points = Array.from({ length: 12 }, (_, index) => [index / 5, Math.cos(index / 4)]);
  const grid = Array.from({ length: 10 }, (_, row) => Array.from({ length: 10 }, (_, col) => (row + col) % clusterCount));
  return createGuestRunSnapshot({
    config,
    result: {
      label_grid: grid,
      algorithm: "kmeans",
      cache_hit: false,
      points: { X: points, y: sourceLabels ?? Array.from({ length: 12 }, (_, index) => index % classCount) },
      metrics: { grid_assignment: "estimator predict()", sample_cluster_labels: labels, silhouette: 0.42, davies_bouldin: 0.8, calinski_harabasz: 12, inertia: 4 },
      grid_bounds: { x_min: -1, x_max: 1, y_min: -1, y_max: 1 },
      viz_metadata: { original_features: 2, displayed_dimensions: 2, scaled: true, pca_applied: false, explained_variance_ratio: null, total_variance_explained: null, class_names: sourceClassNames },
    },
    provenance: {
      engine: "Pyodide Web Worker", pyodide_version: "0.27.7", python_version: "3.12.7",
      scikit_learn_version: "1.6.1", scikit_image_version: null, numpy_version: "2.0.2",
      seed: 42, ml_core_sha256: "a".repeat(64),
    },
    ...overrides.input,
  });
}

function makeUploadedRun({ classNames = ["negative", "positive"], algorithm = "logistic-regression", featureNames = ["feature one", "feature, two"], hyperparameters: suppliedHyperparameters } = {}) {
  const sourceSha = "b".repeat(64);
  const defaults = {
    "logistic-regression": { C: 1 }, knn: { n_neighbors: 5 }, "decision-tree": { max_depth: 5 },
    "rbf-svm": { C: 1 }, "linear-svm": { C: 1 }, "poly-svm": { C: 1, degree: 3 },
    "random-forest": { n_estimators: 100 }, "extra-trees": { n_estimators: 100 },
    adaboost: { n_estimators: 50 }, "gradient-boosting": { n_estimators: 100 },
    "gaussian-nb": { var_smoothing: 1e-9 }, qda: { reg_param: 0.01 },
    "gp-classifier": { length_scale: 1 }, perceptron: { alpha: 0.0001 }, mlp: { hidden_layer_sizes: 100 },
  };
  const hyperparameters = suppliedHyperparameters ?? defaults[algorithm];
  const rowCount = algorithm === "gp-classifier" ? 30 : algorithm === "mlp" ? 250 : 10;
  const sourceData = {
    X: Array.from({ length: rowCount }, (_, index) => featureNames.map((_, featureIndex) => (index - 3) * (featureIndex + 1) + (index % 4))),
    y: Array.from({ length: rowCount }, (_, index) => index % classNames.length),
    row_ids: Array.from({ length: rowCount }, (_, index) => `${sourceSha}:${index}`),
  };
  const config = {
    family: "classification",
    algorithm,
    dataset_name: "uploaded-csv",
    hyperparameters,
    noise: 0,
    n_samples: rowCount,
    resolution: 20,
    seed: 42,
    source_sha256: sourceSha,
    source_row_count: rowCount,
    excluded_row_count: 0,
    feature_names: featureNames,
    target_name: "class",
    class_names: classNames,
  };
  const grid = Array.from({ length: 20 }, (_, row) => Array.from({ length: 20 }, (_, col) => classNames.length === 2 ? (row + col) / 40 : (row + col) % classNames.length));
  return createGuestRunSnapshot({
    config,
    result: {
      grid,
      contour_lines: [],
      points: { X: sourceData.X.map(([x, y]) => [x / 10, y / 5]), y: sourceData.y },
      algorithm,
      cache_hit: false,
      grid_bounds: { x_min: -1, x_max: 1, y_min: -1, y_max: 1 },
      viz_metadata: { original_features: featureNames.length, displayed_dimensions: 2, scaled: true, pca_applied: featureNames.length > 2, explained_variance_ratio: featureNames.length > 2 ? [0.6, 0.3] : null, total_variance_explained: featureNames.length > 2 ? 0.9 : null, feature_names: featureNames, class_names: classNames },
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
    source_data: sourceData,
  });
}

test("uploaded CSV with more than two features records its measured PCA projection across persistence and exports", () => {
  const featureNames = ["feature one", "feature, two", "feature three", "feature four"];
  const run = makeUploadedRun({ featureNames });
  assert.equal(run.result.viz_metadata.pca_applied, true);
  assert.equal(run.result.viz_metadata.original_features, 4);
  assert.deepEqual(run.result.viz_metadata.feature_names, featureNames);
  assert.match(guestRunGridCsv(run), /^PC1,PC2,probability/);
  assert.match(guestRunRowsCsv(run).split("\n")[0], /^feature one,"feature, two",feature three,feature four,class$/);
  assert.match(guestRunPythonSource(run), /PCA\(n_components=2, random_state=42\)/);
  assert.match(guestRunNotebook(run), /PCA is fitted on all included rows/);
  assert.throws(() => createGuestRunSnapshot({
    config: run.config,
    result: { ...run.result, viz_metadata: { ...run.result.viz_metadata, original_features: 2 } },
    provenance: run.provenance,
    source_data: run.source_data,
  }), /plotted feature axes|PCA/);
  assert.throws(() => createGuestRunSnapshot({
    config: run.config,
    result: { ...run.result, viz_metadata: { ...run.result.viz_metadata, feature_names: ["wrong", ...featureNames.slice(1)] } },
    provenance: run.provenance,
    source_data: run.source_data,
  }), /feature axes/);
});

test("registered scikit-learn dataset row exports retain source feature and class names", () => {
  const result = {
    grid: Array.from({ length: 10 }, (_, row) => Array.from({ length: 10 }, (_, column) => (row + column) % 3)),
    contour_lines: [], algorithm: "logistic-regression", cache_hit: false,
    points: {
      X: Array.from({ length: 12 }, (_, index) => [1.2 + index, 2.4 + index]),
      y: Array.from({ length: 12 }, (_, index) => index % 3),
    },
    grid_bounds: { x_min: 0, x_max: 14, y_min: 0, y_max: 15 },
    viz_metadata: {
      original_features: 2, displayed_dimensions: 2, scaled: true, pca_applied: false,
      explained_variance_ratio: null, total_variance_explained: null,
      feature_names: ["petal_length", "petal_width"], class_names: ["setosa", "versicolor", "virginica"],
    },
  };
  const run = makeRun({
    config: { dataset_name: "iris", noise: 0, n_samples: 12 },
    input: { result },
  });
  assert.match(guestRunRowsCsv(run), /^petal_length \(standardized\),petal_width \(standardized\),class\n/u);
  assert.match(guestRunRowsCsv(run), /1\.2,2\.4,setosa/u);
  assert.match(guestRunRowsCsv(run), /2\.2,3\.4,versicolor/u);
  assert.match(guestRunRowsCsv(run), /3\.2,4\.4,virginica/u);
  assert.match(guestRunPythonSource(run), /target mapping for observed sample labels: \{"0":"setosa","1":"versicolor","2":"virginica"\}/u);
});

test("uploaded classifier run configs preserve every shared classifier through save, replay metadata and exports", () => {
  const expected = [
    ["logistic-regression", "LogisticRegression("], ["knn", "KNeighborsClassifier("],
    ["decision-tree", "DecisionTreeClassifier("], ["rbf-svm", 'kernel="rbf"'],
    ["linear-svm", 'kernel="linear"'], ["poly-svm", 'kernel="poly"'],
    ["random-forest", "RandomForestClassifier("], ["extra-trees", "ExtraTreesClassifier("],
    ["adaboost", "AdaBoostClassifier("], ["gradient-boosting", "GradientBoostingClassifier("],
    ["gaussian-nb", "GaussianNB("], ["qda", "QuadraticDiscriminantAnalysis("],
    ["gp-classifier", "GaussianProcessClassifier("], ["perceptron", "CalibratedClassifierCV("], ["mlp", "MLPClassifier("],
  ];
  for (const [algorithm, code] of expected) {
    const run = makeUploadedRun({ algorithm });
    assert.equal(run.config.algorithm, algorithm);
    assert.match(guestRunPythonSource(run), new RegExp(code.replace(/[.*+?^${}()|[\]\\]/g, "\\$&")));
    assert.equal(JSON.parse(guestRunNotebook(run)).nbformat, 4);
  }
});

test("saved run snapshots carry a version and encoded byte size", () => {
  const run = makeRun();
  assert.equal(run.schema_version, GUEST_RUN_SCHEMA_VERSION);
  assert.match(run.id, /^[0-9a-f-]{36}$/i);
  assert.ok(run.byte_length > 0);
  assert.equal(run.result.points.y.length, 10);
  assert.equal(run.provenance.worker_elapsed_ms, 1250);
  assert.throws(() => makeRun({ input: { provenance: { ...run.provenance, worker_elapsed_ms: 86_400_001 } } }), /provenance/u);
});

test("synthetic multiclass snapshots retain encoded class surfaces and reproducible prediction semantics", () => {
  const base = makeRun();
  const classNames = ["Class 0", "Class 1", "Class 2"];
  const labels = Array.from({ length: 12 }, (_, index) => index % classNames.length);
  const grid = Array.from({ length: 10 }, (_, row) => Array.from({ length: 10 }, (_, column) => (row + column) % classNames.length));
  const run = createGuestRunSnapshot({
    config: { ...base.config, dataset_name: "blobs-3class", n_samples: 12 },
    result: {
      ...base.result, grid, contour_lines: [],
      points: { X: Array.from({ length: 12 }, (_, index) => [index / 10, index / 20]), y: labels },
      viz_metadata: { original_features: 2, displayed_dimensions: 2, scaled: true, pca_applied: false,
        explained_variance_ratio: null, total_variance_explained: null, class_names: classNames },
    },
    provenance: base.provenance,
  });
  assert.equal(run.config.dataset_name, "blobs-3class");
  assert.deepEqual(plainJson([...new Set(run.result.points.y)]), [0, 1, 2]);
  assert.match(guestRunPythonSource(run), /model\.classes_\[np\.argmax\(model\.predict_proba\(grid_points\), axis=1\)\]/u);
  const comparisonCandidate = createGuestRunSnapshot({
    config: run.config,
    result: { ...run.result, grid: run.result.grid.map((row, rowIndex) => row.map((value, columnIndex) => rowIndex === 0 && columnIndex === 0 ? (value + 1) % 3 : value)) },
    provenance: run.provenance,
  });
  const comparison = compareGuestRuns(run, comparisonCandidate);
  assert.equal(comparison.grid_change_label, "class-grid");
  assert.equal(comparison.mean_absolute_grid_change, null);
  assert.equal(comparison.class_grid_disagreement_fraction, 0.01);
  assert.throws(() => createGuestRunSnapshot({
    config: run.config,
    result: { ...run.result, grid: run.result.grid.map((row) => row.map(() => 0.5)) },
    provenance: run.provenance,
  }), /result and saved configuration/u);
});

test("additional seeded synthetic datasets retain classification configs through save and export", () => {
  for (const dataset_name of ["moons", "circles", "spirals", "xor", "linearly-separable", "checkerboard"]) {
    const run = makeRun({ config: { dataset_name } });
    assert.equal(run.config.dataset_name, dataset_name);
    assert.match(guestRunPythonSource(run), /model\.predict_proba\(grid_points\)/u);
  }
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

test("compatible classification runs compare surfaces across different algorithms on identical plotted inputs", () => {
  const baseline = makeRun();
  const changedGrid = baseline.result.grid.map((row, rowIndex) => row.map((value, columnIndex) => rowIndex === 0 && columnIndex === 0 ? value + 0.25 : value));
  const candidate = makeRun({
    config: { algorithm: "gaussian-nb", hyperparameters: { var_smoothing: 1e-9 } },
    input: { result: { ...baseline.result, grid: changedGrid, algorithm: "gaussian-nb" } },
  });

  const comparison = compareGuestRuns(baseline, candidate);
  assert.equal(comparison.compatible, true);
  assert.deepEqual(plainJson(comparison.changed_parameters), [
    { name: "algorithm", baseline: "logistic-regression", candidate: "gaussian-nb" },
    { name: "C", baseline: 1 },
    { name: "var_smoothing", candidate: 1e-9 },
  ]);
  assert.equal(comparison.mean_absolute_grid_change, 0.0025);
});

test("surface comparison rejects runs whose plotted feature coordinates differ", () => {
  const baseline = makeRun();
  const changedPoints = baseline.result.points.X.map((point, index) => index === 0 ? [point[0] + 0.01, point[1]] : point);
  const candidate = makeRun({
    config: { algorithm: "gaussian-nb", hyperparameters: { var_smoothing: 1e-9 } },
    input: { result: { ...baseline.result, points: { ...baseline.result.points, X: changedPoints }, algorithm: "gaussian-nb" } },
  });

  const comparison = compareGuestRuns(baseline, candidate);
  assert.equal(comparison.compatible, false);
  assert.match(comparison.reason, /plotted sample coordinates and labels/u);
});

test("compatible regression runs compare surfaces across different estimators", () => {
  const baseline = makeRegressionRun();
  const changedGrid = baseline.result.grid.map((row, rowIndex) => row.map((value, columnIndex) => rowIndex === 0 && columnIndex === 0 ? value + 0.5 : value));
  const candidate = makeRegressionRun({
    config: { algorithm: "ridge", hyperparameters: { alpha: 1 } },
    input: { result: { ...baseline.result, grid: changedGrid, algorithm: "ridge" } },
  });

  const comparison = compareGuestRuns(baseline, candidate);
  assert.equal(comparison.compatible, true);
  assert.equal(comparison.mean_absolute_grid_change, 0.005);
  assert.equal(comparison.changed_parameters[0].name, "algorithm");
});

test("expanded synthetic classifier configs save with model-specific bounds", () => {
  const saved = makeRun({ config: { algorithm: "linear-svm", hyperparameters: { C: 1 } } });
  assert.equal(saved.config.algorithm, "linear-svm");
  assert.throws(() => makeRun({ config: {
    algorithm: "linear-svm", hyperparameters: { C: 1 }, n_samples: 401, resolution: 40,
  } }), /validated local preview contract/u);
  assert.throws(() => makeRun({ config: {
    algorithm: "gp-classifier", hyperparameters: { length_scale: 1 }, n_samples: 31, resolution: 20,
  } }), /validated local preview contract/u);
});

test("uploaded Random Forest snapshots obey the worker's 400-row and 60-grid budget", () => {
  const run = makeUploadedRun({ algorithm: "random-forest" });
  assert.throws(() => createGuestRunSnapshot({
    ...run,
    config: { ...run.config, resolution: 61 },
  }), /validated local preview contract/u);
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
  assert.match(result.reason, /task, dataset, seed, noise, sample count, plotted sample coordinates and labels, resolution, and plot bounds match/);
});

test("unsupported dataset snapshots are rejected", () => {
  assert.throws(() => makeRun({ config: { dataset_name: "private-upload" } }), /outside the supported local preview contract/);
});

test("regression snapshots accept finite signed grids and provenance without scikit-image", () => {
  const run = makeRegressionRun({ config: { algorithm: "svr-poly", hyperparameters: { C: 2, degree: 4 } } });
  assert.equal(run.config.family, "regression");
  assert.equal(run.result.grid[0][0], -1);
  assert.equal(run.provenance.scikit_image_version, null);
});

test("Diabetes snapshots preserve real-data semantics and reject synthetic noise or excess rows", () => {
  for (const dataset_name of ["diabetes", "diabetes-full"]) {
    const run = makeRegressionRun({ config: { dataset_name, noise: 0, n_samples: 442 } });
    assert.equal(run.config.dataset_name, dataset_name);
    assert.match(guestRunPythonSource(run), /Bundled Diabetes rows are shown as standardized BMI\/S5 features or as all-feature standardized PCA coordinates/u);
    assert.throws(() => makeRegressionRun({ config: { dataset_name, noise: 0.1 } }), /validated local preview contract/u);
    assert.throws(() => makeRegressionRun({ config: { dataset_name, noise: 0, n_samples: 443 } }), /validated local preview contract/u);
  }
});

test("KNN regression snapshots retain bounded neighbors and emit a reproducible estimator", () => {
  const run = makeRegressionRun({ config: { algorithm: "knn-regressor", hyperparameters: { n_neighbors: 7 } } });
  assert.equal(run.config.algorithm, "knn-regressor");
  const source = guestRunPythonSource(run);
  assert.match(source, /KNeighborsRegressor\(n_neighbors=7\)/u);
  assert.match(source, /from sklearn\.neighbors import KNeighborsRegressor/u);
});

test("tree ensemble regression snapshots preserve tree count and seeded Python estimators", () => {
  for (const algorithm of ["random-forest-regressor", "gradient-boosting-regressor"]) {
    const run = makeRegressionRun({ config: { algorithm, hyperparameters: { n_estimators: 12 } } });
    const source = guestRunPythonSource(run);
    assert.match(source, new RegExp(`${algorithm === "random-forest-regressor" ? "RandomForestRegressor" : "GradientBoostingRegressor"}\\(n_estimators=12, random_state=42\\)`, "u"));
  }
});

test("Gaussian Process snapshots retain measured uncertainty and export reproducible Python evidence", () => {
  const uncertainty = Array.from({ length: 10 }, (_, row) => Array.from({ length: 10 }, (_, column) => (row + column + 1) / 20));
  const run = makeRegressionRun({
    config: { algorithm: "gaussian-process-regressor", hyperparameters: { alpha: 0.02 } },
    input: { result: {
      grid: Array.from({ length: 10 }, () => Array(10).fill(0.25)), uncertainty_grid: uncertainty,
      points: { X: Array.from({ length: 10 }, (_, i) => [i / 10, i / 20]), y: Array.from({ length: 10 }, (_, i) => Math.sin(i / 2)) },
      algorithm: "gaussian-process-regressor", cache_hit: false,
      grid_bounds: { x_min: -1, x_max: 1, y_min: -1, y_max: 1 },
    } },
  });
  const source = guestRunPythonSource(run);
  assert.deepEqual(plainJson(run.result.uncertainty_grid), uncertainty);
  assert.match(source, /from sklearn\.gaussian_process import GaussianProcessRegressor/u);
  assert.match(source, /return_std=True/u);
  assert.match(source, /reference_uncertainty_grid/u);
  assert.match(source, /predictive_std_grid, reference_uncertainty_grid/u);
  assert.throws(() => makeRegressionRun({
    config: { algorithm: "gaussian-process-regressor", hyperparameters: { alpha: 0.02 } },
    input: { result: { grid: Array.from({ length: 10 }, () => Array(10).fill(0)), uncertainty_grid: null,
      points: { X: Array.from({ length: 10 }, () => [0, 0]), y: Array(10).fill(0) }, algorithm: "gaussian-process-regressor", cache_hit: false,
      grid_bounds: { x_min: -1, x_max: 1, y_min: -1, y_max: 1 } } },
  }), /validated local preview contract/u);
  assert.throws(() => makeRegressionRun({
    config: { algorithm: "gaussian-process-regressor", hyperparameters: { alpha: 0.02 } },
    input: { result: { grid: Array.from({ length: 10 }, () => Array(10).fill(0)), uncertainty_grid: uncertainty.map((row) => row.map(() => -0.1)),
      points: { X: Array.from({ length: 10 }, () => [0, 0]), y: Array(10).fill(0) }, algorithm: "gaussian-process-regressor", cache_hit: false,
      grid_bounds: { x_min: -1, x_max: 1, y_min: -1, y_max: 1 } } },
  }), /validated local preview contract/u);
});

test("MLP regression snapshots retain the bounded hidden width and export the seeded estimator", () => {
  const run = makeRegressionRun({ config: { algorithm: "mlp-regressor", hyperparameters: { hidden_layer_sizes: 32 } } });
  const source = guestRunPythonSource(run);
  assert.match(source, /from sklearn\.neural_network import MLPRegressor/u);
  assert.match(source, /MLPRegressor\(hidden_layer_sizes=\(32,\), max_iter=500, random_state=42\)/u);
  assert.throws(() => makeRegressionRun({ config: { algorithm: "mlp-regressor", hyperparameters: { hidden_layer_sizes: 101 } } }), /validated local preview contract/u);
  assert.throws(() => makeRegressionRun({ config: { algorithm: "mlp-regressor", hyperparameters: { hidden_layer_sizes: 32 }, n_samples: 251 } }), /validated local preview contract/u);
  assert.throws(() => makeRegressionRun({
    config: { algorithm: "mlp-regressor", hyperparameters: { hidden_layer_sizes: 100 }, n_samples: 250, resolution: 60 },
    input: { result: {
      grid: Array.from({ length: 60 }, () => Array(60).fill(0)), uncertainty_grid: null,
      points: { X: Array.from({ length: 250 }, () => [0, 0]), y: Array(250).fill(0) },
      algorithm: "mlp-regressor", cache_hit: false,
      grid_bounds: { x_min: -1, x_max: 1, y_min: -1, y_max: 1 },
    } },
  }), /validated local preview contract/u);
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
  assert.throws(() => makeRegressionRun({ config: { algorithm: "knn-regressor", hyperparameters: { n_neighbors: 31 } } }), /validated local preview contract/);
  assert.throws(() => makeRegressionRun({ config: { algorithm: "random-forest-regressor", hyperparameters: { n_estimators: 101 } } }), /validated local preview contract/);
  assert.throws(() => makeRegressionRun({ config: { algorithm: "knn-regressor", hyperparameters: { n_neighbors: 5 }, n_samples: 1000, resolution: 120 }, input: { result: {
    grid: Array.from({ length: 120 }, () => Array(120).fill(1)),
    points: { X: Array.from({ length: 1000 }, () => [0, 0]), y: Array(1000).fill(0) },
    algorithm: "knn-regressor", cache_hit: false, grid_bounds: { x_min: -1, x_max: 1, y_min: -1, y_max: 1 },
  } } }), /validated local preview contract/);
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

test("dimensionality-reduction runs save, compare by pairwise-distance ranks, replay and export", () => {
  const baseline = makeDimReductionRun();
  const candidate = makeDimReductionRun({ algorithm: "tsne", hyperparameters: { perplexity: 5 } });
  assert.equal(baseline.config.family, "dim-reduction");
  const comparison = compareGuestRuns(baseline, candidate);
  assert.equal(comparison.compatible, true);
  assert.equal(comparison.grid_change_label, "embedding-distance-rank-correlation");
  assert.equal(Number.isFinite(comparison.embedding_distance_rank_correlation), true);
  assert.equal(comparison.mean_absolute_grid_change, null);
  assert.match(guestRunGridCsv(baseline), /feature_1,feature_2,label,embedding_1,embedding_2/);
  assert.match(guestRunRowsCsv(baseline), /feature_1,feature_2,target/);
  assert.match(guestRunPythonSource(baseline), /StandardScaler\(\)\.fit_transform\(X\)/);
  assert.match(guestRunPythonSource(baseline), /Pairwise-distance rank correlation/i);
  assert.doesNotMatch(guestRunPythonSource(baseline), /from scipy/);
  assert.match(guestRunNotebook(baseline), /Reproduce a Confluence guest run/);
  assert.equal(guestRunRequestMatchesConfig(baseline.config, {
    algorithm: "pca", dataset: "built-in moons",
    request: { hyperparameters: {}, noise: 0.1, n_samples: 12, resolution: 10, n_components: 2 },
  }), true);
  assert.throws(() => createGuestRunSnapshot({ ...baseline, result: { ...baseline.result, embedding: baseline.result.embedding.slice(1) } }), /embedding rows/);
  assert.throws(() => createGuestRunSnapshot({ ...baseline, result: { ...baseline.result, info: { ...baseline.result.info, explained_variance: [0.8, 0.3] } } }), /Explained-variance ratios/);
  assert.throws(() => createGuestRunSnapshot({ ...baseline, result: { ...baseline.result, info: { ...baseline.result.info, components: [[1, 0], [1, 0]] } } }), /orthonormal/);
  const differentRows = makeDimReductionRun({ input: { result: { ...baseline.result, points: { ...baseline.result.points, X: baseline.result.points.X.map(([x, y]) => [x + 1, y]) } } } });
  assert.equal(compareGuestRuns(baseline, differentRows).compatible, false);
});

test("local K-Means snapshots export labels and compare partitions independent of cluster IDs", () => {
  const baseline = makeClusteringRun();
  const permuted = makeClusteringRun({ labels: baseline.result.metrics.sample_cluster_labels.map((label) => [2, 0, 1][label]) });
  const comparison = compareGuestRuns(baseline, permuted);
  assert.equal(comparison.compatible, true);
  assert.equal(comparison.grid_change_label, "adjusted-rand-index");
  assert.equal(comparison.adjusted_rand_index, 1);
  assert.match(guestRunRowsCsv(baseline), /source_class_label,cluster_label/);
  assert.match(guestRunGridCsv(baseline), /x,y,cluster_label/);
  assert.match(guestRunPythonSource(baseline), /adjusted_rand_score/);
  assert.match(guestRunNotebook(baseline), /not a quality score/i);
  assert.equal(guestRunRequestMatchesConfig(baseline.config, {
    algorithm: "kmeans", dataset: "synthetic blobs",
    request: { hyperparameters: { n_clusters: 3 }, noise: 0.5, n_samples: 12, resolution: 10 },
  }), true);
  assert.throws(() => createGuestRunSnapshot({ ...baseline, result: { ...baseline.result, label_grid: baseline.result.label_grid.map((row) => row.map(() => 3)) } }), /bounded local clustering run/);
  assert.throws(() => createGuestRunSnapshot({ ...baseline, result: { ...baseline.result, metrics: { ...baseline.result.metrics, silhouette: 1.2 } } }), /metrics/);
  assert.throws(() => createGuestRunSnapshot({ ...baseline, result: { ...baseline.result, viz_metadata: { ...baseline.result.viz_metadata, pca_applied: true } } }), /visualization metadata/);
});

test("multiclass local clustering snapshots preserve built-in dataset identity and encoded source labels", () => {
  const sourceLabels = Array.from({ length: 12 }, (_, index) => index % 3);
  const baseline = makeClusteringRun({ config: { dataset_name: "blobs-3class" }, sourceLabels });
  const candidate = makeClusteringRun({ config: { dataset_name: "blobs-3class", hyperparameters: { n_clusters: 2 } }, sourceLabels, clusterCount: 2 });
  assert.equal(baseline.config.dataset_name, "blobs-3class");
  assert.equal(compareGuestRuns(baseline, candidate).compatible, true);
  assert.equal(compareGuestRuns(baseline, makeClusteringRun({ config: { dataset_name: "wine" }, sourceLabels })).compatible, false);
  assert.match(guestRunRowsCsv(baseline), /^feature_1,feature_2,source_class_label,cluster_label/u);
  assert.match(guestRunPythonSource(baseline), /dataset: blobs-3class/u);
  assert.equal(guestRunRequestMatchesConfig(baseline.config, {
    algorithm: "kmeans", dataset: "built-in blobs-3class",
    request: { hyperparameters: { n_clusters: 3 }, noise: 0.5, n_samples: 12, resolution: 10 },
  }), true);
  assert.equal(guestRunRequestMatchesConfig(makeClusteringRun().config, {
    algorithm: "kmeans", dataset: "synthetic blobs",
    request: { hyperparameters: { n_clusters: 3 }, noise: 0.5, n_samples: 12, resolution: 10 },
  }), true, "previously saved blobs provenance remains eligible for replay/save matching");
  assert.throws(() => createGuestRunSnapshot({ ...baseline, result: {
    ...baseline.result,
    points: { ...baseline.result.points, y: baseline.result.points.y.map((label, index) => index === 0 ? 3 : label) },
  } }), /bounded local clustering run/u);
});

test("guest run snapshots preserve bounded DBSCAN noise and surrogate-grid semantics", () => {
  const base = makeClusteringRun();
  const dbscan = makeClusteringRun({
    config: { algorithm: "dbscan", hyperparameters: { eps: 0.5, min_samples: 5 } },
    input: { result: {
      ...base.result, algorithm: "dbscan",
      label_grid: Array.from({ length: 10 }, () => Array.from({ length: 10 }, () => -1)),
      metrics: { grid_assignment: "5-nearest-neighbor surrogate; DBSCAN noise is treated as a label", sample_cluster_labels: Array.from({ length: 12 }, (_, index) => index % 2 ? -1 : 0) },
      viz_metadata: { ...base.result.viz_metadata, scaled: false },
    } },
  });
  assert.equal(dbscan.config.algorithm, "dbscan");
  assert.equal(dbscan.result.metrics.grid_assignment, "5-nearest-neighbor surrogate; DBSCAN noise is treated as a label");
  assert.ok(dbscan.result.metrics.sample_cluster_labels.includes(-1));
  const source = guestRunPythonSource(dbscan);
  assert.match(source, /from sklearn\.cluster import DBSCAN/u);
  assert.match(source, /KNeighborsClassifier\(n_neighbors=5\)/u);
  assert.match(source, /Grid assignment semantics: 5-nearest-neighbor surrogate; DBSCAN noise is treated as a label/u);
  const comparison = compareGuestRuns(base, dbscan);
  assert.equal(comparison.compatible, true);
  assert.equal(comparison.grid_change_label, "adjusted-rand-index");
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

test("uploaded CSV snapshots retain mapped rows and export the recorded scaler pipeline", () => {
  const run = makeUploadedRun();
  const rows = guestRunRowsCsv(run);
  const source = guestRunPythonSource(run);
  assert.equal(run.source_data.X.length, 10);
  assert.match(rows, /^feature one,"feature, two",class\n/);
  assert.match(rows, /"negative"|negative/);
  assert.match(guestRunGridCsv(run), /^feature one_standardized,"feature, two_standardized",probability\n/);
  assert.match(source, /X_raw = np\.asarray/);
  assert.match(source, /StandardScaler\(\)\.fit_transform\(X_raw\)/);
  assert.match(source, /X = StandardScaler\(\)\.fit_transform\(X\)/);
  assert.match(source, /rtol=1e-7, atol=1e-8/);
  assert.match(guestRunNotebook(run), /reapplies the recorded StandardScaler pipeline/);
});

test("uploaded multiclass exports identify the prediction grid as class indices", () => {
  const run = makeUploadedRun({ classNames: ["blue", "green", "red"], algorithm: "decision-tree" });
  assert.match(guestRunGridCsv(run), /^feature one_standardized,"feature, two_standardized",predicted_class_index\n/);
  assert.match(guestRunPythonSource(run), /model\.classes_\[np\.argmax\(model\.predict_proba\(grid_points\), axis=1\)\]/);
  assert.throws(() => createGuestRunSnapshot({
    config: run.config,
    result: run.result,
    provenance: run.provenance,
  }), /source rows do not match/);
  assert.throws(() => createGuestRunSnapshot({
    config: run.config,
    result: { ...run.result, points: { ...run.result.points, y: Array.from({ length: 10 }, () => 0) } },
    provenance: run.provenance,
    source_data: { ...run.source_data, y: Array.from({ length: 10 }, () => 0) },
  }), /source rows do not match/);
  assert.throws(() => createGuestRunSnapshot({
    config: run.config,
    result: run.result,
    provenance: run.provenance,
    source_data: { ...run.source_data, row_ids: run.source_data.row_ids.map((rowId, index) => index === 0 ? `${run.config.source_sha256}:10` : rowId) },
  }), /source rows do not match/);
});

test("uploaded multiclass GaussianNB snapshots retain class-index grid semantics", () => {
  const run = makeUploadedRun({ classNames: ["blue", "green", "red"], algorithm: "gaussian-nb" });
  assert.equal(run.config.algorithm, "gaussian-nb");
  assert.match(guestRunGridCsv(run), /^feature one_standardized,"feature, two_standardized",predicted_class_index\n/);
});

test("uploaded CSV provenance mapping is unambiguous when column names contain separators", () => {
  const first = { source_sha256: "c".repeat(64), feature_names: ["a:b", "c"], target_name: "d" };
  const second = { source_sha256: "c".repeat(64), feature_names: ["a", "b:c"], target_name: "d" };
  assert.notEqual(guestUploadedCsvEvidenceDataset(first), guestUploadedCsvEvidenceDataset(second));
});

test("uploaded CSV manifest preserves source and excluded row counts", () => {
  const run = makeUploadedRun();
  const config = { ...run.config, source_row_count: 14, excluded_row_count: 4 };
  assert.equal(createGuestRunSnapshot({ config, result: run.result, provenance: run.provenance, source_data: run.source_data }).config.excluded_row_count, 4);
  assert.throws(() => createGuestRunSnapshot({ config: { ...config, excluded_row_count: 3 }, result: run.result, provenance: run.provenance, source_data: run.source_data }), /configuration|mapping metadata/);
});

test("hand-drawn classification runs retain exact points through save, export, replay identity and comparison", () => {
  const source_X = Array.from({ length: 10 }, (_, index) => [-4.5 + index, index % 2 ? 3 : -3]);
  const source_y = Array.from({ length: 10 }, (_, index) => index % 2);
  const standardized = (rows) => {
    const means = [0, 1].map((column) => rows.reduce((sum, row) => sum + row[column], 0) / rows.length);
    const scales = [0, 1].map((column) => Math.sqrt(rows.reduce((sum, row) => sum + (row[column] - means[column]) ** 2, 0) / rows.length) || 1);
    return rows.map((row) => row.map((value, column) => (value - means[column]) / scales[column]));
  };
  const config = {
    family: "classification", algorithm: "logistic-regression", dataset_name: "custom-points",
    hyperparameters: { C: 1 }, noise: 0, n_samples: 10, resolution: 20, seed: 42,
    source_X, source_y, feature_names: ["Feature 1", "Feature 2"], class_names: ["Blue class", "Red class"],
  };
  const result = {
    grid: Array.from({ length: 20 }, () => Array(20).fill(0.5)), contour_lines: [], algorithm: config.algorithm, cache_hit: false,
    points: { X: standardized(source_X), y: source_y },
    grid_bounds: { x_min: -2, x_max: 2, y_min: -2, y_max: 2 },
    viz_metadata: { original_features: 2, displayed_dimensions: 2, scaled: true, pca_applied: false,
      explained_variance_ratio: null, total_variance_explained: null, feature_names: config.feature_names, class_names: config.class_names },
  };
  const run = createGuestRunSnapshot({ config, result, provenance: makeRun().provenance });
  assert.equal(run.config.dataset_name, "custom-points");
  assert.equal(run.config.source_X[0][0], source_X[0][0]);
  assert.match(guestRunRowsCsv(run).split("\n")[0], /^Feature 1,Feature 2,class$/u);
  assert.match(guestRunRowsCsv(run), /-4\.5,-3,Blue class/u);
  assert.match(guestRunPythonSource(run), /X_raw = np\.asarray\(/u);
  assert.match(guestRunPythonSource(run), /StandardScaler\(\)\.fit_transform\(X_raw\)/u);
  assert.throws(() => createGuestRunSnapshot({ config, result: { ...result, points: { ...result.points, X: result.points.X.map((point, index) => index === 0 ? [point[0] + 0.01, point[1]] : point) } }, provenance: makeRun().provenance }), /transformed feature metadata/u);
  assert.equal(guestRunRequestMatchesConfig(config, {
    algorithm: config.algorithm, dataset: guestCustomPointsEvidenceDataset(config),
    request: { hyperparameters: config.hyperparameters, noise: 0, n_samples: 10, resolution: 20 },
  }), true);
  const changedSource = source_X.map((point, index) => index === 0 ? [-4, 3] : point);
  const changedPoints = createGuestRunSnapshot({ config: { ...config, source_X: changedSource }, result: { ...result, points: { ...result.points, X: standardized(changedSource) } }, provenance: makeRun().provenance });
  assert.equal(compareGuestRuns(run, changedPoints).compatible, false);
  assert.throws(() => createGuestRunSnapshot({ config: { ...config, source_y: source_y.map(() => 0) }, result, provenance: makeRun().provenance }), /hand-drawn classification source/u);
});

test("uploaded row CSV neutralizes spreadsheet formulas in mapped labels", () => {
  const run = makeUploadedRun({ classNames: ["  =SUM(1,1)", "positive"] });
  assert.match(guestRunRowsCsv(run), /'  =SUM\(1,1\)/);
});

test("replacing or clearing a local CSV invalidates active app work before parsing the next file", () => {
  const appSource = fs.readFileSync(path.join(__dirname, "../src/components/lab/ExperimentView.tsx"), "utf8");
  const uploadSource = fs.readFileSync(path.join(__dirname, "../src/components/controls/UploadPanel.tsx"), "utf8");
  assert.match(appSource, /const clearUploadedCsv = useCallback\(\(resetSource = true\) => \{[\s\S]*?resultGenerationRef\.current\+\+/);
  assert.match(appSource, /cancelLocalRequest\(localRequestRef\.current\)/);
  assert.match(appSource, /<UploadPanel onDatasetReady=\{handleUploadedDatasetReady\} onClear=\{\(\) => clearUploadedCsv\(\)\} onStartRead=\{handleCsvHandoffReadStart\}/);
  assert.match(uploadSource, /setFile\(null\);\s*onStartRead\?\.\(\);\s*try \{/);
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
  const experimentId = "123e4567-e89b-42d3-a456-426614174020";
  assert.equal(createGuestRunAnnotation(annotation.run_id, { notes: "", tags: [], experiment_id: experimentId }).experiment_id, experimentId);
  assert.equal(createGuestRunAnnotation(annotation.run_id, { notes: "", tags: [], project_id: "123e4567-e89b-42d3-a456-426614174001" }).project_id, "123e4567-e89b-42d3-a456-426614174001");
  assert.equal(Number.isFinite(Date.parse(annotation.updated_at)), true);
  assert.throws(() => createGuestRunAnnotation("bad-id", { notes: "", tags: [] }), /Run notes must be/);
  assert.throws(() => createGuestRunAnnotation("123e4567-e89b-42d3-a456-426614174000", { notes: "n".repeat(2001), tags: [] }), /Run notes must be/);
  assert.throws(() => createGuestRunAnnotation("123e4567-e89b-42d3-a456-426614174000", { notes: "", tags: Array.from({ length: 11 }, (_, i) => `tag-${i}`) }), /Run notes must be/);
  assert.throws(() => createGuestRunAnnotation("123e4567-e89b-42d3-a456-426614174000", { notes: "", tags: ["tag,with,commas"] }), /Run notes must be/);
  assert.throws(() => createGuestRunAnnotation(annotation.run_id, { notes: "", tags: [], experiment_id: "bad-id" }), /Run notes must be/);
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

test("local experiment records are bounded, project-scoped, branchable, and included in workspace storage", () => {
  const parentId = "123e4567-e89b-42d3-a456-426614174020";
  const experiment = createGuestExperiment("default", "  Regularization study  ");
  const branch = createGuestExperiment("default", "Higher penalty", parentId);
  assert.equal(experiment.title, "Regularization study");
  assert.equal(experiment.project_id, "default");
  assert.equal(experiment.parent_experiment_id, null);
  assert.equal(experiment.baseline_run_id, null);
  assert.deepEqual(plainJson(experiment.tags), []);
  assert.equal(branch.parent_experiment_id, parentId);
  assert.match(experiment.id, /^[0-9a-f-]{36}$/i);
  assert.equal(Number.isFinite(Date.parse(experiment.created_at)), true);
  assert.equal(estimateGuestWorkspaceBytes([], [], [], [], [experiment]), Buffer.byteLength(JSON.stringify(experiment)));
  assert.equal(canAddGuestExperimentWithinBudget([], [], [], [], [], experiment), true);
  const atBudget = [{ schema_version: 1, run_id: "123e4567-e89b-42d3-a456-426614174021", notes: "x".repeat(10 * 1024 * 1024), tags: [], project_id: "default", updated_at: experiment.created_at }];
  assert.equal(canAddGuestExperimentWithinBudget([], atBudget, [], [], [], experiment), false);
  assert.throws(() => createGuestExperiment("bad-project", "Research"), /valid project/u);
  assert.throws(() => createGuestExperiment("default", "  "), /readable characters/u);
  assert.throws(() => createGuestExperiment("default", "x".repeat(81)), /readable characters/u);
  assert.throws(() => createGuestExperiment("default", "bad\nname"), /readable characters/u);
});

test("cloud experiment metadata sync preserves optimistic revisions and refuses local clobbering", () => {
  const experiment = createGuestExperiment("default", "Baseline");
  assert.equal(experiment.module_id, GUEST_RUN_CONFIG_MODULE_ID);
  assert.equal(experiment.cloud_revision, undefined);
  assert.match(source, /cloud_revision\?: number/u);
  assert.match(source, /cloud_synced_updated_at\?: string/u);
  assert.match(source, /function markGuestExperimentLocallyEdited[\s\S]*?delete updated\.cloud_synced_updated_at/u);
  assert.doesNotMatch(source.slice(source.indexOf("function markGuestExperimentLocallyEdited"), source.indexOf("export function createGuestExperimentManifest")), /delete updated\.cloud_revision/u);
  assert.match(source, /export async function markGuestExperimentCloudSynced\(experimentId: string, expectedUpdatedAt: string, cloudRevision: number\): Promise<boolean>/u);
  assert.match(source, /export async function importRemoteGuestExperiment\(value: unknown\)/u);
  assert.match(source, /current\.cloud_synced_updated_at !== current\.updated_at/u);
  assert.match(source, /const exactCurrentVersion = selected\.updated_at === expectedUpdatedAt/u);
  assert.match(source, /cloud_revision: cloudRevision/u);
  assert.match(source, /marked = exactCurrentVersion/u);
  assert.match(source, /remote\.revision < current\.cloud_revision/u);
  assert.match(source, /hasValidGuestExperimentParentChain\(imported, nextExperiments\)/u);
  assert.match(source, /Sync the matching local project before importing its experiment metadata/u);
  assert.match(source, /baseline_run_id: remote\.baseline_run_id/u);
  assert.match(source, /module_id: remote\.module_id/u);
  assert.match(source, /never includes run payloads/u);
  assert.doesNotMatch(source.slice(source.indexOf("export async function importRemoteGuestExperiment"), source.indexOf("export function createGuestExperiment(")), /\.put\(run|importGuestRunSnapshot|LAB_ARTIFACT_STORE_NAME\)\.put/u);
  assert.equal(typeof markGuestExperimentCloudSynced, "function");
  assert.equal(typeof importRemoteGuestExperiment, "function");
});

test("experiment metadata keeps the known module identity and normalizes only safe legacy records", () => {
  assert.match(source, /function normalizeStoredGuestExperiment\(value: unknown\): GuestExperiment \| null/u);
  assert.match(source, /item\.module_id !== undefined && item\.module_id !== GUEST_RUN_CONFIG_MODULE_ID/u);
  assert.match(source, /return \{ \.\.\.item, module_id: GUEST_RUN_CONFIG_MODULE_ID \}/u);
  assert.match(source, /input\.module_id !== GUEST_RUN_CONFIG_MODULE_ID/u,
    "remote metadata with an unknown module must be rejected");
  assert.match(source, /map\(normalizeStoredGuestExperiment\)/u,
    "list normalization adds the current classical workspace ID to valid legacy records");
  assert.match(source, /export interface RemoteGuestExperiment[\s\S]*?module_id: typeof GUEST_RUN_CONFIG_MODULE_ID/u);
  assert.match(source, /export interface GuestExperiment[\s\S]*?module_id: typeof GUEST_RUN_CONFIG_MODULE_ID/u);
});

test("cloud project metadata imports by stable ID without downloading run or artifact payloads", () => {
  assert.equal(typeof importRemoteGuestProject, "function");
  assert.match(source, /export async function importRemoteGuestProject\(value: unknown\): Promise<GuestProject>/u);
  const implementation = source.slice(source.indexOf("export async function importRemoteGuestProject"), source.indexOf("export async function renameGuestProject"));
  assert.match(implementation, /const allowed = new Set\(\["schema_version", "id", "name", "created_at"\]\)/u);
  assert.match(implementation, /!\/\^\[0-9a-f-\]\{36\}\$\/i\.test\(input\.id\)/u);
  assert.match(implementation, /input\.name\.length > 60/u);
  assert.match(implementation, /Date\.parse\(input\.created_at\)/u);
  assert.match(implementation, /sameId\.name !== project\.name \|\| sameId\.created_at !== project\.created_at/u);
  assert.match(implementation, /existing\.length >= GUEST_PROJECT_LIMIT/u);
  assert.match(implementation, /nameKey === "my experiments"/u);
  assert.match(implementation, /store\.add\(project\)/u);
  assert.match(implementation, /db\.transaction\(PROJECT_STORE_NAME, "readwrite"\)/u);
  assert.doesNotMatch(implementation, /objectStore\(STORE_NAME\)|LAB_ARTIFACT_STORE_NAME/u);
});

test("experiment manifests preserve scientific metadata while excluding local notes, sample values, and result tensors", () => {
  const experiment = createGuestExperiment("default", "private experiment title");
  const run = makeRun({ title: "private run title" });
  const annotation = createGuestRunAnnotation(run.id, {
    notes: "private run note", tags: ["private-tag"], project_id: "default", experiment_id: experiment.id,
  });
  const parentId = "123e4567-e89b-42d3-a456-426614174022";
  const manifest = createGuestExperimentManifest(
    { ...experiment, notes: "private experiment note", tags: ["private-experiment-tag"], baseline_run_id: run.id },
    [run], { [run.id]: annotation }, { [run.id]: createGuestRunLineage(run.id, parentId) },
  );
  assert.equal(manifest.artifact_type, "confluence-experiment-manifest");
  assert.equal(Object.hasOwn(manifest.experiment, "module_id"), false, "local module sync metadata does not change the established export manifest");
  assert.equal(manifest.experiment.baseline_run_id, run.id);
  assert.equal(manifest.runs.length, 1);
  assert.equal(manifest.runs[0].config.algorithm, run.config.algorithm);
  assert.deepEqual(plainJson(manifest.runs[0].output.shape), [10, 10]);
  assert.equal(manifest.runs[0].parent_run_id, parentId);
  const serialized = JSON.stringify(manifest);
  for (const privateValue of ["private run title", "private run note", "private-tag", "private experiment title", "private experiment note", "private-experiment-tag"]) {
    assert.equal(serialized.includes(privateValue), false);
  }
  assert.equal(Object.hasOwn(manifest.runs[0], "result"), false);
  assert.equal(Object.hasOwn(manifest.runs[0], "source_data"), false);
  assert.equal(manifest.runs[0].provenance.ml_core_sha256, run.provenance.ml_core_sha256);

  const uploaded = makeUploadedRun({ featureNames: ["private upload feature", "private upload feature 2"] });
  const uploadedAnnotation = createGuestRunAnnotation(uploaded.id, {
    notes: "", tags: [], project_id: "default", experiment_id: experiment.id,
  });
  const uploadedManifest = createGuestExperimentManifest(experiment, [uploaded], { [uploaded.id]: uploadedAnnotation }, {});
  const uploadedSerialized = JSON.stringify(uploadedManifest);
  assert.equal(uploadedSerialized.includes("private experiment title"), false);
  assert.equal(uploadedSerialized.includes("b".repeat(64)), false);
  assert.equal(uploadedSerialized.includes("private upload feature"), false);
  assert.equal(uploadedSerialized.includes("private upload feature 2"), false);
  assert.equal(uploadedSerialized.includes('"X"'), false);
  assert.equal(uploadedSerialized.includes('"y"'), false);
});

test("guest workspace exposes project experiment grouping and immutable run assignment controls", () => {
  const source = fs.readFileSync(path.join(__dirname, "../src/components/workspace/GuestRunWorkspace.tsx"), "utf8");
  const storageSource = fs.readFileSync(sourcePath, "utf8");
  assert.match(source, /id="guest-experiment-select"/u);
  assert.match(source, /saveGuestRun\([\s\S]*?experimentId \|\| null/u);
  assert.match(source, /setGuestRunExperiment\(run\.id, nextExperimentId \|\| null\)/u);
  assert.match(source, /setGuestExperimentBaseline\(activeExperiment\.id, baselineId\)/u);
  assert.match(source, /importGuestRunSnapshot\(snapshot, parentRunId, destination, experimentId \|\| null\)/u);
  assert.match(source, /parent_experiment_id &&/u);
  assert.match(storageSource, /canAddGuestExperimentWithinBudget\(runs, annotations, lineage, drafts, existing, experiment, labArtifacts\)/u);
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
  assert.equal(draft.schema_version, GUEST_RUN_DRAFT_SCHEMA_VERSION);
  assert.equal(draft.module_id, GUEST_RUN_CONFIG_MODULE_ID);
  assert.equal(draft.config_schema_version, GUEST_RUN_CONFIG_SCHEMA_VERSION);
  assert.equal(draft.parent_run_id, parentId);
  assert.equal(draft.project_id, "default");
  assert.equal(draft.title, "Try a deeper tree");
  assert.deepEqual(plainJson(draft.config), plainJson(makeRun().config));
  assert.equal("result" in draft, false);
  assert.throws(() => createGuestRunDraft({ ...makeRun().config, noise: Number.NaN }, "default", parentId, "Bad draft"), /validated local preview contract/);
  assert.throws(() => createGuestRunDraft(makeRun().config, "default", "missing-parent", "Bad draft"), /valid project, saved parent/);
});

test("guest draft config identity stays aligned with the executable module registry", () => {
  const module = LAB_MODULES.find((entry) => entry.id === GUEST_RUN_CONFIG_MODULE_ID);
  assert.ok(module, `module registry contains ${GUEST_RUN_CONFIG_MODULE_ID}`);
  assert.equal(module.capabilities.configSchemaVersion, GUEST_RUN_CONFIG_SCHEMA_VERSION);
});

test("legacy guest config drafts migrate with explicit module/schema identity without mutating snapshots", () => {
  const legacy = {
    schema_version: 1,
    id: "123e4567-e89b-42d3-a456-426614174010",
    project_id: "default",
    parent_run_id: "123e4567-e89b-42d3-a456-426614174011",
    title: "Legacy draft",
    config: makeRun().config,
    created_at: "2026-12-01T00:00:00.000Z",
    updated_at: "2026-12-02T00:00:00.000Z",
  };
  const immutableSnapshot = Object.freeze(plainJson(makeRun()));
  const before = plainJson(immutableSnapshot);
  const migrated = migrateGuestRunDraftRecord(legacy);
  assert.equal(migrated.status, "ready");
  assert.equal(migrated.migrated, true);
  assert.equal(migrated.draft.schema_version, GUEST_RUN_DRAFT_SCHEMA_VERSION);
  assert.equal(migrated.draft.module_id, GUEST_RUN_CONFIG_MODULE_ID);
  assert.equal(migrated.draft.config_schema_version, GUEST_RUN_CONFIG_SCHEMA_VERSION);
  assert.deepEqual(plainJson(migrated.draft.config), plainJson(legacy.config));
  assert.equal("result" in migrated.draft, false);
  assert.deepEqual(plainJson(immutableSnapshot), before);
  assert.equal(legacy.schema_version, 1, "normalization must not mutate the stored legacy payload");
});

test("unsupported guest drafts remain intact and identify why they cannot be edited", () => {
  const future = {
    schema_version: 3,
    id: "123e4567-e89b-42d3-a456-426614174012",
    title: "Future lab draft",
    config: { private: "local payload" },
  };
  const result = migrateGuestRunDraftRecord(future);
  assert.equal(result.status, "unsupported");
  assert.match(result.recovery.reason, /unknown workspace schema version/u);
  assert.equal(result.recovery.raw, future, "recovery exposes the unchanged original payload");
  assert.equal(migrateGuestRunDraftRecord({ ...future, schema_version: 2, module_id: "unknown-lab", config_schema_version: 1 }).status, "unsupported");
  assert.equal(migrateGuestRunDraftRecord({ ...future, schema_version: 2, module_id: GUEST_RUN_CONFIG_MODULE_ID, config_schema_version: 99 }).status, "unsupported");
});

test("draft migration writes only normalized draft records and exposes unsupported records for recovery", () => {
  const listing = source.slice(source.indexOf("export async function listGuestRunDrafts"), source.indexOf("export async function saveGuestRunDraft"));
  assert.match(listing, /db\.transaction\(\[DRAFT_STORE_NAME, STORE_NAME, ANNOTATION_STORE_NAME\], "readwrite"\)/u);
  assert.match(listing, /tx\.objectStore\(DRAFT_STORE_NAME\)\.put\(draft\)/u);
  assert.doesNotMatch(listing, /objectStore\((?:STORE_NAME|ANNOTATION_STORE_NAME)\)\.put/u);
  assert.match(source, /export async function listGuestRunDraftRecoveryRecords/u);
  assert.match(source, /raw: value/u);
  const recovery = source.slice(source.indexOf("export async function listGuestRunDraftRecoveryRecords"), source.indexOf("export async function saveGuestRunDraft"));
  assert.match(recovery, /db\.transaction\(\[DRAFT_STORE_NAME, STORE_NAME, ANNOTATION_STORE_NAME\], "readonly"\)/u);
  assert.match(recovery, /The saved parent run is missing from this workspace/u);
  assert.match(recovery, /The saved parent run belongs to a different project/u);
  assert.match(recovery, /raw: record/u);
});

test("guest workspace quota includes saved draft metadata", () => {
  const draft = createGuestRunDraft(makeRun().config, "default", "123e4567-e89b-42d3-a456-426614174010", "Local draft");
  assert.equal(estimateGuestWorkspaceBytes([], [], [], []), 0);
  assert.equal(estimateGuestWorkspaceBytes([], [], [], [draft]), Buffer.byteLength(JSON.stringify(draft)));
});

test("full guest workspace reset clears every local store in one transaction", () => {
  const resetImplementation = source.slice(source.indexOf("export async function clearGuestWorkspace"), source.indexOf("export function compareGuestRuns", source.indexOf("export async function clearGuestWorkspace")));
  assert.match(resetImplementation, /db\.transaction\(\[[\s\S]*?PROJECT_STORE_NAME[\s\S]*?SYNC_OUTBOX_STORE_NAME[\s\S]*?LAB_ARTIFACT_STORE_NAME[\s\S]*?\], "readwrite"\)/u);
  assert.match(resetImplementation, /for \(const storeName of \[[\s\S]*?LAB_ARTIFACT_STORE_NAME[\s\S]*?\]\)\s*\{\s*tx\.objectStore\(storeName\)\.clear\(\);/u);
  for (const storeName of ["STORE_NAME", "ANNOTATION_STORE_NAME", "WORKSPACE_STORE_NAME", "PROJECT_STORE_NAME", "LINEAGE_STORE_NAME", "DRAFT_STORE_NAME", "SYNC_OUTBOX_STORE_NAME", "EXPERIMENT_STORE_NAME", "LAB_ARTIFACT_STORE_NAME"]) {
    assert.match(resetImplementation, new RegExp(`\\b${storeName}\\b`, "u"));
  }
});
