const assert = require("node:assert/strict");
const { readFileSync } = require("node:fs");
const { resolve } = require("node:path");
const test = require("node:test");
const { runInNewContext } = require("node:vm");
const { webcrypto } = require("node:crypto");

const workerPath = resolve(__dirname, "../public/workers/ml-core.worker.js");
const wheelPath = resolve(__dirname, "../public/ml-core/v0.1.18/confluence_ml_core-0.1.18-py3-none-any.whl");
const source = readFileSync(workerPath, "utf8");

async function waitForComputationCount(harness, expected) {
  const deadline = Date.now() + 1_000;
  while (harness.computationCount < expected && Date.now() < deadline) {
    await new Promise((resolve) => setTimeout(resolve, 2));
  }
  assert.equal(harness.computationCount, expected);
}

function createHarness() {
  const messages = [];
  const pythonRuns = [];
  const packageLoads = [];
  let blockComputations = false;
  let releaseBlockedComputations = [];
  let computationCount = 0;
  let fetchCount = 0;
  let importCount = 0;
  let request = null;
  const pyodide = {
    FS: { writeFile() {} },
    globals: {
      set(name, value) { if (name === "confluence_request_json") request = JSON.parse(value); },
      delete() {},
    },
    async loadPackage(packages) { packageLoads.push([...packages]); },
    runPython(code) {
      if (code.includes("sys.version")) return "3.12.7";
      if (code.includes("sklearn.__version__")) return "1.6.1";
      if (code.includes("skimage.__version__")) return "0.25.0";
      if (code.includes("numpy.__version__")) return "2.0.2";
      throw new Error(`Unexpected synchronous Python query: ${code}`);
    },
    async runPythonAsync(code) {
      pythonRuns.push(code);
      if (code.includes("sys.path.insert")) return "";
      computationCount += 1;
      if (blockComputations) {
        await new Promise((resolve) => releaseBlockedComputations.push(resolve));
      }
      let result = request.operation === "autopsy" ? {
          schema_version: 1,
          provenance: { engine: "Pyodide Web Worker", model_class: "DecisionTreeClassifier", python_version: "3.12.7", numpy_version: "2.0.2", scikit_learn_version: "1.6.1", computed_at: "2026-11-30T00:00:00+00:00" },
          config: { algorithm: request.algorithm, dataset_name: request.dataset_name, hyperparameters: request.hyperparameters, effective_hyperparameters: request.hyperparameters, noise: request.noise, n_samples: request.n_samples, requested_n_samples: request.n_samples, test_fraction: request.test_fraction, random_state: request.random_state },
          split: { strategy: "stratified random holdout", train_size: 75, test_size: 25, test_fraction: request.test_fraction, random_state: request.random_state, note: "Training rows only." },
          feature_names: ["Feature 1", "Feature 2"],
          metrics: { accuracy: 0.8, balanced_accuracy: 0.8, errors: 5, total: 25, per_class: [], confusion_matrix: [[10, 2], [3, 10]] },
          failures: [], failure_count: 5, returned_failure_count: 0, truncated: true, limitations: [],
        } : request.operation === "permutation" ? {
          scoring: request.scoring, baseline_score: 0.8, n_repeats: request.n_repeats, random_state: request.random_state,
          test_fraction: 0.25, split: "stratified holdout", n_train: 75, n_test: 25,
          features: [{ feature: "Feature 1", feature_index: 0, importance_mean: 0.2, importance_repeat_std: 0.01, importance_repeats: [0.19, 0.21] }],
          repeat_std_note: "Standard deviation across permutation repeats; not a confidence interval.", limitations: ["Not causal."],
        } : request.operation === "calibration" ? { schema_version: 1, positive_class: 1, n_train: 75, n_test: 25, test_fraction: 0.25, random_state: 42, n_bins: request.n_bins, brier_score: 0.12, log_loss: 0.38, bins: [{ lower: 0, upper: 1, count: 25, mean_confidence: 0.7, observed_positive_rate: 0.68 }], holdout_scores: [{ probability: 0.7, is_positive: true }], score_semantics: "raw_model_probabilities_uncalibrated", calibrator_fitted: false, limitations: ["No calibration map fitted."] } : request.operation === "fairness" ? { schema_version: 1, positive_class: 1, n_train: 120, n_test: 40, test_fraction: 0.25, random_state: 42, group_feature_index: request.group_feature === "feature-1" ? 0 : 1, group_feature: request.group_feature === "feature-1" ? "Feature 1" : "Feature 2", group_quantile: request.group_quantile, group_cutoff: 0.2, group_labels: ["Feature slice below cutoff", "Feature slice at or above cutoff"], group_train_counts: [60, 60], holdout_scores: [{ probability: 0.7, is_positive: true, group_code: 0 }, { probability: 0.3, is_positive: false, group_code: 1 }], limitations: ["Groups are not sensitive or protected groups."] } : request.operation === "regression" ? {
          grid: [[0.25, 0.75], [-0.25, -0.75]],
          uncertainty_grid: null,
          points: { X: [[-1, -1], [1, 1]], y: [0.2, -0.2] },
          algorithm: request.algorithm,
          cache_hit: false,
          grid_bounds: { x_min: -2, x_max: 2, y_min: -2, y_max: 2 },
          viz_metadata: { original_features: 2, displayed_dimensions: 2, scaled: true, pca_applied: false, explained_variance_ratio: null, total_variance_explained: null },
        } : request.algorithm === "kmeans" ? {
          label_grid: [[0, 1], [1, 0]],
          points: { X: [[0, 0], [1, 1]], y: [0, 1] },
          algorithm: "kmeans",
          metrics: { grid_assignment: "estimator predict()", inertia: 1.25 },
          cache_hit: false,
          grid_bounds: { x_min: -1, x_max: 1, y_min: -1, y_max: 1 },
          viz_metadata: { original_features: 2, displayed_dimensions: 2, scaled: true, pca_applied: false, explained_variance_ratio: null, total_variance_explained: null, class_names: ["Class 0", "Class 1"] },
        } : {
          grid: [[0.1, 0.9], [0.2, 0.8]],
          contour_lines: [[[0, 1], [1, 1]]],
          points: { X: [[0, 0], [1, 1]], y: [0, 1] },
          algorithm: request.algorithm,
          cache_hit: false,
          grid_bounds: { x_min: -1, x_max: 1, y_min: -1, y_max: 1 },
          viz_metadata: { original_features: 2, displayed_dimensions: 2, scaled: true, pca_applied: false, explained_variance_ratio: null, total_variance_explained: null, class_names: ["Class 0", "Class 1"] },
        };
      if (request.operation === "robustness") result = {
        schema_version: 1, positive_class: 1, n_train: 120, n_baseline: 40, n_shifted: 40,
        test_fraction: 0.25, random_state: 42, shift_kind: request.shift_kind,
        shift_feature_index: request.shift_feature === "feature-1" ? 0 : 1,
        shift_feature: request.shift_feature === "feature-1" ? "Feature 1" : "Feature 2",
        shift_value: request.shift_kind === "covariate" ? request.shift_value : null,
        requested_positive_prevalence: request.shift_kind === "label" ? request.positive_prevalence : null,
        baseline_positive_prevalence: 0.5,
        shifted_positive_prevalence: request.shift_kind === "label" ? request.positive_prevalence : 0.5,
        baseline_scores: [{ probability: 0.7, is_positive: true }, { probability: 0.3, is_positive: false }],
        shifted_scores: [{ probability: 0.8, is_positive: true }, { probability: 0.2, is_positive: false }],
        feature_distributions: request.shift_kind === "covariate" ? [{ feature: "Feature 1", feature_index: 0, training_quantile_edges: [-1, 0, 1], baseline_counts: [10, 20, 10, 0], shifted_counts: [4, 12, 16, 8], psi: 0.2, pseudocount: 0.5 }] : [],
        limitations: ["Synthetic demonstration only."],
      };
      if (request.operation === "uploaded-classification") return JSON.stringify({
        grid: [[0.2, 0.8], [0.1, 0.9]], contour_lines: [[[0.5, 0.5]], [[1.5, 0.5]]],
        points: { X: request.X, y: request.y }, algorithm: request.algorithm, cache_hit: false,
        grid_bounds: { x_min: -2, x_max: 2, y_min: -2, y_max: 2 },
        viz_metadata: { original_features: 2, displayed_dimensions: 2, scaled: true, pca_applied: false, class_names: request.class_names },
      });
      if (request.operation === "pipeline") result = {
        schema_version: 1,
        config: { dataset_kind: request.dataset_kind, n_samples: request.n_samples, n_features: request.n_features, scaler: request.scaler, select_features: request.select_features, pca_components: request.pca_components, classifier: request.classifier, hyperparameters: request.hyperparameters, leakage: request.leakage, random_state: 42 },
        split: { strategy: "stratified random holdout", n_train: 120, n_test: 40, test_fraction: 0.25, random_state: 42, train_indices: [0, 1], test_indices: [2, 3] },
        input_schema: { feature_names: ["numeric_1", "region"], numeric_features: [0], categorical_features: [1], target_name: "class", class_counts: [80, 80], missing_cells: 12 },
        nodes: [{ id: "preprocess", label: "Impute · scale · encode", status: "fit", fit_scope: request.leakage ? "all rows before split (intentional leakage)" : "training rows only", fit_rows: request.leakage ? 160 : 120, input_columns: ["numeric_1", "region"], output_columns: ["numeric_1", "region_east"], output_rows: 160 }],
        selected_features: ["numeric_1"], model_features: ["numeric_1"],
        preprocess_distribution: { feature: "numeric_1", before: { count: 120, mean: 0, std: 1, edges: [-1, 0, 1], counts: [40, 40] }, after: { count: 120, mean: 0, std: 1, edges: [-1, 0, 1], counts: [40, 40] } },
        raw_preview_columns: ["numeric_1", "region", "class"], raw_preview: [[0.1, "east", 1]],
        preprocessed_preview_columns: ["numeric_1", "region_east"], preprocessed_preview: [[0.1, 1]],
        final_preview_columns: ["numeric_1"], final_preview: [[0.1]],
        train_metrics: { accuracy: 0.8, balanced_accuracy: 0.8, confusion_matrix: [[48, 12], [12, 48]], scores: [{ probability: 0.8, is_positive: true }, { probability: 0.2, is_positive: false }] },
        test_metrics: { accuracy: 0.75, balanced_accuracy: 0.75, confusion_matrix: [[30, 10], [10, 30]], scores: [{ probability: 0.7, is_positive: true }, { probability: 0.3, is_positive: false }] },
        leakage_warning: request.leakage ? "Invalid leaked test evidence." : null,
        python_example: "Pipeline([preprocessor, SelectKBest, classifier])",
        provenance: { engine: "shared scikit-learn Pipeline", seed: 42, class_order: [0, 1] },
        limitations: ["Synthetic teaching fixture."],
      };
      if (["autopsy", "permutation", "calibration", "fairness", "robustness", "pipeline", "regression"].includes(request.operation)) return JSON.stringify(result);
      return JSON.stringify({
        result,
        provenance: { engine: "Pyodide Web Worker", pyodide_version: "0.27.7", python_version: "3.12.7", scikit_learn_version: "1.6.1", scikit_image_version: request.algorithm === "kmeans" || ["autopsy", "permutation", "calibration", "fairness", "robustness", "pipeline", "regression"].includes(request.operation) ? null : "0.25.0", numpy_version: "2.0.2", seed: 42, ml_core_sha256: "a818ec2e5b9555480c69ca9717366f4dc6b5895545f78f02354e7788e2ad9101" },
      });
    },
  };
  const self = {
    crypto: webcrypto,
    postMessage(message) { messages.push(message); },
    loadPyodide: async () => pyodide,
  };
  const context = {
    self,
    console,
    Uint8Array,
    fetch: async () => {
      fetchCount += 1;
      const bytes = readFileSync(wheelPath);
      return new Response(bytes, { status: 200, headers: { "content-length": String(bytes.length) } });
    },
    importScripts() { importCount += 1; },
    Response,
  };
  runInNewContext(source, context, { filename: workerPath });
  return {
    self,
    messages,
    pythonRuns,
    packageLoads,
    dispatch(data) {
      if (data.protocol_version === undefined) data.protocol_version = 1;
      if (data.sequence === undefined) data.sequence = 0;
      context.messageJson = JSON.stringify(data);
      return runInNewContext("self.onmessage({ data: JSON.parse(messageJson) })", context);
    },
    get fetchCount() { return fetchCount; },
    get importCount() { return importCount; },
    get computationCount() { return computationCount; },
    blockComputations() { blockComputations = true; },
    releaseComputations() {
      blockComputations = false;
      for (const resolve of releaseBlockedComputations.splice(0)) resolve();
    },
  };
}

test("K-Means request reaches the shared Python core and returns the clustering contract", async () => {
  const harness = createHarness();
  await harness.dispatch({
    type: "run",
    request_id: 1,
    request: {
      algorithm: "kmeans", dataset_name: "blobs", hyperparameters: { n_clusters: 3 },
      noise: 0.5, n_samples: 100, resolution: 24,
    },
  });
  const result = harness.messages.find((message) => message.type === "result");
  assert.ok(result);
  assert.equal(result.protocol_version, 1);
  assert.equal(result.request_id, 1);
  assert.ok(Number.isInteger(result.sequence) && result.sequence > 0);
  assert.equal(result.result.algorithm, "kmeans");
  assert.equal(result.result.label_grid.length, 2);
  assert.equal(result.result.metrics.grid_assignment, "estimator predict()");
  assert.equal(result.provenance.ml_core_sha256, "a818ec2e5b9555480c69ca9717366f4dc6b5895545f78f02354e7788e2ad9101");
  assert.equal(harness.fetchCount, 1);
  assert.equal(harness.importCount, 1);
  assert.deepEqual(harness.packageLoads, [["scikit-learn"]]);
  const computeCode = harness.pythonRuns.find((code) => code.includes("fit_kmeans_visualization"));
  assert.ok(computeCode, "worker dispatches to the reusable K-Means core");
  assert.match(computeCode, /StandardScaler\(\)\.fit_transform\(X\)/);
});

test("local permutation importance delegates to the shared held-out Python implementation", async () => {
  const harness = createHarness();
  await harness.dispatch({ type: "run", request_id: 80, request: {
    operation: "permutation", algorithm: "logistic-regression", dataset_name: "blobs",
    hyperparameters: { C: 1 }, noise: 0.3, n_samples: 100,
    scoring: "balanced_accuracy", n_repeats: 3, random_state: 42,
  } });
  const result = harness.messages.find((message) => message.request_id === 80 && message.type === "result");
  assert.ok(result);
  assert.equal(result.result.scoring, "balanced_accuracy");
  assert.equal(result.result.n_repeats, 3);
  assert.equal(result.result.features[0].importance_mean, 0.2);
  assert.equal(result.provenance.scikit_image_version, null);
  assert.deepEqual(harness.packageLoads, [["scikit-learn"]]);
  const computeCode = harness.pythonRuns.find((code) => code.includes("held_out_permutation_importance"));
  assert.ok(computeCode, "worker dispatches to the existing shared Python permutation implementation");
  assert.match(computeCode, /n_repeats=request\["n_repeats"\]/);
  assert.match(computeCode, /random_state=request\["random_state"\]/);
});

test("local calibration diagnostics delegate to shared raw-probability Python implementation", async () => {
  const harness = createHarness();
  await harness.dispatch({ type: "run", request_id: 82, request: {
    operation: "calibration", algorithm: "logistic-regression", dataset_name: "blobs",
    hyperparameters: { C: 1 }, noise: 0.4, n_samples: 100, n_bins: 10, random_state: 42,
  } });
  const result = harness.messages.find((message) => message.request_id === 82 && message.type === "result");
  assert.ok(result);
  assert.equal(result.result.brier_score, 0.12);
  assert.equal(result.result.score_semantics, "raw_model_probabilities_uncalibrated");
  assert.equal(result.result.calibrator_fitted, false);
  assert.equal(result.provenance.scikit_image_version, null);
  assert.equal(result.provenance.ml_core_sha256, "a818ec2e5b9555480c69ca9717366f4dc6b5895545f78f02354e7788e2ad9101");
  assert.deepEqual(harness.packageLoads, [["scikit-learn"]]);
  const computeCode = harness.pythonRuns.find((code) => code.includes("held_out_calibration_diagnostics"));
  assert.ok(computeCode, "worker dispatches to shared Python calibration diagnostics");
  assert.match(computeCode, /n_bins=request\["n_bins"\]/);
  assert.match(computeCode, /random_state=request\["random_state"\]/);
});

test("local calibration rejects unsupported estimator, sample, bin, seed and extra-field inputs before runtime loading", async () => {
  for (const request of [
    { operation: "calibration", algorithm: "linear-svm", dataset_name: "blobs", hyperparameters: {}, noise: 0.4, n_samples: 100, n_bins: 10, random_state: 42 },
    { operation: "calibration", algorithm: "logistic-regression", dataset_name: "blobs", hyperparameters: { C: 1 }, noise: 0.4, n_samples: 11, n_bins: 10, random_state: 42 },
    { operation: "calibration", algorithm: "logistic-regression", dataset_name: "blobs", hyperparameters: { C: 1 }, noise: 0.4, n_samples: 100, n_bins: 21, random_state: 42 },
    { operation: "calibration", algorithm: "logistic-regression", dataset_name: "blobs", hyperparameters: { C: 1 }, noise: 0.4, n_samples: 100, n_bins: 10, random_state: 7 },
    { operation: "calibration", algorithm: "logistic-regression", dataset_name: "blobs", hyperparameters: { C: 1 }, noise: 0.4, n_samples: 100, n_bins: 10, random_state: 42, user_code: "not accepted" },
  ]) {
    const harness = createHarness();
    const requestId = 100 + harness.messages.length;
    await harness.dispatch({ type: "run", request_id: requestId, request });
    const error = harness.messages.find((message) => message.request_id === requestId && message.type === "error");
    assert.ok(error);
    assert.equal(harness.importCount, 0);
    assert.equal(harness.fetchCount, 0);
  }
});

test("local subgroup diagnostics delegate to shared Python and return measured holdout rows", async () => {
  const harness = createHarness();
  await harness.dispatch({ type: "run", request_id: 84, request: {
    operation: "fairness", algorithm: "logistic-regression", dataset_name: "blobs",
    hyperparameters: { C: 1 }, noise: 0.8, n_samples: 160,
    group_feature: "feature-2", group_quantile: 0.5, random_state: 42,
  } });
  const result = harness.messages.find((message) => message.request_id === 84 && message.type === "result");
  assert.ok(result);
  assert.equal(result.result.group_feature_index, 1);
  assert.equal(result.result.group_quantile, 0.5);
  assert.equal(result.result.holdout_scores[0].group_code, 0);
  assert.equal(result.result.holdout_scores[1].group_code, 1);
  assert.equal(result.provenance.scikit_image_version, null);
  assert.equal(result.provenance.ml_core_sha256, "a818ec2e5b9555480c69ca9717366f4dc6b5895545f78f02354e7788e2ad9101");
  assert.deepEqual(harness.packageLoads, [["scikit-learn"]]);
  const computeCode = harness.pythonRuns.find((code) => code.includes("held_out_group_diagnostics"));
  assert.ok(computeCode, "worker dispatches to the shared Python subgroup diagnostic");
  assert.match(computeCode, /group_feature_index=0 if request\["group_feature"\] == "feature-1" else 1/);
  assert.match(computeCode, /group_quantile=request\["group_quantile"\]/);
});

test("local subgroup diagnostics reject unbounded and untrusted group settings before runtime loading", async () => {
  for (const request of [
    { operation: "fairness", algorithm: "linear-svm", dataset_name: "blobs", hyperparameters: {}, noise: 0.8, n_samples: 160, group_feature: "feature-1", group_quantile: 0.5, random_state: 42 },
    { operation: "fairness", algorithm: "logistic-regression", dataset_name: "blobs", hyperparameters: { C: 1 }, noise: 0.8, n_samples: 39, group_feature: "feature-1", group_quantile: 0.5, random_state: 42 },
    { operation: "fairness", algorithm: "logistic-regression", dataset_name: "blobs", hyperparameters: { C: 1 }, noise: 0.8, n_samples: 160, group_feature: "unknown", group_quantile: 0.5, random_state: 42 },
    { operation: "fairness", algorithm: "logistic-regression", dataset_name: "blobs", hyperparameters: { C: 1 }, noise: 0.8, n_samples: 160, group_feature: "feature-1", group_quantile: 0.9, random_state: 42 },
    { operation: "fairness", algorithm: "logistic-regression", dataset_name: "blobs", hyperparameters: { C: 1 }, noise: 0.8, n_samples: 160, group_feature: "feature-1", group_quantile: 0.5, random_state: 42, arbitrary: true },
  ]) {
    const harness = createHarness();
    await harness.dispatch({ type: "run", request_id: 110, request });
    const error = harness.messages.find((message) => message.request_id === 110 && message.type === "error");
    assert.ok(error);
    assert.equal(harness.importCount, 0);
    assert.equal(harness.fetchCount, 0);
  }
});

test("local robustness diagnostics delegate both controlled shifts to shared Python", async () => {
  for (const [requestId, shiftKind, extra, expected] of [
    [85, "covariate", { shift_feature: "feature-2", shift_value: 1.25 }, { feature_index: 1, score_count: 2 }],
    [86, "label", { shift_feature: "feature-1", shift_value: 0, positive_prevalence: 0.75 }, { feature_index: 0, score_count: 2 }],
  ]) {
    const harness = createHarness();
    await harness.dispatch({ type: "run", request_id: requestId, request: {
      operation: "robustness", algorithm: "logistic-regression", dataset_name: "blobs",
      hyperparameters: { C: 1 }, noise: 0.8, n_samples: 160,
      shift_kind: shiftKind, shift_feature: extra.shift_feature, shift_value: extra.shift_value,
      positive_prevalence: extra.positive_prevalence ?? 0.7, random_state: 42,
    } });
    const result = harness.messages.find((message) => message.request_id === requestId && message.type === "result");
    assert.ok(result);
    assert.equal(result.result.shift_kind, shiftKind);
    assert.equal(result.result.shift_feature_index, expected.feature_index);
    assert.equal(result.result.baseline_scores.length, expected.score_count);
    assert.equal(result.provenance.scikit_image_version, null);
    assert.deepEqual(harness.packageLoads, [["scikit-learn"]]);
    const computeCode = harness.pythonRuns.find((code) => code.includes("held_out_shift_diagnostics"));
    assert.ok(computeCode, "worker dispatches to the reusable Python robustness core");
    assert.match(computeCode, /shift_kind=request\["shift_kind"\]/);
    assert.match(computeCode, /positive_prevalence=request\["positive_prevalence"\]/);
  }
});

test("local robustness rejects unsupported algorithms and unsafe shift controls before loading Pyodide", async () => {
  const valid = {
    operation: "robustness", algorithm: "logistic-regression", dataset_name: "blobs",
    hyperparameters: { C: 1 }, noise: 0.8, n_samples: 160,
    shift_kind: "covariate", shift_feature: "feature-1", shift_value: 1,
    positive_prevalence: 0.7, random_state: 42,
  };
  for (const request of [
    { ...valid, algorithm: "linear-svm" },
    { ...valid, n_samples: 39 },
    { ...valid, shift_kind: "unknown" },
    { ...valid, shift_feature: "unknown" },
    { ...valid, shift_value: 5.1 },
    { ...valid, positive_prevalence: 0.95 },
    { ...valid, random_state: 7 },
    { ...valid, user_code: "not accepted" },
  ]) {
    const harness = createHarness();
    await harness.dispatch({ type: "run", request_id: 87, request });
    const error = harness.messages.find((message) => message.request_id === 87 && message.type === "error");
    assert.ok(error);
    assert.equal(harness.importCount, 0);
    assert.equal(harness.fetchCount, 0);
  }
});

test("uploaded classification uses bounded mapped rows through the shared Python core", async () => {
  const harness = createHarness();
  const X = Array.from({ length: 10 }, (_, index) => [index / 10, (index % 3) / 3]);
  const y = [0, 1, 0, 1, 0, 1, 0, 1, 0, 1];
  await harness.dispatch({ type: "run", request_id: 180, request: {
    operation: "uploaded-classification", algorithm: "logistic-regression", hyperparameters: { C: 1 },
    X, y, class_names: ["control", "case"], resolution: 20,
  } });
  const result = harness.messages.find((message) => message.request_id === 180 && message.type === "result");
  assert.ok(result);
  assert.equal(result.result.algorithm, "logistic-regression");
  assert.deepEqual(result.result.points.y, y);
  assert.deepEqual(result.result.viz_metadata.class_names, ["control", "case"]);
  assert.equal(result.provenance.scikit_image_version, "0.25.0");
  assert.equal(result.provenance.ml_core_sha256, "a818ec2e5b9555480c69ca9717366f4dc6b5895545f78f02354e7788e2ad9101");
  assert.deepEqual(harness.packageLoads, [["scikit-learn", "scikit-image"]]);
  assert.ok(harness.pythonRuns.some((code) => code.includes("run_uploaded_classification_visualization")));
});

test("uploaded classification rejects oversized and malformed input before Python starts", async () => {
  const harness = createHarness();
  await harness.dispatch({ type: "run", request_id: 181, request: {
    operation: "uploaded-classification", algorithm: "logistic-regression", hyperparameters: { C: 1 },
    X: Array.from({ length: 10 }, () => [1, Number.NaN]), y: [0, 1, 0, 1, 0, 1, 0, 1, 0, 1],
    class_names: ["control", "case"], resolution: 20,
  } });
  const error = harness.messages.find((message) => message.request_id === 181 && message.type === "error");
  assert.ok(error);
  assert.match(error.message, /finite numeric features/);
  assert.equal(harness.computationCount, 0);
});

test("local pipeline operation delegates the bounded mixed-data experiment to shared Python", async () => {
  const harness = createHarness();
  await harness.dispatch({ type: "run", request_id: 88, request: {
    operation: "pipeline", dataset_kind: "signal", n_samples: 160, n_features: 12,
    scaler: "robust", select_features: 6, pca_components: 3,
    classifier: "logistic-regression", hyperparameters: { C: 0.8 }, leakage: false, random_state: 42,
  } });
  const result = harness.messages.find((message) => message.request_id === 88 && message.type === "result");
  assert.ok(result);
  assert.equal(result.result.config.scaler, "robust");
  assert.equal(result.result.nodes[0].fit_scope, "training rows only");
  assert.equal(result.result.test_metrics.accuracy, 0.75);
  assert.equal(result.provenance.scikit_image_version, null);
  assert.equal(result.provenance.ml_core_sha256, "a818ec2e5b9555480c69ca9717366f4dc6b5895545f78f02354e7788e2ad9101");
  assert.deepEqual(harness.packageLoads, [["scikit-learn"]]);
  const computeCode = harness.pythonRuns.find((code) => code.includes("run_pipeline_experiment"));
  assert.ok(computeCode, "worker delegates preprocessing/model fit to the shared Python core");
  assert.match(computeCode, /leakage=request\["leakage"\]/);
});

test("local pipeline rejects unknown preprocessing, excessive dimensions and unsafe parameters before runtime loading", async () => {
  const valid = {
    operation: "pipeline", dataset_kind: "signal", n_samples: 160, n_features: 12,
    scaler: "standard", select_features: 6, pca_components: 3,
    classifier: "logistic-regression", hyperparameters: { C: 1 }, leakage: false, random_state: 42,
  };
  for (const request of [
    { ...valid, dataset_kind: "custom" },
    { ...valid, n_samples: 1001 },
    { ...valid, n_features: 65 },
    { ...valid, scaler: "unknown" },
    { ...valid, pca_components: 7 },
    { ...valid, classifier: "knn" },
    { ...valid, hyperparameters: { C: 1, user_code: 1 } },
    { ...valid, leakage: "yes" },
    { ...valid, random_state: 7 },
    { ...valid, extra: "not allowed" },
  ]) {
    const harness = createHarness();
    await harness.dispatch({ type: "run", request_id: 89, request });
    const error = harness.messages.find((message) => message.request_id === 89 && message.type === "error");
    assert.ok(error);
    assert.equal(harness.importCount, 0);
    assert.equal(harness.fetchCount, 0);
  }
});

test("bounded local regression uses shared sine data and sklearn core without contour packages", async () => {
  const harness = createHarness();
  await harness.dispatch({ type: "run", request_id: 35, request: {
    operation: "regression", algorithm: "linear-regression", dataset_name: "sine",
    hyperparameters: {}, noise: 0.3, n_samples: 100, resolution: 32,
  } });
  const result = harness.messages.find((message) => message.request_id === 35 && message.type === "result");
  assert.ok(result);
  assert.equal(result.result.algorithm, "linear-regression");
  assert.equal(result.result.uncertainty_grid, null);
  assert.equal(result.result.grid.length, 2);
  assert.equal(result.provenance.scikit_image_version, null);
  assert.equal(result.provenance.ml_core_sha256, "a818ec2e5b9555480c69ca9717366f4dc6b5895545f78f02354e7788e2ad9101");
  assert.deepEqual(harness.packageLoads, [["scikit-learn"]]);
  const computeCode = harness.pythonRuns.find((code) => code.includes("fit_regression_grid"));
  assert.ok(computeCode, "worker dispatches to the reusable sklearn regression core");
  assert.match(computeCode, /make_sine_regression_dataset/);
  assert.match(computeCode, /prepare_regression_visualization_features/);
});

test("Ridge local preview passes the selected alpha to the shared sklearn estimator", async () => {
  const harness = createHarness();
  await harness.dispatch({ type: "run", request_id: 38, request: {
    operation: "regression", algorithm: "ridge", dataset_name: "sine",
    hyperparameters: { alpha: 0.75 }, noise: 0.3, n_samples: 100, resolution: 32,
  } });
  const result = harness.messages.find((message) => message.request_id === 38 && message.type === "result");
  assert.ok(result);
  assert.equal(result.result.algorithm, "ridge");
  assert.deepEqual(harness.packageLoads, [["scikit-learn"]]);
  const computeCode = harness.pythonRuns.find((code) => code.includes("fit_regression_grid"));
  assert.match(computeCode, /request\["hyperparameters"\]/);
});

test("Lasso local preview passes the selected alpha to the shared sklearn estimator", async () => {
  const harness = createHarness();
  await harness.dispatch({ type: "run", request_id: 42, request: {
    operation: "regression", algorithm: "lasso", dataset_name: "sine",
    hyperparameters: { alpha: 0.75 }, noise: 0.3, n_samples: 100, resolution: 32,
  } });
  const result = harness.messages.find((message) => message.request_id === 42 && message.type === "result");
  assert.ok(result);
  assert.equal(result.result.algorithm, "lasso");
  assert.deepEqual(harness.packageLoads, [["scikit-learn"]]);
  const computeCode = harness.pythonRuns.find((code) => code.includes("fit_regression_grid"));
  assert.match(computeCode, /request\["hyperparameters"\]/);
});

test("ElasticNet local preview passes alpha and L1 ratio to the shared sklearn estimator", async () => {
  const harness = createHarness();
  await harness.dispatch({ type: "run", request_id: 43, request: {
    operation: "regression", algorithm: "elastic-net", dataset_name: "sine",
    hyperparameters: { alpha: 0.75, l1_ratio: 0.25 }, noise: 0.3, n_samples: 100, resolution: 32,
  } });
  const result = harness.messages.find((message) => message.request_id === 43 && message.type === "result");
  assert.ok(result);
  assert.equal(result.result.algorithm, "elastic-net");
  assert.deepEqual(harness.packageLoads, [["scikit-learn"]]);
  const computeCode = harness.pythonRuns.find((code) => code.includes("fit_regression_grid"));
  assert.match(computeCode, /request\["hyperparameters"\]/);
});

for (const [algorithm, hyperparameters] of [
  ["svr-linear", { C: 0.5 }],
  ["svr-rbf", { C: 2 }],
  ["svr-poly", { C: 1.5, degree: 4 }],
]) {
  test(`${algorithm} local preview passes its bounded parameters to the shared sklearn estimator`, async () => {
    const harness = createHarness();
    const requestId = 46 + ["svr-linear", "svr-rbf", "svr-poly"].indexOf(algorithm);
    await harness.dispatch({ type: "run", request_id: requestId, request: {
      operation: "regression", algorithm, dataset_name: "sine",
      hyperparameters, noise: 0.3, n_samples: 100, resolution: 32,
    } });
    const result = harness.messages.find((message) => message.request_id === requestId && message.type === "result");
    assert.ok(result);
    assert.equal(result.result.algorithm, algorithm);
    assert.deepEqual(harness.packageLoads, [["scikit-learn"]]);
    const computeCode = harness.pythonRuns.find((code) => code.includes("fit_regression_grid"));
    assert.match(computeCode, /request\["hyperparameters"\]/);
  });
}

test("Decision Tree Regressor local preview uses the shared sklearn factory", async () => {
  const harness = createHarness();
  await harness.dispatch({ type: "run", request_id: 40, request: {
    operation: "regression", algorithm: "decision-tree-regressor", dataset_name: "sine",
    hyperparameters: { max_depth: 7 }, noise: 0.3, n_samples: 100, resolution: 32,
  } });
  const result = harness.messages.find((message) => message.request_id === 40 && message.type === "result");
  assert.ok(result);
  assert.equal(result.result.algorithm, "decision-tree-regressor");
  assert.deepEqual(harness.packageLoads, [["scikit-learn"]]);
  const computeCode = harness.pythonRuns.find((code) => code.includes("fit_regression_grid"));
  assert.match(computeCode, /request\["hyperparameters"\]/);
});

test("local regression rejects unsupported datasets and unsafe bounds before runtime loading", async () => {
  const harness = createHarness();
  await harness.dispatch({ type: "run", request_id: 36, request: {
    operation: "regression", algorithm: "linear-regression", dataset_name: "custom",
    hyperparameters: {}, noise: 0.3, n_samples: 100, resolution: 32,
  } });
  assert.equal(harness.messages.at(-1).type, "error");
  assert.match(harness.messages.at(-1).message, /sine dataset only/);
  assert.equal(harness.fetchCount, 0);

  await harness.dispatch({ type: "run", request_id: 37, request: {
    operation: "regression", algorithm: "linear-regression", dataset_name: "sine",
    hyperparameters: {}, noise: 0.3, n_samples: 1001, resolution: 32,
  } });
  assert.equal(harness.messages.at(-1).type, "error");
  assert.match(harness.messages.at(-1).message, /between 10 and 1000 samples/);
  assert.equal(harness.fetchCount, 0);

  await harness.dispatch({ type: "run", request_id: 39, request: {
    operation: "regression", algorithm: "ridge", dataset_name: "sine",
    hyperparameters: { alpha: 101 }, noise: 0.3, n_samples: 100, resolution: 32,
  } });
  assert.equal(harness.messages.at(-1).type, "error");
  assert.match(harness.messages.at(-1).message, /Ridge alpha must be finite/);
  assert.equal(harness.fetchCount, 0);

  await harness.dispatch({ type: "run", request_id: 44, request: {
    operation: "regression", algorithm: "lasso", dataset_name: "sine",
    hyperparameters: { alpha: 0 }, noise: 0.3, n_samples: 100, resolution: 32,
  } });
  assert.equal(harness.messages.at(-1).type, "error");
  assert.match(harness.messages.at(-1).message, /alpha must be finite/);
  assert.equal(harness.fetchCount, 0);

  await harness.dispatch({ type: "run", request_id: 45, request: {
    operation: "regression", algorithm: "elastic-net", dataset_name: "sine",
    hyperparameters: { alpha: 1, l1_ratio: 1.1 }, noise: 0.3, n_samples: 100, resolution: 32,
  } });
  assert.equal(harness.messages.at(-1).type, "error");
  assert.match(harness.messages.at(-1).message, /l1_ratio must be finite/);
  assert.equal(harness.fetchCount, 0);

  await harness.dispatch({ type: "run", request_id: 49, request: {
    operation: "regression", algorithm: "svr-poly", dataset_name: "sine",
    hyperparameters: { C: 1, degree: 6 }, noise: 0.3, n_samples: 100, resolution: 32,
  } });
  assert.equal(harness.messages.at(-1).type, "error");
  assert.match(harness.messages.at(-1).message, /degree must be an integer from 2 to 5/);
  assert.equal(harness.fetchCount, 0);

  await harness.dispatch({ type: "run", request_id: 51, request: {
    operation: "regression", algorithm: "svr-rbf", dataset_name: "sine",
    hyperparameters: { C: 101 }, noise: 0.3, n_samples: 100, resolution: 32,
  } });
  assert.equal(harness.messages.at(-1).type, "error");
  assert.match(harness.messages.at(-1).message, /SVR C must be finite and between 0.01 and 100/);
  assert.equal(harness.fetchCount, 0);

  await harness.dispatch({ type: "run", request_id: 50, request: {
    operation: "regression", algorithm: "svr-rbf", dataset_name: "sine",
    hyperparameters: { C: 1 }, noise: 0.3, n_samples: 1000, resolution: 120,
  } });
  assert.equal(harness.messages.at(-1).type, "error");
  assert.match(harness.messages.at(-1).message, /prediction-work budget/);
  assert.equal(harness.fetchCount, 0);

  await harness.dispatch({ type: "run", request_id: 41, request: {
    operation: "regression", algorithm: "decision-tree-regressor", dataset_name: "sine",
    hyperparameters: { max_depth: 21 }, noise: 0.3, n_samples: 100, resolution: 32,
  } });
  assert.equal(harness.messages.at(-1).type, "error");
  assert.match(harness.messages.at(-1).message, /max_depth must be an integer from 1 to 20/);
  assert.equal(harness.fetchCount, 0);
});

test("bounded local Model Autopsy dispatches the extracted core and reports local provenance", async () => {
  const harness = createHarness();
  await harness.dispatch({ type: "run", request_id: 18, request: {
    operation: "autopsy", algorithm: "decision-tree", dataset_name: "blobs",
    hyperparameters: { max_depth: 5 }, noise: 0.8, n_samples: 100,
    test_fraction: 0.25, random_state: 42, max_cases: 10, neighbor_count: 3,
  } });
  const result = harness.messages.find((message) => message.request_id === 18 && message.type === "result");
  assert.ok(result);
  assert.equal(result.result.provenance.engine, "Pyodide Web Worker");
  assert.equal(result.result.split.test_size, 25);
  assert.equal(result.provenance.ml_core_sha256, "a818ec2e5b9555480c69ca9717366f4dc6b5895545f78f02354e7788e2ad9101");
  assert.deepEqual(harness.packageLoads, [["scikit-learn"]]);
  const computeCode = harness.pythonRuns.find((code) => code.includes("build_failure_autopsy"));
  assert.ok(computeCode, "worker runs the shared Python autopsy implementation");
  assert.match(computeCode, /build_autopsy_classifier/);
  assert.match(computeCode, /engine="Pyodide Web Worker"/);
});

test("local Model Autopsy rejects non-blob input before loading Pyodide", async () => {
  const harness = createHarness();
  await harness.dispatch({ type: "run", request_id: 19, request: {
    operation: "autopsy", algorithm: "decision-tree", dataset_name: "custom",
    hyperparameters: { max_depth: 5 }, noise: 0.8, n_samples: 100,
    test_fraction: 0.25, random_state: 42, max_cases: 10, neighbor_count: 3,
  } });
  const error = harness.messages.find((message) => message.request_id === 19 && message.type === "error");
  assert.match(error.message, /built-in blobs dataset/);
  assert.equal(harness.fetchCount, 0);
});

test("worker events use correlated strictly increasing sequences and one terminal result", async () => {
  const harness = createHarness();
  await harness.dispatch({ type: "run", request_id: 21, request: {
    algorithm: "kmeans", dataset_name: "blobs", hyperparameters: { n_clusters: 3 },
    noise: 0.5, n_samples: 100, resolution: 24,
  } });
  const events = harness.messages.filter((message) => message.request_id === 21);
  assert.ok(events.length >= 2);
  assert.ok(events.every((message) => message.protocol_version === 1));
  assert.deepEqual(events.map((message) => message.sequence), events.map((_, index) => index + 1));
  assert.ok(events.slice(0, -1).every((message) => message.type === "progress"));
  assert.equal(events.at(-1).type, "result");
  assert.equal(harness.messages.some((message) => message.request_id !== 21), false);
});

test("unsupported protocol versions fail with a versioned correlated error", async () => {
  const harness = createHarness();
  await harness.dispatch({ protocol_version: 99, type: "run", request_id: 22, sequence: 0, request: {} });
  assert.equal(harness.messages.length, 1);
  assert.equal(harness.messages[0].protocol_version, 1);
  assert.equal(harness.messages[0].type, "error");
  assert.equal(harness.messages[0].request_id, 22);
  assert.equal(harness.messages[0].sequence, 1);
  assert.match(harness.messages[0].message, /Unsupported local worker protocol version: 99/);
  assert.equal(harness.fetchCount, 0);
});

test("worker rejects a stale request sequence before computation", async () => {
  const harness = createHarness();
  await harness.dispatch({ protocol_version: 1, type: "run", request_id: 23, sequence: 3, request: {} });
  assert.equal(harness.messages[0].type, "error");
  assert.equal(harness.messages[0].request_id, 23);
  assert.equal(harness.messages[0].sequence, 1);
  assert.match(harness.messages[0].message, /sequence must start at 0/);
  assert.equal(harness.fetchCount, 0);
});

test("worker failures are terminal, correlated protocol events", async () => {
  const harness = createHarness();
  await harness.dispatch({ type: "run", request_id: 24, request: {
    algorithm: "knn", dataset_name: "blobs", hyperparameters: { n_neighbors: 10 },
    noise: 0.5, n_samples: 10, resolution: 24,
  } });
  const error = harness.messages.at(-1);
  assert.equal(error.type, "error");
  assert.equal(error.protocol_version, 1);
  assert.equal(error.request_id, 24);
  assert.equal(error.sequence, 1);
  assert.match(error.message, /lower than the sample count/);
});

test("cancel command has a correlated terminal acknowledgment and prevents execution", async () => {
  const harness = createHarness();
  await harness.dispatch({ protocol_version: 1, type: "cancel", request_id: 25, sequence: 0 });
  assert.equal(harness.messages.length, 1);
  assert.equal(harness.messages[0].protocol_version, 1);
  assert.equal(harness.messages[0].type, "canceled");
  assert.equal(harness.messages[0].request_id, 25);
  assert.equal(harness.messages[0].sequence, 1);
  assert.equal(harness.fetchCount, 0);
  await harness.dispatch({ type: "run", request_id: 25, request: {
    algorithm: "kmeans", dataset_name: "blobs", hyperparameters: { n_clusters: 3 },
    noise: 0.5, n_samples: 100, resolution: 24,
  } });
  assert.equal(harness.messages.length, 1);
});

test("same-worker runs serialize access to the shared Pyodide namespace", async () => {
  const harness = createHarness();
  harness.blockComputations();
  const first = harness.dispatch({ type: "run", request_id: 26, request: {
    algorithm: "kmeans", dataset_name: "blobs", hyperparameters: { n_clusters: 3 },
    noise: 0.5, n_samples: 100, resolution: 24,
  } });
  await waitForComputationCount(harness, 1);

  const second = harness.dispatch({ type: "run", request_id: 27, request: {
    algorithm: "logistic-regression", dataset_name: "blobs", hyperparameters: { C: 1 },
    noise: 0.5, n_samples: 100, resolution: 24,
  } });
  await new Promise((resolve) => setImmediate(resolve));
  assert.equal(harness.computationCount, 1, "second request waits instead of overwriting Python globals");

  harness.releaseComputations();
  await Promise.all([first, second]);
  const results = harness.messages.filter((message) => message.type === "result");
  assert.deepEqual(results.map((message) => [message.request_id, message.result.algorithm]), [
    [26, "kmeans"],
    [27, "logistic-regression"],
  ]);
});

test("canceling a queued run acknowledges it without executing it", async () => {
  const harness = createHarness();
  harness.blockComputations();
  const first = harness.dispatch({ type: "run", request_id: 28, request: {
    algorithm: "kmeans", dataset_name: "blobs", hyperparameters: { n_clusters: 3 },
    noise: 0.5, n_samples: 100, resolution: 24,
  } });
  await waitForComputationCount(harness, 1);
  const second = harness.dispatch({ type: "run", request_id: 29, request: {
    algorithm: "logistic-regression", dataset_name: "blobs", hyperparameters: { C: 1 },
    noise: 0.5, n_samples: 100, resolution: 24,
  } });
  await new Promise((resolve) => setImmediate(resolve));
  const cancel = harness.dispatch({ type: "cancel", request_id: 29, sequence: 0 });
  const acknowledgment = harness.messages.find((message) => message.request_id === 29);
  assert.equal(acknowledgment.type, "canceled");

  harness.releaseComputations();
  await Promise.all([first, second, cancel]);
  assert.deepEqual(harness.messages.filter((message) => message.type === "result").map((message) => message.request_id), [28]);
  assert.equal(harness.computationCount, 1);
});

test("worker bounds active plus queued runs", async () => {
  const harness = createHarness();
  harness.blockComputations();
  const first = harness.dispatch({ type: "run", request_id: 30, request: {
    algorithm: "kmeans", dataset_name: "blobs", hyperparameters: { n_clusters: 3 },
    noise: 0.5, n_samples: 100, resolution: 24,
  } });
  await waitForComputationCount(harness, 1);
  const second = harness.dispatch({ type: "run", request_id: 31, request: {
    algorithm: "logistic-regression", dataset_name: "blobs", hyperparameters: { C: 1 },
    noise: 0.5, n_samples: 100, resolution: 24,
  } });
  await new Promise((resolve) => setImmediate(resolve));
  await harness.dispatch({ type: "run", request_id: 32, request: {
    algorithm: "kmeans", dataset_name: "blobs", hyperparameters: { n_clusters: 3 },
    noise: 0.5, n_samples: 100, resolution: 24,
  } });

  const rejected = harness.messages.find((message) => message.request_id === 32);
  assert.equal(rejected.type, "error");
  assert.equal(rejected.sequence, 1);
  assert.match(rejected.message, /bounded in-flight request limit/);
  assert.equal(harness.computationCount, 1);

  harness.releaseComputations();
  await Promise.all([first, second]);
  assert.equal(harness.computationCount, 2);
});

test("existing logistic preview still lazily loads scikit-image for contours", async () => {
  const harness = createHarness();
  await harness.dispatch({
    type: "run",
    request_id: 3,
    request: {
      algorithm: "logistic-regression", dataset_name: "blobs", hyperparameters: { C: 1 },
      noise: 0.5, n_samples: 100, resolution: 24,
    },
  });
  const result = harness.messages.find((message) => message.type === "result");
  assert.ok(result);
  assert.equal(result.result.algorithm, "logistic-regression");
  assert.equal(result.result.contour_lines.length, 1);
  assert.deepEqual(harness.packageLoads, [["scikit-learn", "scikit-image"]]);
  assert.ok(harness.pythonRuns.some((code) => code.includes("find_contours")));
});

test("GaussianNB preview uses the shared core and returns a bounded probability surface", async () => {
  const harness = createHarness();
  await harness.dispatch({
    type: "run",
    request_id: 4,
    request: {
      algorithm: "gaussian-nb", dataset_name: "blobs", hyperparameters: { var_smoothing: 1e-8 },
      noise: 0.5, n_samples: 100, resolution: 24,
    },
  });
  const result = harness.messages.find((message) => message.type === "result");
  assert.ok(result);
  assert.equal(result.result.algorithm, "gaussian-nb");
  assert.equal(result.result.grid.length, 2);
  assert.equal(result.provenance.ml_core_sha256, "a818ec2e5b9555480c69ca9717366f4dc6b5895545f78f02354e7788e2ad9101");
  assert.deepEqual(harness.packageLoads, [["scikit-learn", "scikit-image"]]);
  const computeCode = harness.pythonRuns.find((code) => code.includes("fit_gaussian_nb_probability_grid"));
  assert.ok(computeCode, "worker dispatches to the reusable GaussianNB core");
  assert.match(computeCode, /StandardScaler\(\)\.fit_transform\(X\)/);
});

test("decision-tree preview reuses the shared classifier core and lazy-loads contour support", async () => {
  const harness = createHarness();
  await harness.dispatch({
    type: "run",
    request_id: 5,
    request: {
      algorithm: "decision-tree", dataset_name: "blobs", hyperparameters: { max_depth: 4 },
      noise: 0.5, n_samples: 100, resolution: 24,
    },
  });
  const result = harness.messages.find((message) => message.type === "result");
  assert.ok(result);
  assert.equal(result.result.algorithm, "decision-tree");
  assert.equal(result.result.grid.length, 2);
  assert.deepEqual(harness.packageLoads, [["scikit-learn", "scikit-image"]]);
  const computeCode = harness.pythonRuns.find((code) => code.includes("fit_decision_tree_probability_grid"));
  assert.ok(computeCode, "worker dispatches to the reusable DecisionTreeClassifier core");
  assert.match(computeCode, /StandardScaler\(\)\.fit_transform\(X\)/);
  assert.match(computeCode, /find_contours\(grid, level=0\.5\)/);
});

test("KNN preview validates bounds and calls the shared classifier with standardized features", async () => {
  const harness = createHarness();
  await harness.dispatch({ type: "run", request_id: 6, request: {
    algorithm: "knn", dataset_name: "blobs", hyperparameters: { n_neighbors: 7 },
    noise: 0.5, n_samples: 100, resolution: 24,
  } });
  const result = harness.messages.find((message) => message.type === "result");
  assert.ok(result);
  assert.equal(result.result.algorithm, "knn");
  assert.deepEqual(harness.packageLoads, [["scikit-learn", "scikit-image"]]);
  const computeCode = harness.pythonRuns.find((code) => code.includes("fit_knn_probability_grid"));
  assert.ok(computeCode, "worker dispatches to the reusable KNeighborsClassifier core");
  assert.match(computeCode, /StandardScaler\(\)\.fit_transform\(X\)/);
});

test("Random Forest preview reaches the extracted sklearn core with a bounded tree count", async () => {
  const harness = createHarness();
  await harness.dispatch({ type: "run", request_id: 33, request: {
    algorithm: "random-forest", dataset_name: "blobs", hyperparameters: { n_estimators: 24 },
    noise: 0.5, n_samples: 120, resolution: 30,
  } });
  const result = harness.messages.find((message) => message.type === "result");
  assert.ok(result);
  assert.equal(result.result.algorithm, "random-forest");
  assert.equal(result.result.grid.length, 2);
  assert.equal(result.provenance.ml_core_sha256, "a818ec2e5b9555480c69ca9717366f4dc6b5895545f78f02354e7788e2ad9101");
  assert.deepEqual(harness.packageLoads, [["scikit-learn", "scikit-image"]]);
  const computeCode = harness.pythonRuns.find((code) => code.includes("fit_random_forest_probability_grid"));
  assert.ok(computeCode, "worker dispatches to the reusable RandomForestClassifier core");
  assert.match(computeCode, /StandardScaler\(\)\.fit_transform\(X\)/);
});

test("Random Forest bounds are rejected before loading assets", async () => {
  const harness = createHarness();
  await harness.dispatch({ type: "run", request_id: 34, request: {
    algorithm: "random-forest", dataset_name: "blobs", hyperparameters: { n_estimators: 101 },
    noise: 0.5, n_samples: 100, resolution: 24,
  } });
  assert.equal(harness.messages.at(-1).type, "error");
  assert.match(harness.messages.at(-1).message, /tree count must be an integer between 1 and 100/);
  assert.equal(harness.fetchCount, 0);
});

test("KNN budget is enforced before loading runtime assets", async () => {
  const harness = createHarness();
  await harness.dispatch({ type: "run", request_id: 7, request: {
    algorithm: "knn", dataset_name: "blobs", hyperparameters: { n_neighbors: 5 },
    noise: 0.5, n_samples: 1000, resolution: 120,
  } });
  assert.equal(harness.messages.at(-1).type, "error");
  assert.match(harness.messages.at(-1).message, /distance-computation budget/);
  assert.equal(harness.fetchCount, 0);
});

test("invalid K-Means bounds are rejected before runtime or asset loading", async () => {
  const harness = createHarness();
  await harness.dispatch({
    type: "run",
    request_id: 2,
    request: {
      algorithm: "kmeans", dataset_name: "blobs", hyperparameters: { n_clusters: 10 },
      noise: 0.5, n_samples: 10, resolution: 24,
    },
  });
  assert.equal(harness.messages.at(-1).type, "error");
  assert.match(harness.messages.at(-1).message, /lower than the sample count/);
  assert.equal(harness.fetchCount, 0);
  assert.equal(harness.importCount, 0);
});
