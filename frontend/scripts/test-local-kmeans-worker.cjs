const assert = require("node:assert/strict");
const { readFileSync } = require("node:fs");
const { resolve } = require("node:path");
const test = require("node:test");
const { runInNewContext } = require("node:vm");
const { webcrypto } = require("node:crypto");

const workerPath = resolve(__dirname, "../public/workers/ml-core.worker.js");
const validatorPath = resolve(__dirname, "../public/workers/classical-ml-workspace-validator.js");
const localPyodideScriptUrl = "http://localhost/pyodide/v0.27.7/full/pyodide.js";
const pinnedPyodideScriptUrl = "https://cdn.jsdelivr.net/pyodide/v0.27.7/full/pyodide.js";
const wheelPath = resolve(__dirname, "../public/ml-core/v0.1.68/confluence_ml_core-0.1.68-py3-none-any.whl");
const source = readFileSync(workerPath, "utf8");
const validatorSource = readFileSync(validatorPath, "utf8");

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
      let result = request.operation === "algorithm-race" ? {
        results: request.algorithms.map((algorithm) => ({
          algorithm, grid: Array.from({ length: request.resolution }, () => Array.from({ length: request.resolution }, (_, index) => index % 2)),
          grid_kind: "probability", class_count: 2, accuracy: 0.8, train_time: 0.001, pred_time: 0.0001,
          grid_bounds: { x_min: -1, x_max: 1, y_min: -1, y_max: 1 }, n_train: Math.floor(request.n_samples * 0.8), n_test: Math.ceil(request.n_samples * 0.2), random_state: 42,
        })),
        dataset_name: request.dataset_name, n_samples: request.n_samples, resolution: request.resolution, seed: 42,
      } : request.operation === "benchmark-suite" ? {
        results: request.datasets.flatMap((dataset) => request.algorithms.map((algorithm) => ({
          dataset, algorithm, accuracy: 0.8, train_time: 0.001, pred_time: 0.0001,
          peak_memory_kb: null, n_train: Math.floor(request.n_samples * 0.8), n_test: Math.ceil(request.n_samples * 0.2), random_state: 42,
        }))),
        datasets: request.datasets, n_samples: request.n_samples, seed: 42,
      } : request.operation === "recommendations" ? { recommendations: [
          { name: "knn", label: "K-Nearest Neighbors", confidence: null, reason: "Small dataset — KNN is a simple baseline to compare" },
          { name: "gaussian-nb", label: "Gaussian Naive Bayes", confidence: null, reason: "Small dataset — Naive Bayes is a lightweight baseline" },
        ] } : ["autopsy", "uploaded-autopsy"].includes(request.operation) ? {
          schema_version: 1,
          provenance: { engine: "Pyodide Web Worker", model_class: "DecisionTreeClassifier", python_version: "3.12.7", numpy_version: "2.0.2", scikit_learn_version: "1.6.1", computed_at: "2026-11-30T00:00:00+00:00" },
          config: { algorithm: request.algorithm, dataset_name: request.dataset_name, hyperparameters: request.hyperparameters, effective_hyperparameters: request.hyperparameters, noise: request.noise, n_samples: request.n_samples, requested_n_samples: request.n_samples, test_fraction: request.test_fraction, random_state: request.random_state },
          split: { strategy: "stratified random holdout", train_size: 75, test_size: 25, test_fraction: request.test_fraction, random_state: request.random_state, note: "Training rows only." },
          feature_names: ["Feature 1", "Feature 2"],
          metrics: { accuracy: 0.8, balanced_accuracy: 0.8, errors: 5, total: 25, per_class: [], confusion_matrix: [[10, 2], [3, 10]] },
          failures: [], failure_count: 5, returned_failure_count: 0, truncated: true, limitations: [],
      } : ["permutation", "uploaded-permutation"].includes(request.operation) ? {
          scoring: request.scoring, baseline_score: 0.8, n_repeats: request.n_repeats, random_state: request.random_state,
          test_fraction: 0.25, split: "stratified holdout", n_train: 75, n_test: 25,
          features: [{ feature: "Feature 1", feature_index: 0, importance_mean: 0.2, importance_repeat_std: 0.01, importance_repeats: [0.19, 0.21] }],
          repeat_std_note: "Standard deviation across permutation repeats; not a confidence interval.", limitations: ["Not causal."],
        } : ["calibration", "uploaded-calibration"].includes(request.operation) ? { schema_version: 1, positive_class: 1, n_train: 75, n_test: 25, test_fraction: 0.25, random_state: 42, n_bins: request.n_bins, brier_score: 0.12, log_loss: 0.38, bins: [{ lower: 0, upper: 1, count: 25, mean_confidence: 0.7, observed_positive_rate: 0.68 }], holdout_scores: [{ probability: 0.7, is_positive: true }], score_semantics: "raw_model_probabilities_uncalibrated", calibrator_fitted: false, limitations: ["No calibration map fitted."] } : ["fairness", "uploaded-fairness"].includes(request.operation) ? { schema_version: 1, positive_class: 1, n_train: 120, n_test: 40, test_fraction: 0.25, random_state: 42, group_feature_index: request.operation === "uploaded-fairness" ? request.group_feature_index : request.group_feature === "feature-1" ? 0 : 1, group_feature: request.operation === "uploaded-fairness" ? request.feature_names[request.group_feature_index] : request.group_feature === "feature-1" ? "Feature 1" : "Feature 2", group_quantile: request.group_quantile, group_cutoff: 0.2, group_labels: ["Feature slice below cutoff", "Feature slice at or above cutoff"], group_train_counts: [60, 60], holdout_scores: [{ probability: 0.7, is_positive: true, group_code: 0 }, { probability: 0.3, is_positive: false, group_code: 1 }], limitations: ["Groups are not sensitive or protected groups."] } : request.operation === "regression" ? {
          grid: [[0.25, 0.75], [-0.25, -0.75]],
          uncertainty_grid: request.algorithm === "gaussian-process-regressor" ? [[0.2, 0.1], [0.4, 0.3]] : null,
          points: { X: [[-1, -1], [1, 1]], y: [0.2, -0.2] },
          algorithm: request.algorithm,
          cache_hit: false,
          grid_bounds: { x_min: -2, x_max: 2, y_min: -2, y_max: 2 },
          viz_metadata: { original_features: 2, displayed_dimensions: 2, scaled: true, pca_applied: false, explained_variance_ratio: null, total_variance_explained: null },
      } : request.operation === "classification-metrics" ? {
          result: {
            accuracy: 0.8, precision: 0.8, recall: 0.8, f1: 0.8, log_loss: 0.4,
            confusion_matrix: [[40, 10], [10, 30]],
            roc_curve: { fpr: [0, 0.2, 1], tpr: [0, 0.8, 1], average: "binary" },
          },
          provenance: { engine: "Pyodide Web Worker", pyodide_version: "0.27.7", python_version: "3.12.7", scikit_learn_version: "1.6.1", scikit_image_version: null, numpy_version: "2.0.2", seed: 42, ml_core_sha256: "2a2dee660493589131a31053b97994542d46f8e10725907c56c462d48378f5e5" },
        } : request.operation === "regression-metrics" ? {
          r2: 0.8, mse: 0.4, rmse: Math.sqrt(0.4), mae: 0.3,
          residuals: [0.1, -0.2], predicted: [1.9, 2.2], actual: [2.0, 2.0],
        } : request.operation === "classification-learning-curve" ? {
          result: { train_sizes: [10, 20], train_scores: [0.9, 0.95], validation_scores: [0.7, 0.8] },
          provenance: { engine: "Pyodide Web Worker", pyodide_version: "0.27.7", python_version: "3.12.7", scikit_learn_version: "1.6.1", scikit_image_version: null, numpy_version: "2.0.2", seed: 42, ml_core_sha256: "2a2dee660493589131a31053b97994542d46f8e10725907c56c462d48378f5e5" },
        } : request.operation === "classification-cross-validation" ? {
          result: { folds: [{ fold: 1, accuracy: 0.8, grid: [[0.2, 0.8]], contour_lines: [], grid_bounds: { x_min: -1, x_max: 1, y_min: -1, y_max: 1 } }], mean_accuracy: 0.8, std_accuracy: 0 },
          provenance: { engine: "Pyodide Web Worker", pyodide_version: "0.27.7", python_version: "3.12.7", scikit_learn_version: "1.6.1", scikit_image_version: "0.25.0", numpy_version: "2.0.2", seed: 42, ml_core_sha256: "2a2dee660493589131a31053b97994542d46f8e10725907c56c462d48378f5e5" },
        } : request.operation === "classification-coefficients" ? {
          result: { coefficients: [0.25, -0.5], intercept: 0.1, feature_names: ["Feature 1", "Feature 2"], model_type: "linear" },
          provenance: { engine: "Pyodide Web Worker", pyodide_version: "0.27.7", python_version: "3.12.7", scikit_learn_version: "1.6.1", scikit_image_version: null, numpy_version: "2.0.2", seed: 42, ml_core_sha256: "2a2dee660493589131a31053b97994542d46f8e10725907c56c462d48378f5e5" },
        } : request.operation === "regression-learning-curve" ? {
          train_sizes: [10, 20], train_scores: [0.5, 0.8], validation_scores: [0.2, 0.6],
        } : request.operation === "regression-cross-validation" ? {
          folds: [{ fold: 1, r2: 0.5, mse: 0.4 }, { fold: 2, r2: 0.8, mse: 0.2 }], mean_r2: 0.65, std_r2: 0.15,
        } : request.operation === "dim-reduction" ? {
          embedding: [[-1, 0], [1, 0]],
          points: { X: [[0, 0], [1, 1]], y: [0, 1] },
          algorithm: request.algorithm,
          info: request.algorithm === "umap" ? { fallback: "PCA (UMAP not installed)" } : { explained_variance: [0.9, 0.1] },
          cache_hit: false,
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
      if (request.operation === "synthetic-classification") {
        const classCount = request.dataset_name === "blobs-4class" ? 4 : request.dataset_name === "blobs-3class" ? 3 : 2;
        const labels = Array.from({ length: request.n_samples }, (_, index) => index % classCount);
        return JSON.stringify({
          result: {
            grid: classCount > 2 ? [[0, 1], [2, Math.min(3, classCount - 1)]] : [[0.2, 0.8], [0.1, 0.9]],
            contour_lines: classCount > 2 ? [] : [[[0, 1], [1, 1]]],
            points: { X: Array.from({ length: request.n_samples }, (_, index) => [index / 10, index / 20]), y: labels },
            algorithm: request.algorithm, cache_hit: false,
            grid_bounds: { x_min: -1, x_max: 1, y_min: -1, y_max: 1 },
            viz_metadata: { original_features: 2, displayed_dimensions: 2, scaled: true, pca_applied: false,
              explained_variance_ratio: null, total_variance_explained: null,
              class_names: Array.from({ length: classCount }, (_, index) => `Class ${index}`) },
          },
          provenance: { engine: "Pyodide Web Worker", pyodide_version: "0.27.7", python_version: "3.12.7", scikit_learn_version: "1.6.1", scikit_image_version: "0.25.0", numpy_version: "2.0.2", seed: 42, ml_core_sha256: "2a2dee660493589131a31053b97994542d46f8e10725907c56c462d48378f5e5" },
        });
      }
      if (request.operation === "clustering-elbow") return JSON.stringify({
        result: { k_values: [2, 3, 4, 5, 6, 7, 8, 9, 10], inertias: [9, 8, 7, 6, 5, 4, 3, 2, 1], silhouettes: [0.9, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3, 0.2, 0.1] },
        provenance: { engine: "Pyodide Web Worker", pyodide_version: "0.27.7", python_version: "3.12.7", scikit_learn_version: "1.6.1", scikit_image_version: null, numpy_version: "2.0.2", seed: 42, ml_core_sha256: "2a2dee660493589131a31053b97994542d46f8e10725907c56c462d48378f5e5" },
      });
      if (request.operation === "decision-path") return JSON.stringify({
        result: { path: ["Feature 1 <= 0.500 → left", "Leaf: class 0"], prediction: 0, model_type: "tree" },
        provenance: { engine: "Pyodide Web Worker", pyodide_version: "0.27.7", python_version: "3.12.7", scikit_learn_version: "1.6.1", scikit_image_version: null, numpy_version: "2.0.2", seed: 42, ml_core_sha256: "2a2dee660493589131a31053b97994542d46f8e10725907c56c462d48378f5e5" },
      });
      if (request.operation === "prediction-explanation") return JSON.stringify({
        result: { prediction: 0, probabilities: [0.7, 0.3], explanation: { model_type: "linear", contributions: [{ feature: "Feature 1", value: 0.2, weight: 0.4, contribution: 0.08 }] } },
        provenance: { engine: "Pyodide Web Worker", pyodide_version: "0.27.7", python_version: "3.12.7", scikit_learn_version: "1.6.1", scikit_image_version: null, numpy_version: "2.0.2", seed: 42, ml_core_sha256: "2a2dee660493589131a31053b97994542d46f8e10725907c56c462d48378f5e5" },
      });
      if (request.operation === "clustering") return JSON.stringify({
        result: {
          label_grid: [[0, 1], [1, 0]], algorithm: request.algorithm, cache_hit: false,
          points: { X: Array.from({ length: request.n_samples }, (_, index) => [index / 10, index / 20]), y: Array.from({ length: request.n_samples }, (_, index) => index % 2) },
          metrics: { grid_assignment: request.algorithm === "gmm" || request.algorithm === "kmeans" ? "estimator predict()" : request.algorithm === "dbscan" ? "5-nearest-neighbor surrogate; DBSCAN noise is treated as a label" : "5-nearest-neighbor surrogate for a model without predict()", sample_cluster_labels: Array.from({ length: request.n_samples }, (_, index) => index % 3) },
          grid_bounds: { x_min: -1, x_max: 1, y_min: -1, y_max: 1 },
          viz_metadata: { original_features: 2, displayed_dimensions: 2, scaled: false, pca_applied: false, explained_variance_ratio: null, total_variance_explained: null },
        },
        provenance: { engine: "Pyodide Web Worker", pyodide_version: "0.27.7", python_version: "3.12.7", scikit_learn_version: "1.6.1", scikit_image_version: null, numpy_version: "2.0.2", seed: 42, ml_core_sha256: "2a2dee660493589131a31053b97994542d46f8e10725907c56c462d48378f5e5" },
      });
      if (request.operation === "uploaded-classification") return JSON.stringify({
        grid: request.class_names.length > 2 ? [[0, 1], [2, 0]] : [[0.2, 0.8], [0.1, 0.9]], contour_lines: request.class_names.length > 2 ? [] : [[[0.5, 0.5]], [[1.5, 0.5]]],
        points: { X: request.X.map((row) => row.slice(0, 2)), y: request.y }, algorithm: request.algorithm, cache_hit: false,
        grid_bounds: { x_min: -2, x_max: 2, y_min: -2, y_max: 2 },
        viz_metadata: { original_features: request.X[0].length, displayed_dimensions: 2, scaled: true, pca_applied: request.X[0].length > 2,
          explained_variance_ratio: request.X[0].length > 2 ? [0.6, 0.3] : null, total_variance_explained: request.X[0].length > 2 ? 0.9 : null, feature_names: request.feature_names, class_names: request.class_names },
      });
      if (request.operation === "pipeline") result = {
        schema_version: 1,
        config: { dataset_kind: request.dataset_kind, n_samples: request.n_samples, n_features: request.n_features, scaler: request.scaler, select_features: request.select_features, pca_components: request.pca_components, classifier: request.classifier, hyperparameters: request.hyperparameters, leakage: request.leakage, random_state: 42 },
        split: { strategy: "stratified random holdout", n_train: 120, n_test: 40, test_fraction: 0.25, random_state: 42, train_indices: [0, 1], test_indices: [2, 3] },
        input_schema: { feature_names: ["numeric_1", "region"], numeric_features: [0], categorical_features: [1], target_name: "class", class_counts: [80, 80], missing_cells: 12, all_missing_fit_features: [], all_missing_fit_value: 0 },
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
      if (request.operation === "uploaded-pipeline") result = {
        schema_version: 1,
        config: { dataset_kind: "mapped-csv", n_samples: request.y.length, n_features: request.feature_names.length, scaler: request.scaler, select_features: request.select_features, pca_components: request.pca_components, classifier: request.classifier, hyperparameters: request.hyperparameters, random_state: 42 },
        dataset: { source_sha256: request.source_sha256, feature_names: request.feature_names, target_name: request.target_name, class_names: request.class_names, source_row_count: request.source_row_count, included_row_count: request.y.length, excluded_row_count: request.excluded_row_count, excluded_blank_target_count: request.excluded_blank_target_count, excluded_invalid_feature_row_count: request.excluded_invalid_feature_row_count, missing_feature_cell_count: request.missing_feature_cell_count },
        input_schema: { feature_names: request.feature_names, numeric_features: request.feature_names.map((_, index) => index), categorical_features: [], target_name: request.target_name, class_names: request.class_names, class_counts: [60, 60], missing_cells: request.missing_feature_cell_count, all_missing_fit_features: [], all_missing_fit_value: 0 },
        split: { strategy: "stratified random holdout", n_train: 90, n_test: 30, test_fraction: 0.25, random_state: 42, train_row_ids: request.row_ids.slice(0, 90), test_row_ids: request.row_ids.slice(90) },
        evaluation_version: "binary-classification-v1", holdout_score_order: [0, 1], holdout_positive_class_id: 1,
        holdout_cases: request.row_ids.slice(90).map((row_id, index) => ({ row_id, status: "evaluated", expected_class: request.y[90 + index], predicted_class: request.y[90 + index], class_scores: request.y[90 + index] === 1 ? [0.2, 0.8] : [0.8, 0.2] })),
        nodes: [{ id: "preprocess", fit_scope: "training rows only", fit_rows: 90 }],
        train_metrics: { accuracy: 0.8 }, test_metrics: { accuracy: 0.75 },
        python_example: "CSV_PATH = 'replace-with-original.csv'",
        provenance: { engine: "shared scikit-learn Pipeline", seed: 42 },
      };
      if (request.operation === "pca-explore") return JSON.stringify({
        result: {
          embedding: [[-1, 0], [1, 0]], labels: [0, 1], feature_names: ["Feature 1", "Feature 2"], n_components: 2,
          total_variance_explained: 1, variance_per_component: [0.9, 0.1], cumulative_variance: [0.9, 1],
          all_variance: [0.9, 0.1], feature_contributions: [], cache_hit: false,
        },
        provenance: { engine: "Pyodide Web Worker", pyodide_version: "0.27.7", python_version: "3.12.7", scikit_learn_version: "1.6.1", scikit_image_version: null, numpy_version: "2.0.2", seed: 42, ml_core_sha256: "2a2dee660493589131a31053b97994542d46f8e10725907c56c462d48378f5e5" },
      });
      if (request.operation === "uploaded-permutation") return JSON.stringify({ result, scikit_learn_version: "1.6.1" });
      if (["autopsy", "uploaded-autopsy", "permutation", "calibration", "uploaded-calibration", "fairness", "uploaded-fairness", "robustness", "uploaded-robustness", "pipeline", "uploaded-pipeline", "regression", "classification-metrics", "classification-learning-curve", "classification-cross-validation", "classification-coefficients", "regression-metrics", "regression-learning-curve", "regression-cross-validation", "dim-reduction", "pca-explore"].includes(request.operation)) return JSON.stringify(result);
      return JSON.stringify({
        result,
      provenance: { engine: "Pyodide Web Worker", pyodide_version: "0.27.7", python_version: "3.12.7", scikit_learn_version: "1.6.1", scikit_image_version: request.algorithm === "kmeans" || ["algorithm-race", "benchmark-suite", "hyperparameter-comparison", "dataset-generator-preview", "autopsy", "recommendations", "training-errors", "training-playground", "permutation", "uploaded-permutation", "calibration", "uploaded-calibration", "fairness", "uploaded-fairness", "robustness", "uploaded-robustness", "pipeline", "uploaded-pipeline", "regression", "classification-metrics", "classification-learning-curve", "regression-metrics", "regression-learning-curve", "regression-cross-validation", "dim-reduction", "pca-explore", "prediction-explanation"].includes(request.operation) ? null : "0.25.0", numpy_version: "2.0.2", seed: 42, ml_core_sha256: "2a2dee660493589131a31053b97994542d46f8e10725907c56c462d48378f5e5" },
      });
    },
  };
  const self = {
    crypto: webcrypto,
    location: { origin: "http://localhost" },
    postMessage(message) { messages.push(JSON.parse(JSON.stringify(message))); },
    loadPyodide: async () => pyodide,
  };
  const context = {
    self,
    console,
    Uint8Array,
    performance,
    fetch: async () => {
      fetchCount += 1;
      const bytes = readFileSync(wheelPath);
      return new Response(bytes, { status: 200, headers: { "content-length": String(bytes.length) } });
    },
    importScripts(...scriptUrls) {
      for (const scriptUrl of scriptUrls) {
        if (scriptUrl === "/workers/classical-ml-workspace-validator.js") {
          runInNewContext(validatorSource, context, { filename: validatorPath });
        } else if (scriptUrl === localPyodideScriptUrl || scriptUrl === pinnedPyodideScriptUrl) {
          importCount += 1;
        } else {
          throw new Error(`Unexpected worker script import: ${String(scriptUrl)}`);
        }
      }
    },
    Response,
    URL,
  };
  runInNewContext(source, context, { filename: workerPath });
  return {
    self,
    messages,
    pythonRuns,
    packageLoads,
    dispatch(data) {
      if (data.protocol_version === undefined) data.protocol_version = 3;
      if (data.sequence === undefined) data.sequence = 0;
      if (Number.isInteger(data.request_id)) {
        if (data.run_id === undefined) data.run_id = `run-${data.request_id}`;
        if (data.attempt_id === undefined) data.attempt_id = `attempt-${data.request_id}`;
      }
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

function assertSharedBuiltinDatasetGenerator(computeCode) {
  assert.match(computeCode, /from confluence_ml\.datasets\.visualization import [^\r\n]*generate_builtin_dataset/u);
  assert.match(computeCode, /generate_builtin_dataset\(/u);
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
  assert.ok(result, JSON.stringify(harness.messages));
  assert.equal(result.protocol_version, 3);
  assert.equal(result.schema_version, 1);
  assert.equal(result.request_id, 1);
  assert.ok(Number.isInteger(result.sequence) && result.sequence > 0);
  assert.equal(result.result.algorithm, "kmeans");
  assert.equal(result.result.label_grid.length, 2);
  assert.equal(result.result.metrics.grid_assignment, "estimator predict()");
  assert.equal(result.provenance.ml_core_sha256, "2a2dee660493589131a31053b97994542d46f8e10725907c56c462d48378f5e5");
  assert.equal(harness.fetchCount, 1);
  assert.equal(harness.importCount, 1);
  assert.deepEqual(harness.packageLoads, [["scikit-learn"]]);
  const computeCode = harness.pythonRuns.find((code) => code.includes("fit_kmeans_visualization"));
  assert.ok(computeCode, "worker dispatches to the reusable K-Means core");
  assert.match(computeCode, /StandardScaler\(\)\.fit_transform\(X\)/);
});

test("local clustering accepts the reviewed built-in dataset IDs and uses the shared generator and scaler", async () => {
  const datasets = [
    "blobs", "blobs-3class", "blobs-4class", "moons", "circles", "spirals",
    "xor", "linearly-separable", "checkerboard", "iris", "wine", "breast-cancer",
  ];
  const coreSource = readFileSync(resolve(__dirname, "../../packages/ml-core/src/confluence_ml/algorithms/clustering.py"), "utf8");

  for (const [index, dataset_name] of datasets.entries()) {
    const harness = createHarness();
    await harness.dispatch({ type: "run", request_id: 30 + index, request: {
      operation: "clustering", algorithm: "kmeans", dataset_name,
      hyperparameters: { n_clusters: 3 }, noise: 0.2, n_samples: 100, resolution: 24,
    } });

    const result = harness.messages.find((message) => message.request_id === 30 + index && message.type === "result");
    assert.ok(result, `${dataset_name} must pass worker validation and dispatch`);
    assert.equal(result.result.algorithm, "kmeans");
    assert.equal(harness.fetchCount, 1, `${dataset_name} should reach runtime initialization after validation`);
    assert.equal(harness.computationCount, 1);
    const computeCode = harness.pythonRuns.find((code) => code.includes("prepare_clustering_visualization_features"));
    assert.ok(computeCode, `${dataset_name} should reach the shared clustering operation`);
    assert.match(computeCode, /from confluence_ml\.datasets\.visualization import generate_builtin_dataset/u);
    assert.match(computeCode, /generate_builtin_dataset\(/u);
    assert.match(computeCode, /prepare_clustering_visualization_features\(X\)/u);
  }

  assert.match(coreSource, /StandardScaler\(\)\.fit_transform\(values\)/u);
  assert.match(coreSource, /PCA\(n_components=2, random_state=42\)/u);
});

test("local clustering rejects registry-only datasets before loading runtime assets", async () => {
  const harness = createHarness();
  await harness.dispatch({ type: "run", request_id: 42, request: {
    operation: "clustering", algorithm: "kmeans", dataset_name: "mall-customers",
    hyperparameters: { n_clusters: 3 }, noise: 0.2, n_samples: 100, resolution: 24,
  } });

  assert.ok(harness.messages.some((message) => message.request_id === 42 && message.type === "error"));
  assert.equal(harness.fetchCount, 0);
  assert.equal(harness.importCount, 0);
  assert.equal(harness.computationCount, 0);
});

test("local clustering Elbow delegates its bounded series to the extracted core", async () => {
  const harness = createHarness();
  await harness.dispatch({ type: "run", request_id: 2, request: {
    operation: "clustering-elbow", algorithm: "kmeans", dataset_name: "blobs",
    hyperparameters: {}, noise: 0.5, n_samples: 300, k_min: 2, k_max: 10,
  } });
  const result = harness.messages.find((message) => message.type === "result");
  assert.ok(result, JSON.stringify(harness.messages));
  assert.deepEqual(result.result.k_values, [2, 3, 4, 5, 6, 7, 8, 9, 10]);
  assert.deepEqual(result.result.inertias, [9, 8, 7, 6, 5, 4, 3, 2, 1]);
  assert.equal(result.provenance.ml_core_sha256, "2a2dee660493589131a31053b97994542d46f8e10725907c56c462d48378f5e5");
  assert.deepEqual(harness.packageLoads, [["scikit-learn"]]);
  const computeCode = harness.pythonRuns.find((code) => code.includes("compute_clustering_elbow"));
  assert.ok(computeCode, "worker dispatches to the reusable Elbow kernel");
  assert.match(computeCode, /generate_builtin_dataset/u);
});

test("local Algorithm Race delegates seeded holdout models and surfaces to ml-core", async () => {
  const harness = createHarness();
  await harness.dispatch({ type: "run", request_id: 21, request: {
    operation: "algorithm-race", algorithms: ["logistic-regression", "decision-tree"],
    dataset_name: "blobs", noise: 0.3, n_samples: 100, resolution: 12,
  } });
  const result = harness.messages.find((message) => message.request_id === 21 && message.type === "result");
  assert.ok(result);
  assert.equal(result.result.results.length, 2);
  assert.equal(result.result.results[0].n_test, 20);
  assert.equal(result.result.results[0].random_state, 42);
  assert.equal(result.provenance.scikit_image_version, null);
  assert.deepEqual(harness.packageLoads, [["scikit-learn"]]);
  const computeCode = harness.pythonRuns.find((code) => code.includes("iter_classification_race_from_data"));
  assert.ok(computeCode, "worker dispatches to the reusable holdout and surface implementation");
  assertSharedBuiltinDatasetGenerator(computeCode);
});

test("local MLP Algorithm Race reuses the shared seeded estimator within its work budget", async () => {
  const harness = createHarness();
  await harness.dispatch({ type: "run", request_id: 211, request: {
    operation: "algorithm-race", algorithms: ["logistic-regression", "mlp"],
    dataset_name: "blobs", noise: 0.3, n_samples: 80, resolution: 40,
  } });
  const result = harness.messages.find((message) => message.request_id === 211 && message.type === "result");
  assert.ok(result, JSON.stringify(harness.messages));
  assert.deepEqual(result.result.results.map((item) => item.algorithm), ["logistic-regression", "mlp"]);
  assert.equal(result.result.results[1].n_train, 64);
  assert.equal(result.result.results[1].n_test, 16);
  assert.equal(result.result.results[1].random_state, 42);
  assert.equal(result.provenance.scikit_image_version, null);
  assert.deepEqual(harness.packageLoads, [["scikit-learn"]]);
  const computeCode = harness.pythonRuns.find((code) => code.includes("iter_classification_race_from_data"));
  assert.ok(computeCode, "MLP race dispatches through the existing shared classifier race core");
  assert.match(computeCode, /iter_classification_race_from_data\(X, y, request\["algorithms"\], request\["resolution"\]\)/u);
  assertSharedBuiltinDatasetGenerator(computeCode);
});

test("local Benchmark Suite reuses the shared MLP benchmark estimator and records the requested sample count", async () => {
  const harness = createHarness();
  await harness.dispatch({ type: "run", request_id: 212, request: {
    operation: "benchmark-suite", algorithms: ["logistic-regression", "mlp"],
    datasets: ["blobs"], noise: 0.3, n_samples: 80,
  } });
  const result = harness.messages.find((message) => message.request_id === 212 && message.type === "result");
  assert.ok(result, JSON.stringify(harness.messages));
  assert.deepEqual(result.result.results.map((item) => item.algorithm), ["logistic-regression", "mlp"]);
  assert.deepEqual(result.result.datasets, ["blobs"]);
  assert.equal(result.result.n_samples, 80);
  assert.equal(result.result.results[1].n_train, 64);
  assert.equal(result.result.results[1].n_test, 16);
  assert.equal(result.result.results[1].random_state, 42);
  assert.equal(result.provenance.scikit_image_version, null);
  assert.deepEqual(harness.packageLoads, [["scikit-learn"]]);
  const computeCode = harness.pythonRuns.find((code) => code.includes("run_classification_benchmark"));
  assert.ok(computeCode, "Benchmark Suite dispatches through the existing shared classifier benchmark core");
  assert.match(computeCode, /run_classification_benchmark\(X, y, request\["algorithms"\]\)/u);
  assertSharedBuiltinDatasetGenerator(computeCode);
});

test("Benchmark Suite rejects over-budget MLP dataset work before runtime initialization", async () => {
  const harness = createHarness();
  await harness.dispatch({ type: "run", request_id: 213, request: {
    operation: "benchmark-suite", algorithms: ["mlp", "logistic-regression"],
    datasets: ["blobs-4class", "blobs"], noise: 0.3, n_samples: 400,
  } });
  assert.ok(harness.messages.some((message) => message.request_id === 213 && message.type === "error"));
  assert.equal(harness.computationCount, 0, "over-budget MLP dataset work is rejected before entering shared Python computation");
  assert.equal(harness.fetchCount, 0, "over-budget work is rejected before Pyodide or the shared wheel loads");
});

test("Benchmark Suite enforces the MLP row ceiling before runtime initialization", async () => {
  const harness = createHarness();
  await harness.dispatch({ type: "run", request_id: 214, request: {
    operation: "benchmark-suite", algorithms: ["mlp", "logistic-regression"],
    datasets: ["blobs"], noise: 0.3, n_samples: 251,
  } });
  const error = harness.messages.find((message) => message.request_id === 214 && message.type === "error");
  assert.ok(error, JSON.stringify(harness.messages));
  assert.match(error.message, /MLP is limited to 250 rows per dataset/u);
  assert.equal(harness.computationCount, 0, "MLP over-cap work is rejected before entering shared Python computation");
  assert.equal(harness.fetchCount, 0, "MLP over-cap work is rejected before Pyodide or the shared wheel loads");
});

test("local Benchmark Suite reuses the shared bounded classifier factory for newly exposed algorithms", async () => {
  const algorithms = ["poly-svm", "extra-trees", "adaboost", "qda", "perceptron"];
  const harness = createHarness();
  await harness.dispatch({ type: "run", request_id: 215, request: {
    operation: "benchmark-suite", algorithms, datasets: ["blobs"], noise: 0.3, n_samples: 60,
  } });
  const result = harness.messages.find((message) => message.request_id === 215 && message.type === "result");
  assert.ok(result, JSON.stringify(harness.messages));
  assert.deepEqual(result.result.results.map((item) => item.algorithm), algorithms);
  assert.deepEqual(harness.packageLoads, [["scikit-learn"]]);
  const computeCode = harness.pythonRuns.find((code) => code.includes("run_classification_benchmark"));
  assert.ok(computeCode, "new benchmark algorithms use the extracted Python benchmark implementation");
  assert.match(computeCode, /run_classification_benchmark\(X, y, request\["algorithms"\]\)/u);
});

test("Benchmark Suite applies ensemble fit multipliers and rejects excessive work before runtime initialization", async () => {
  const harness = createHarness();
  await harness.dispatch({ type: "run", request_id: 216, request: {
    operation: "benchmark-suite", algorithms: ["extra-trees", "adaboost"],
    datasets: ["blobs", "moons", "circles", "iris"], noise: 0.3, n_samples: 400,
  } });
  const error = harness.messages.find((message) => message.request_id === 216 && message.type === "error");
  assert.ok(error, JSON.stringify(harness.messages));
  assert.match(error.message, /exceeds the local fit budget/u);
  assert.equal(harness.computationCount, 0, "excessive ensemble work is rejected before entering shared Python computation");
  assert.equal(harness.fetchCount, 0, "excessive ensemble work is rejected before Pyodide or the shared wheel loads");
});

test("Algorithm Race rejects unsupported models and oversized work before runtime initialization", async () => {
  for (const request of [
    { algorithms: ["decision-tree"] },
    { algorithms: ["decision-tree", "gp-classifier"] },
    { algorithms: ["decision-tree", "random-forest"], resolution: 49 },
    { algorithms: ["decision-tree", "random-forest"], n_samples: 401 },
  ]) {
    const harness = createHarness();
    await harness.dispatch({ type: "run", request_id: 22, request: {
      operation: "algorithm-race", algorithms: ["logistic-regression", "decision-tree"],
      dataset_name: "blobs", noise: 0.3, n_samples: 100, resolution: 12, ...request,
    } });
    assert.ok(harness.messages.some((message) => message.type === "error"));
    assert.equal(harness.computationCount, 0);
    assert.equal(harness.fetchCount, 0);
  }
});

test("Algorithm Race rejects an MLP plus SVM set above the combined fit and surface budget", async () => {
  const harness = createHarness();
  await harness.dispatch({ type: "run", request_id: 221, request: {
    operation: "algorithm-race",
    algorithms: ["mlp", "rbf-svm", "linear-svm", "poly-svm", "logistic-regression", "decision-tree"],
    dataset_name: "blobs", noise: 0.3, n_samples: 200, resolution: 40,
  } });
  assert.ok(harness.messages.some((message) => message.request_id === 221 && message.type === "error"));
  assert.equal(harness.computationCount, 0, "over-budget MLP+SVM work is rejected before entering shared Python computation");
  assert.equal(harness.fetchCount, 0, "over-budget work is rejected before Pyodide or the shared wheel loads");
});

test("local decision path delegates fit and trace to the shared classifier core", async () => {
  const harness = createHarness();
  await harness.dispatch({ type: "run", request_id: 3, request: {
    operation: "decision-path", algorithm: "decision-tree", dataset_name: "blobs",
    hyperparameters: { max_depth: 4 }, point: [0, 0], noise: 0.5, n_samples: 80,
  } });
  const result = harness.messages.find((message) => message.type === "result");
  assert.ok(result, JSON.stringify(harness.messages));
  assert.equal(result.result.model_type, "tree");
  assert.equal(result.result.prediction, 0);
  assert.deepEqual(result.result.path, ["Feature 1 <= 0.500 → left", "Leaf: class 0"]);
  const computeCode = harness.pythonRuns.find((code) => code.includes("compute_decision_path_from_data"));
  assert.ok(computeCode, "worker dispatches to the shared decision-path kernel");
  assert.match(computeCode, /generate_builtin_dataset/u);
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

test("local multiclass permutation importance uses the selected seeded fixture", async () => {
  const harness = createHarness();
  await harness.dispatch({ type: "run", request_id: 81, request: {
    operation: "permutation", algorithm: "logistic-regression", dataset_name: "blobs-3class",
    hyperparameters: { C: 1 }, noise: 0.3, n_samples: 12,
    scoring: "f1_macro", n_repeats: 3, random_state: 42,
  } });
  assert.ok(harness.messages.some((message) => message.request_id === 81 && message.type === "result"));
  const computeCode = harness.pythonRuns.find((code) => code.includes("held_out_permutation_importance"));
  assertSharedBuiltinDatasetGenerator(computeCode);
});

test("local CSV permutation importance uses mapped rows and the shared holdout implementation", async () => {
  const harness = createHarness();
  const X = Array.from({ length: 120 }, (_, index) => [index / 10, (index % 7) / 3]);
  const y = Array.from({ length: 120 }, (_, index) => index % 2);
  await harness.dispatch({ type: "run", request_id: 801, request: {
    operation: "uploaded-permutation", algorithm: "logistic-regression", hyperparameters: { C: 1 },
    X, y, feature_names: ["length", "width"], class_names: ["A", "B"],
    source_sha256: "a".repeat(64), row_ids: Array.from({ length: 120 }, (_, index) => `${"a".repeat(64)}:${index}`),
    scoring: "balanced_accuracy", n_repeats: 3, random_state: 42,
  } });
  const result = harness.messages.find((message) => message.request_id === 801 && message.type === "result");
  assert.ok(result, JSON.stringify(harness.messages));
  assert.equal(result.result.scoring, "balanced_accuracy");
  assert.equal(result.result.n_repeats, 3);
  assert.equal(result.provenance.scikit_image_version, null);
  assert.deepEqual(harness.packageLoads, [["scikit-learn"]]);
  const computeCode = harness.pythonRuns.find((code) => code.includes("held_out_permutation_importance"));
  assert.ok(computeCode);
  assert.match(computeCode, /X = np\.asarray\(request\["X"\], dtype=float\)/);
  assert.match(computeCode, /Pipeline\(\[\("scale", StandardScaler\(\)\), \("classifier",/);
  assert.match(computeCode, /request\["feature_names"\]/);
});

test("local CSV permutation rejects stale provenance and unsupported work before Pyodide loads", async () => {
  const X = Array.from({ length: 120 }, (_, index) => [index / 10, (index % 7) / 3]);
  const y = Array.from({ length: 120 }, (_, index) => index % 2);
  const base = {
    operation: "uploaded-permutation", algorithm: "logistic-regression", hyperparameters: { C: 1 },
    X, y, feature_names: ["length", "width"], class_names: ["A", "B"],
    source_sha256: "b".repeat(64), row_ids: Array.from({ length: 120 }, (_, index) => `${"b".repeat(64)}:${index}`),
    scoring: "accuracy", n_repeats: 3, random_state: 42,
  };
  const invalid = [
    { ...base, source_sha256: "c".repeat(64) },
    { ...base, y: y.map(() => 0) },
    { ...base, n_repeats: 6 },
    { ...base, scoring: "roc_auc" },
    { ...base, unexpected: true },
  ];
  for (const [index, request] of invalid.entries()) {
    const harness = createHarness();
    const requestId = 802 + index;
    await harness.dispatch({ type: "run", request_id: requestId, request });
    assert.ok(harness.messages.some((message) => message.request_id === requestId && message.type === "error"));
    assert.equal(harness.computationCount, 0);
    assert.equal(harness.fetchCount, 0);
  }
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
  assert.equal(result.provenance.ml_core_sha256, "2a2dee660493589131a31053b97994542d46f8e10725907c56c462d48378f5e5");
  assert.deepEqual(harness.packageLoads, [["scikit-learn"]]);
  const computeCode = harness.pythonRuns.find((code) => code.includes("held_out_calibration_diagnostics"));
  assert.ok(computeCode, "worker dispatches to shared Python calibration diagnostics");
  assert.match(computeCode, /n_bins=request\["n_bins"\]/);
  assert.match(computeCode, /random_state=request\["random_state"\]/);
});

test("local CSV calibration uses mapped values and the shared holdout implementation", async () => {
  const harness = createHarness();
  const X = Array.from({ length: 120 }, (_, index) => [index / 10, (index % 7) / 3]);
  const y = Array.from({ length: 120 }, (_, index) => index % 2);
  const hash = "d".repeat(64);
  await harness.dispatch({ type: "run", request_id: 821, request: {
    operation: "uploaded-calibration", algorithm: "logistic-regression", hyperparameters: { C: 1 },
    X, y, feature_names: ["length", "width"], class_names: ["control", "case"],
    source_sha256: hash, row_ids: Array.from({ length: 120 }, (_, index) => `${hash}:${index}`),
    n_bins: 10, random_state: 42,
  } });
  const result = harness.messages.find((message) => message.request_id === 821 && message.type === "result");
  assert.ok(result);
  assert.equal(result.result.brier_score, 0.12);
  assert.equal(result.result.score_semantics, "raw_model_probabilities_uncalibrated");
  assert.equal(result.result.calibrator_fitted, false);
  assert.equal(result.provenance.scikit_image_version, null);
  assert.deepEqual(harness.packageLoads, [["scikit-learn"]]);
  const computeCode = harness.pythonRuns.find((code) => code.includes("held_out_calibration_diagnostics"));
  assert.ok(computeCode);
  assert.match(computeCode, /estimator, request\["X"\], request\["y"\]/);
  assert.match(computeCode, /Pipeline\(\[\("scale", StandardScaler\(\)\), \("classifier",/);
  assert.match(computeCode, /request\["n_bins"\]/);
});

test("local CSV calibration rejects stale provenance and unsupported input before runtime loading", async () => {
  const X = Array.from({ length: 120 }, (_, index) => [index / 10, (index % 7) / 3]);
  const y = Array.from({ length: 120 }, (_, index) => index % 2);
  const hash = "e".repeat(64);
  const base = {
    operation: "uploaded-calibration", algorithm: "logistic-regression", hyperparameters: { C: 1 },
    X, y, feature_names: ["length", "width"], class_names: ["control", "case"],
    source_sha256: hash, row_ids: Array.from({ length: 120 }, (_, index) => `${hash}:${index}`),
    n_bins: 10, random_state: 42,
  };
  for (const [index, request] of [
    { ...base, source_sha256: "f".repeat(64) },
    { ...base, y: y.map(() => 0) },
    { ...base, n_bins: 21 },
    { ...base, untrusted: true },
  ].entries()) {
    const harness = createHarness();
    const requestId = 822 + index;
    await harness.dispatch({ type: "run", request_id: requestId, request });
    assert.ok(harness.messages.some((message) => message.request_id === requestId && message.type === "error"));
    assert.equal(harness.computationCount, 0);
    assert.equal(harness.fetchCount, 0);
  }
});

test("local CSV group diagnostics reuse mapped rows with train-only scaling and a training-derived cutoff", async () => {
  const harness = createHarness();
  const X = Array.from({ length: 120 }, (_, index) => [index / 10, (index % 7) / 3, (index % 11) / 5]);
  const y = Array.from({ length: 120 }, (_, index) => index % 2);
  const hash = "a".repeat(64);
  await harness.dispatch({ type: "run", request_id: 831, request: {
    operation: "uploaded-fairness", algorithm: "logistic-regression", hyperparameters: { C: 1 },
    X, y, feature_names: ["length", "width", "density"], class_names: ["control", "case"],
    source_sha256: hash, row_ids: Array.from({ length: 120 }, (_, index) => `${hash}:${index}`),
    group_feature_index: 2, group_quantile: 0.5, random_state: 42,
  } });
  const result = harness.messages.find((message) => message.request_id === 831 && message.type === "result");
  assert.ok(result);
  assert.equal(result.provenance.scikit_image_version, null);
  assert.deepEqual(harness.packageLoads, [["scikit-learn"]]);
  const computeCode = harness.pythonRuns.find((code) => code.includes("held_out_group_diagnostics"));
  assert.ok(computeCode);
  assert.match(computeCode, /request\["X"\], request\["y"\], request\["feature_names"\]/);
  assert.match(computeCode, /Pipeline\(\[\("scale", StandardScaler\(\)\), \("classifier",/);
  assert.match(computeCode, /group_feature_index=request\["group_feature_index"\]/);
});

test("local CSV group diagnostics reject stale provenance and malformed group contracts before runtime loading", async () => {
  const X = Array.from({ length: 120 }, (_, index) => [index / 10, (index % 7) / 3]);
  const y = Array.from({ length: 120 }, (_, index) => index % 2);
  const hash = "9".repeat(64);
  const base = {
    operation: "uploaded-fairness", algorithm: "logistic-regression", hyperparameters: { C: 1 },
    X, y, feature_names: ["length", "width"], class_names: ["control", "case"],
    source_sha256: hash, row_ids: Array.from({ length: 120 }, (_, index) => `${hash}:${index}`),
    group_feature_index: 0, group_quantile: 0.5, random_state: 42,
  };
  for (const [index, request] of [
    { ...base, source_sha256: "8".repeat(64) },
    { ...base, group_feature_index: 2 },
    { ...base, group_quantile: 0.9 },
    { ...base, y: y.map(() => 0) },
    { ...base, untrusted: true },
  ].entries()) {
    const harness = createHarness();
    const requestId = 832 + index;
    await harness.dispatch({ type: "run", request_id: requestId, request });
    assert.ok(harness.messages.some((message) => message.request_id === requestId && message.type === "error"));
    assert.equal(harness.computationCount, 0);
    assert.equal(harness.fetchCount, 0);
  }
});

test("local calibration uses the selected seeded binary fixture and excludes multiclass fixtures", async () => {
  for (const [index, dataset_name] of ["moons", "circles", "spirals", "xor", "linearly-separable", "checkerboard"].entries()) {
    const harness = createHarness();
    const requestId = 83 + index;
    await harness.dispatch({ type: "run", request_id: requestId, request: {
      operation: "calibration", algorithm: "logistic-regression", dataset_name,
      hyperparameters: { C: 1 }, noise: 0.3, n_samples: 120, n_bins: 10, random_state: 42,
    } });
    assert.ok(harness.messages.some((message) => message.request_id === requestId && message.type === "result"), dataset_name);
    const computeCode = harness.pythonRuns.find((code) => code.includes("held_out_calibration_diagnostics"));
    assertSharedBuiltinDatasetGenerator(computeCode);
  }
  for (const dataset_name of ["blobs-3class", "blobs-4class", "__proto__"]) {
    const harness = createHarness();
    await harness.dispatch({ type: "run", request_id: 89, request: {
      operation: "calibration", algorithm: "logistic-regression", dataset_name,
      hyperparameters: { C: 1 }, noise: 0.3, n_samples: 120, n_bins: 10, random_state: 42,
    } });
    assert.equal(harness.messages.at(-1).type, "error", dataset_name);
    assert.equal(harness.computationCount, 0, dataset_name);
    assert.equal(harness.fetchCount, 0, dataset_name);
  }
});

test("local calibration rejects unsupported estimator, sample, bin, seed and extra-field inputs before runtime loading", async () => {
  for (const request of [
    { operation: "calibration", algorithm: "gp-classifier", dataset_name: "blobs", hyperparameters: { length_scale: 1 }, noise: 0.4, n_samples: 100, n_bins: 10, random_state: 42 },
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
  assert.equal(result.provenance.ml_core_sha256, "2a2dee660493589131a31053b97994542d46f8e10725907c56c462d48378f5e5");
  assert.deepEqual(harness.packageLoads, [["scikit-learn"]]);
  const computeCode = harness.pythonRuns.find((code) => code.includes("held_out_group_diagnostics"));
  assert.ok(computeCode, "worker dispatches to the shared Python subgroup diagnostic");
  assert.match(computeCode, /group_feature_index=0 if request\["group_feature"\] == "feature-1" else 1/);
  assert.match(computeCode, /group_quantile=request\["group_quantile"\]/);
});

test("local subgroup and shift diagnostics use the selected seeded binary fixtures", async () => {
  const controls = [
    ["fairness", { group_feature: "feature-1", group_quantile: 0.5, random_state: 42 }, "held_out_group_diagnostics"],
    ["robustness", { shift_kind: "covariate", shift_feature: "feature-1", shift_value: 0.25, positive_prevalence: 0.5, random_state: 42 }, "held_out_shift_diagnostics"],
  ];
  for (const [operation, options, coreFunction] of controls) {
    for (const [index, dataset_name] of ["moons", "circles", "spirals", "xor", "linearly-separable", "checkerboard"].entries()) {
      const harness = createHarness();
      const requestId = 120 + index + (operation === "robustness" ? 10 : 0);
      await harness.dispatch({ type: "run", request_id: requestId, request: {
        operation, algorithm: "logistic-regression", dataset_name, hyperparameters: { C: 1 },
        noise: 0.3, n_samples: 120, ...options,
      } });
      assert.ok(harness.messages.some((message) => message.request_id === requestId && message.type === "result"), `${operation}/${dataset_name}`);
      const computeCode = harness.pythonRuns.find((code) => code.includes(coreFunction));
      assertSharedBuiltinDatasetGenerator(computeCode);
    }
    for (const dataset_name of ["blobs-3class", "blobs-4class", "__proto__"]) {
      const harness = createHarness();
      await harness.dispatch({ type: "run", request_id: 139, request: {
        operation, algorithm: "logistic-regression", dataset_name, hyperparameters: { C: 1 },
        noise: 0.3, n_samples: 120,
        ...(operation === "fairness"
          ? { group_feature: "feature-1", group_quantile: 0.5, random_state: 42 }
          : { shift_kind: "covariate", shift_feature: "feature-1", shift_value: 0.25, positive_prevalence: 0.5, random_state: 42 }),
      } });
      assert.equal(harness.messages.at(-1).type, "error", `${operation}/${dataset_name}`);
      assert.equal(harness.computationCount, 0, `${operation}/${dataset_name}`);
      assert.equal(harness.fetchCount, 0, `${operation}/${dataset_name}`);
    }
  }
});

test("local subgroup diagnostics reject unbounded and untrusted group settings before runtime loading", async () => {
  for (const request of [
    { operation: "fairness", algorithm: "mlp", dataset_name: "blobs", hyperparameters: { hidden_layer_sizes: 32 }, noise: 0.8, n_samples: 160, group_feature: "feature-1", group_quantile: 0.5, random_state: 42 },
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
    { ...valid, algorithm: "gp-classifier", hyperparameters: { length_scale: 1 } },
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

test("synthetic permutation, calibration, fairness and robustness dispatch the expanded shared classifier set", async () => {
  const cases = [
    ["permutation", { scoring: "balanced_accuracy", n_repeats: 3, random_state: 42 }, "held_out_permutation_importance"],
    ["calibration", { n_bins: 10, random_state: 42 }, "held_out_calibration_diagnostics"],
    ["fairness", { group_feature: "feature-1", group_quantile: 0.5, random_state: 42 }, "held_out_group_diagnostics"],
    ["robustness", { shift_kind: "covariate", shift_feature: "feature-1", shift_value: 0.25, positive_prevalence: 0.5, random_state: 42 }, "held_out_shift_diagnostics"],
  ];
  const classifiers = [
    ["logistic-regression", { C: 1 }], ["knn", { n_neighbors: 5 }], ["decision-tree", { max_depth: 5 }],
    ["rbf-svm", { C: 1 }], ["linear-svm", { C: 1 }], ["poly-svm", { C: 1, degree: 3 }],
    ["random-forest", { n_estimators: 20 }], ["extra-trees", { n_estimators: 20 }],
    ["adaboost", { n_estimators: 20 }], ["gradient-boosting", { n_estimators: 20 }],
    ["gaussian-nb", { var_smoothing: 1e-9 }], ["qda", { reg_param: 0.01 }], ["perceptron", { alpha: 0.0001 }],
  ];
  let requestId = 920;
  for (const [operation, controls, coreFunction] of cases) {
    for (const [algorithm, hyperparameters] of classifiers) {
      const harness = createHarness();
      const id = requestId++;
      await harness.dispatch({ type: "run", request_id: id, request: {
        operation, algorithm, dataset_name: "blobs", hyperparameters,
        noise: 0.4, n_samples: 120, ...controls,
      } });
      assert.ok(harness.messages.some((message) => message.request_id === id && message.type === "result"), `${operation}/${algorithm}`);
      assert.ok(harness.pythonRuns.some((code) => code.includes(coreFunction)), `${operation}/${algorithm} delegates to its shared Python implementation`);
      assert.deepEqual(harness.packageLoads, [["scikit-learn"]]);
    }
  }
});

test("expanded synthetic diagnostics enforce the expensive-fit row cap before Python starts", async () => {
  const harness = createHarness();
  await harness.dispatch({ type: "run", request_id: 924, request: {
    operation: "permutation", algorithm: "linear-svm", dataset_name: "blobs", hyperparameters: { C: 1 },
    noise: 0.4, n_samples: 401, scoring: "accuracy", n_repeats: 2, random_state: 42,
  } });
  assert.equal(harness.computationCount, 0);
  assert.match(harness.messages.find((message) => message.request_id === 924 && message.type === "error").message, /400 synthetic rows/u);
});

test("synthetic diagnostic operations reject inherited dataset names before loading Pyodide", async () => {
  const cases = [
    { operation: "synthetic-classification", algorithm: "gaussian-nb", hyperparameters: { var_smoothing: 1e-9 }, resolution: 40 },
    { operation: "autopsy", algorithm: "decision-tree", hyperparameters: { max_depth: 5 }, test_fraction: 0.25, random_state: 42, max_cases: 1, neighbor_count: 1 },
    { operation: "permutation", algorithm: "logistic-regression", hyperparameters: { C: 1 }, scoring: "accuracy", n_repeats: 3, random_state: 42 },
  ];
  for (const [index, request] of cases.entries()) {
    const harness = createHarness();
    const requestId = 925 + index;
    await harness.dispatch({ type: "run", request_id: requestId, request: {
      ...request, dataset_name: "__proto__", noise: 0.3, n_samples: 120,
    } });
    assert.ok(harness.messages.some((message) => message.request_id === requestId && message.type === "error"), request.operation);
    assert.equal(harness.computationCount, 0, request.operation);
    assert.equal(harness.fetchCount, 0, request.operation);
  }
});

test("uploaded classification uses bounded mapped rows through the shared Python core", async () => {
  const harness = createHarness();
  const X = Array.from({ length: 10 }, (_, index) => [index / 10, (index % 3) / 3]);
  const y = [0, 1, 0, 1, 0, 1, 0, 1, 0, 1];
  await harness.dispatch({ type: "run", request_id: 180, request: {
    operation: "uploaded-classification", algorithm: "logistic-regression", hyperparameters: { C: 1 },
    X, y, feature_names: ["feature_1", "feature_2"], class_names: ["control", "case"], resolution: 20,
  } });
  const result = harness.messages.find((message) => message.request_id === 180 && message.type === "result");
  assert.ok(result);
  assert.equal(result.result.algorithm, "logistic-regression");
  assert.deepEqual(result.result.points.y, y);
  assert.deepEqual(result.result.viz_metadata.class_names, ["control", "case"]);
  assert.equal(result.provenance.scikit_image_version, "0.25.0");
  assert.equal(result.provenance.ml_core_sha256, "2a2dee660493589131a31053b97994542d46f8e10725907c56c462d48378f5e5");
  assert.deepEqual(harness.packageLoads, [["scikit-learn", "scikit-image"]]);
  assert.ok(harness.pythonRuns.some((code) => code.includes("run_uploaded_classification_visualization")));
});

test("synthetic classification reuses the shared Python pipeline for additional bounded registry models", async () => {
  const harness = createHarness();
  await harness.dispatch({ type: "run", request_id: 179, request: {
    operation: "synthetic-classification", algorithm: "linear-svm", dataset_name: "blobs",
    hyperparameters: { C: 1 }, noise: 0.4, n_samples: 120, resolution: 40,
  } });
  const result = harness.messages.find((message) => message.request_id === 179 && message.type === "result");
  assert.ok(result);
  assert.equal(result.result.algorithm, "linear-svm");
  assert.equal(result.result.points.y.length, 120);
  assert.deepEqual(result.result.viz_metadata.class_names, ["Class 0", "Class 1"]);
  assert.equal(result.provenance.seed, 42);
  assert.ok(harness.pythonRuns.some((code) => code.includes("generate_builtin_dataset")));
  assert.ok(harness.pythonRuns.some((code) => code.includes("run_uploaded_classification_visualization")));
  assert.deepEqual(harness.packageLoads, [["scikit-learn", "scikit-image"]]);
});

test("synthetic multiclass worker preserves encoded labels and omits binary contours", async () => {
  const harness = createHarness();
  await harness.dispatch({ type: "run", request_id: 177, request: {
    operation: "synthetic-classification", algorithm: "gaussian-nb", dataset_name: "blobs-3class",
    hyperparameters: { var_smoothing: 1e-9 }, noise: 0.5, n_samples: 120, resolution: 40,
  } });
  const result = harness.messages.find((message) => message.request_id === 177 && message.type === "result");
  assert.ok(result);
  assert.equal(result.result.points.y.length, 120);
  assert.deepEqual(result.result.viz_metadata.class_names, ["Class 0", "Class 1", "Class 2"]);
  assert.deepEqual(result.result.contour_lines, []);
  assert.ok(result.result.grid.flat().every((value) => Number.isInteger(value) && value >= 0 && value < 3));
  const computeCode = harness.pythonRuns.find((code) => code.includes("run_uploaded_classification_visualization"));
  assertSharedBuiltinDatasetGenerator(computeCode);
  assert.match(computeCode, /class_count == 2/);
});

test("local classification runs the other seeded synthetic fixtures through ml-core", async () => {
  for (const [index, dataset_name] of ["moons", "circles", "spirals", "xor", "linearly-separable", "checkerboard"].entries()) {
    const harness = createHarness();
    await harness.dispatch({ type: "run", request_id: 180 + index, request: {
      operation: "synthetic-classification", algorithm: "gaussian-nb", dataset_name,
      hyperparameters: { var_smoothing: 1e-9 }, noise: 0.3, n_samples: 120, resolution: 40,
    } });
    assert.ok(harness.messages.some((message) => message.request_id === 180 + index && message.type === "result"), dataset_name);
    const computeCode = harness.pythonRuns.find((code) => code.includes("run_uploaded_classification_visualization"));
    assertSharedBuiltinDatasetGenerator(computeCode);
  }
});

test("synthetic classification enforces estimator-specific limits before loading Pyodide", async () => {
  for (const request of [
    { algorithm: "gp-classifier", hyperparameters: { length_scale: 1 }, n_samples: 31, resolution: 20 },
    { algorithm: "mlp", hyperparameters: { hidden_layer_sizes: 32 }, n_samples: 200, resolution: 41 },
    { algorithm: "linear-svm", hyperparameters: { C: 1 }, n_samples: 401, resolution: 40 },
  ]) {
    const harness = createHarness();
    await harness.dispatch({ type: "run", request_id: 178, request: {
      operation: "synthetic-classification", dataset_name: "blobs", noise: 0.4, ...request,
    } });
    assert.equal(harness.computationCount, 0);
    assert.ok(harness.messages.some((message) => message.type === "error"));
  }
});

test("uploaded classification accepts bounded multi-feature rows and preserves measured PCA metadata", async () => {
  const harness = createHarness();
  const X = Array.from({ length: 10 }, (_, index) => [index, index + 1, index + 2, index + 3]);
  const y = [0, 1, 0, 1, 0, 1, 0, 1, 0, 1];
  await harness.dispatch({ type: "run", request_id: 182, request: {
    operation: "uploaded-classification", algorithm: "decision-tree", hyperparameters: { max_depth: 3 },
    X, y, feature_names: ["a", "b", "c", "d"], class_names: ["control", "case"], resolution: 20,
  } });
  const result = harness.messages.find((message) => message.request_id === 182 && message.type === "result");
  assert.ok(result);
  assert.equal(result.result.points.X[0].length, 2);
  assert.equal(result.result.viz_metadata.original_features, 4);
  assert.equal(result.result.viz_metadata.pca_applied, true);
  assert.deepEqual(result.result.viz_metadata.explained_variance_ratio, [0.6, 0.3]);
});

test("uploaded multiclass GaussianNB returns encoded class-grid semantics", async () => {
  const harness = createHarness();
  const X = Array.from({ length: 12 }, (_, index) => [index / 10, (index % 4) / 4]);
  const y = Array.from({ length: 12 }, (_, index) => index % 3);
  await harness.dispatch({ type: "run", request_id: 185, request: {
    operation: "uploaded-classification", algorithm: "gaussian-nb", hyperparameters: { var_smoothing: 1e-9 },
    X, y, feature_names: ["x", "y"], class_names: ["blue", "green", "red"], resolution: 20,
  } });
  const result = harness.messages.find((message) => message.request_id === 185 && message.type === "result");
  assert.ok(result);
  assert.deepEqual(result.result.viz_metadata.class_names, ["blue", "green", "red"]);
  assert.deepEqual(result.result.contour_lines, []);
  assert.ok(result.result.grid.flat().every((value) => Number.isInteger(value) && value >= 0 && value < 3));
});

test("uploaded classification admits every shared classifier only inside its bounded local budget", async () => {
  const examples = [
    ["logistic-regression", { C: 1 }], ["knn", { n_neighbors: 5 }], ["decision-tree", { max_depth: 5 }],
    ["rbf-svm", { C: 1 }], ["linear-svm", { C: 1 }], ["poly-svm", { C: 1, degree: 3 }],
    ["random-forest", { n_estimators: 100 }], ["extra-trees", { n_estimators: 100 }],
    ["adaboost", { n_estimators: 50 }], ["gradient-boosting", { n_estimators: 100 }],
    ["gaussian-nb", { var_smoothing: 1e-9 }], ["qda", { reg_param: 0.01 }],
    ["gp-classifier", { length_scale: 1 }], ["perceptron", { alpha: 0.0001 }],
    ["mlp", { hidden_layer_sizes: 100 }],
  ];
  for (const [index, [algorithm, hyperparameters]] of examples.entries()) {
    const harness = createHarness();
    await harness.dispatch({ type: "run", request_id: 260 + index, request: {
      operation: "uploaded-classification", algorithm, hyperparameters,
      X: Array.from({ length: 10 }, (_, row) => [row, (row % 3) + 0.2]),
      y: Array.from({ length: 10 }, (_, row) => row % 2),
      feature_names: ["a", "b"], class_names: ["negative", "positive"], resolution: 20,
    } });
    assert.ok(harness.messages.some((message) => message.request_id === 260 + index && message.type === "result"), algorithm);
  }
  const oversized = createHarness();
  await oversized.dispatch({ type: "run", request_id: 280, request: {
    operation: "uploaded-classification", algorithm: "linear-svm", hyperparameters: { C: 1 },
    X: Array.from({ length: 401 }, (_, row) => [row, row + 1]),
    y: Array.from({ length: 401 }, (_, row) => row % 2),
    feature_names: ["a", "b"], class_names: ["negative", "positive"], resolution: 20,
  } });
  assert.match(oversized.messages.find((message) => message.type === "error").message, /400 rows/);
  assert.equal(oversized.computationCount, 0);
});

test("uploaded classification rejects noncontiguous class codes before Python starts", async () => {
  const harness = createHarness();
  await harness.dispatch({ type: "run", request_id: 186, request: {
    operation: "uploaded-classification", algorithm: "gaussian-nb", hyperparameters: { var_smoothing: 1e-9 },
    X: Array.from({ length: 12 }, (_, index) => [index, index + 1]), y: Array.from({ length: 12 }, (_, index) => index % 2 ? 2 : 0),
    feature_names: ["x", "y"], class_names: ["blue", "red"], resolution: 20,
  } });
  const error = harness.messages.find((message) => message.request_id === 186 && message.type === "error");
  assert.ok(error);
  assert.match(error.message, /contiguous integer-coded classes/);
  assert.equal(harness.computationCount, 0);
});

test("uploaded classification rejects oversized and malformed input before Python starts", async () => {
  const harness = createHarness();
  await harness.dispatch({ type: "run", request_id: 181, request: {
    operation: "uploaded-classification", algorithm: "logistic-regression", hyperparameters: { C: 1 },
    X: Array.from({ length: 10 }, () => [1, Number.NaN]), y: [0, 1, 0, 1, 0, 1, 0, 1, 0, 1],
    feature_names: ["feature_1", "feature_2"], class_names: ["control", "case"], resolution: 20,
  } });
  const error = harness.messages.find((message) => message.request_id === 181 && message.type === "error");
  assert.ok(error);
  assert.match(error.message, /finite numeric features/);
  assert.equal(harness.computationCount, 0);
});

test("uploaded CSV Autopsy uses the shared core and train-only preprocessing", async () => {
  const harness = createHarness();
  const X = Array.from({ length: 40 }, (_, index) => [index / 10, (index % 5) * 100, (index % 3) / 100]);
  const y = Array.from({ length: 40 }, (_, index) => index % 2);
  await harness.dispatch({ type: "run", request_id: 183, request: {
    operation: "uploaded-autopsy", algorithm: "logistic-regression", hyperparameters: { C: 1 },
    X, y, feature_names: ["small", "large", "tiny"], class_names: ["control", "case"],
    source_sha256: "a".repeat(64), row_ids: X.map((_, index) => `${"a".repeat(64)}:${index}`),
    test_fraction: 0.25, random_state: 42, max_cases: 10, neighbor_count: 3,
  } });
  const result = harness.messages.find((message) => message.request_id === 183 && message.type === "result");
  assert.ok(result);
  assert.equal(result.provenance.ml_core_sha256, "2a2dee660493589131a31053b97994542d46f8e10725907c56c462d48378f5e5");
  assert.ok(harness.pythonRuns.some((code) => code.includes("build_failure_autopsy")));
  assert.ok(harness.pythonRuns.some((code) => code.includes("StandardScaler")));
  assert.ok(harness.pythonRuns.some((code) => code.includes("source_row_id")));
});

test("uploaded CSV Autopsy accepts only the 13 bounded shared API classifiers", async () => {
  const examples = [
    ["logistic-regression", { C: 1 }], ["gaussian-nb", { var_smoothing: 1e-9 }],
    ["decision-tree", { max_depth: 5 }], ["knn", { n_neighbors: 5 }],
    ["random-forest", { n_estimators: 10 }], ["extra-trees", { n_estimators: 10 }],
    ["adaboost", { n_estimators: 10 }], ["gradient-boosting", { n_estimators: 10 }],
    ["rbf-svm", { C: 1 }], ["linear-svm", { C: 1 }], ["poly-svm", { C: 1, degree: 3 }],
    ["qda", { reg_param: 0.01 }], ["perceptron", { alpha: 0.0001 }],
  ];
  for (const [index, [algorithm, hyperparameters]] of examples.entries()) {
    const harness = createHarness();
    const X = Array.from({ length: 40 }, (_, row) => [row / 10, (row % 7) / 3, (row % 5) / 2]);
    const y = Array.from({ length: 40 }, (_, row) => row % 2);
    await harness.dispatch({ type: "run", request_id: 200 + index, request: {
      operation: "uploaded-autopsy", algorithm, hyperparameters, X, y,
      feature_names: ["x1", "x2", "x3"], class_names: ["control", "case"],
      source_sha256: "b".repeat(64), row_ids: X.map((_, row) => `${"b".repeat(64)}:${row}`),
      test_fraction: 0.25, random_state: 42, max_cases: 10, neighbor_count: 3,
    } });
    assert.ok(harness.messages.some((message) => message.request_id === 200 + index && message.type === "result"), algorithm);
  }
  for (const algorithm of ["gp-classifier", "mlp"]) {
    const harness = createHarness();
    await harness.dispatch({ type: "run", request_id: 220, request: {
      operation: "uploaded-autopsy", algorithm, hyperparameters: {}, X: Array.from({ length: 40 }, (_, row) => [row, row + 1]),
      y: Array.from({ length: 40 }, (_, row) => row % 2), feature_names: ["x", "y"], class_names: ["a", "b"],
      source_sha256: "c".repeat(64), row_ids: Array.from({ length: 40 }, (_, row) => `${"c".repeat(64)}:${row}`),
      test_fraction: 0.25, random_state: 42, max_cases: 10, neighbor_count: 3,
    } });
    assert.ok(harness.messages.some((message) => message.request_id === 220 && message.type === "error"));
    assert.equal(harness.computationCount, 0);
  }
});

test("uploaded CSV Autopsy enforces expensive-fit and covariance/calibration limits before loading Python", async () => {
  const sha = "d".repeat(64);
  const cases = [
    { algorithm: "rbf-svm", hyperparameters: { C: 1 }, rows: 401, features: 2 },
    { algorithm: "poly-svm", hyperparameters: { C: 1, degree: 6 }, rows: 40, features: 2 },
    { algorithm: "perceptron", hyperparameters: { alpha: 0.0001 }, rows: 6, features: 2 },
    { algorithm: "qda", hyperparameters: { reg_param: 0.01 }, rows: 10, features: 10 },
  ];
  for (const [index, item] of cases.entries()) {
    const harness = createHarness();
    const X = Array.from({ length: item.rows }, (_, row) => Array.from({ length: item.features }, (_value, feature) => row + feature / 10));
    const y = Array.from({ length: item.rows }, (_, row) => row % 2);
    await harness.dispatch({ type: "run", request_id: 230 + index, request: {
      operation: "uploaded-autopsy", algorithm: item.algorithm, hyperparameters: item.hyperparameters,
      X, y, feature_names: Array.from({ length: item.features }, (_, feature) => `f${feature}`), class_names: ["control", "case"],
      source_sha256: sha, row_ids: X.map((_, row) => `${sha}:${row}`),
      test_fraction: 0.25, random_state: 42, max_cases: 10, neighbor_count: 3,
    } });
    assert.ok(harness.messages.some((message) => message.request_id === 230 + index && message.type === "error"), item.algorithm);
    assert.equal(harness.computationCount, 0, item.algorithm);
  }
});

test("uploaded CSV Autopsy rejects unstratifiable labels before Python starts", async () => {
  const harness = createHarness();
  await harness.dispatch({ type: "run", request_id: 184, request: {
    operation: "uploaded-autopsy", algorithm: "decision-tree", hyperparameters: { max_depth: 3 },
    X: Array.from({ length: 10 }, (_, index) => [index, index + 1]),
    y: [0, 0, 0, 0, 0, 0, 0, 0, 0, 1], feature_names: ["x", "y"],
    source_sha256: "a".repeat(64), row_ids: Array.from({ length: 10 }, (_, index) => `${"a".repeat(64)}:${index}`),
    class_names: ["majority", "rare"], test_fraction: 0.25, random_state: 42, max_cases: 10, neighbor_count: 3,
  } });
  const error = harness.messages.find((message) => message.request_id === 184 && message.type === "error");
  assert.ok(error);
  assert.match(error.message, /Each class needs at least two rows/);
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
  assert.equal(result.provenance.ml_core_sha256, "2a2dee660493589131a31053b97994542d46f8e10725907c56c462d48378f5e5");
  assert.deepEqual(harness.packageLoads, [["scikit-learn"]]);
  const computeCode = harness.pythonRuns.find((code) => code.includes("run_pipeline_experiment"));
  assert.ok(computeCode, "worker delegates preprocessing/model fit to the shared Python core");
  assert.match(computeCode, /leakage=request\["leakage"\]/);
});

test("mapped CSV pipeline loads only scikit-learn and delegates to the shared mapped Python command", async () => {
  const harness = createHarness();
  const sourceHash = "b".repeat(64);
  const rowIds = Array.from({ length: 120 }, (_, index) => `${sourceHash}:${index}`);
  await harness.dispatch({ type: "run", request_id: 89, request: {
    operation: "uploaded-pipeline",
    source_format: "csv",
    X: Array.from({ length: 120 }, (_, index) => [index / 10, (index % 7) - 3]),
    y: Array.from({ length: 120 }, (_, index) => index % 2),
    feature_names: ["measure_a", "measure_b"], target_name: "outcome", class_names: ["negative", "positive"],
    source_sha256: sourceHash, row_ids: rowIds, source_row_count: 122, excluded_row_count: 2,
    excluded_blank_target_count: 2, excluded_invalid_feature_row_count: 0, missing_feature_cell_count: 0,
    scaler: "standard", select_features: 2, pca_components: 1,
    classifier: "logistic-regression", hyperparameters: { C: 1 }, random_state: 42,
  } });
  const result = harness.messages.find((message) => message.request_id === 89 && message.type === "result");
  assert.ok(result, JSON.stringify(harness.messages));
  assert.equal(result.result.config.dataset_kind, "mapped-csv");
  assert.equal(result.result.dataset.source_sha256, sourceHash);
  assert.equal(result.result.nodes[0].fit_scope, "training rows only");
  assert.equal(result.result.evaluation_version, "binary-classification-v1");
  assert.deepEqual(result.result.split.test_row_ids, result.result.holdout_cases.map((item) => item.row_id));
  assert.deepEqual(result.result.holdout_score_order, [0, 1]);
  assert.equal(result.provenance.scikit_image_version, null);
  assert.equal(result.provenance.ml_core_sha256, "2a2dee660493589131a31053b97994542d46f8e10725907c56c462d48378f5e5");
  assert.deepEqual(harness.packageLoads, [["scikit-learn"]]);
  const computeCode = harness.pythonRuns.find((code) => code.includes("run_mapped_csv_pipeline_experiment"));
  assert.ok(computeCode, "worker delegates mapped CSV fitting to the shared Python core");
  assert.match(computeCode, /source_sha256=request\["source_sha256"\]/);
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
  assert.equal(result.provenance.ml_core_sha256, "2a2dee660493589131a31053b97994542d46f8e10725907c56c462d48378f5e5");
  assert.deepEqual(harness.packageLoads, [["scikit-learn"]]);
  const computeCode = harness.pythonRuns.find((code) => code.includes("fit_regression_grid"));
  assert.ok(computeCode, "worker dispatches to the reusable sklearn regression core");
  assert.match(computeCode, /make_regression_dataset/);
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

test("KNN Regressor local preview uses the shared sklearn factory and preserves neighbor count", async () => {
  const harness = createHarness();
  await harness.dispatch({ type: "run", request_id: 49, request: {
    operation: "regression", algorithm: "knn-regressor", dataset_name: "sine",
    hyperparameters: { n_neighbors: 7 }, noise: 0.3, n_samples: 100, resolution: 32,
  } });
  const result = harness.messages.find((message) => message.request_id === 49 && message.type === "result");
  assert.ok(result);
  assert.equal(result.result.algorithm, "knn-regressor");
  assert.deepEqual(harness.packageLoads, [["scikit-learn"]]);
  const computeCode = harness.pythonRuns.find((code) => code.includes("fit_regression_grid"));
  assert.match(computeCode, /request\["hyperparameters"\]/);
});

test("KNN Regressor rejects invalid neighbors and over-budget prediction grids before Python starts", async () => {
  for (const [requestId, patch, message] of [
    [50, { hyperparameters: { n_neighbors: 101 } }, /KNN Regressor n_neighbors/u],
    [51, { n_samples: 1000, resolution: 120 }, /KNN Regressor prediction work/u],
  ]) {
    const harness = createHarness();
    await harness.dispatch({ type: "run", request_id: requestId, request: {
      operation: "regression", algorithm: "knn-regressor", dataset_name: "sine",
      hyperparameters: { n_neighbors: 5 }, noise: 0.3, n_samples: 100, resolution: 32,
      ...patch,
    } });
    const error = harness.messages.find((entry) => entry.request_id === requestId && entry.type === "error");
    assert.ok(error);
    assert.match(error.message, message);
    assert.equal(harness.computationCount, 0);
  }
});

for (const [index, algorithm] of ["random-forest-regressor", "gradient-boosting-regressor"].entries()) {
  test(`${algorithm} local preview passes bounded estimator count to shared sklearn core`, async () => {
    const harness = createHarness();
    const requestId = 52 + index;
    await harness.dispatch({ type: "run", request_id: requestId, request: {
      operation: "regression", algorithm, dataset_name: "sine",
      hyperparameters: { n_estimators: 12 }, noise: 0.3, n_samples: 100, resolution: 32,
    } });
    const result = harness.messages.find((message) => message.request_id === requestId && message.type === "result");
    assert.ok(result);
    assert.equal(result.result.algorithm, algorithm);
    assert.deepEqual(harness.packageLoads, [["scikit-learn"]]);
    const computeCode = harness.pythonRuns.find((code) => code.includes("fit_regression_grid"));
    assert.match(computeCode, /request\["hyperparameters"\]/);
  });
}

test("tree ensemble regression rejects excessive work and estimator counts before Python starts", async () => {
  for (const [requestId, patch, message] of [
    [54, { hyperparameters: { n_estimators: 101 } }, /n_estimators must be an integer/u],
    [55, { n_samples: 1000, resolution: 120, hyperparameters: { n_estimators: 100 } }, /prediction-work budget/u],
  ]) {
    const harness = createHarness();
    await harness.dispatch({ type: "run", request_id: requestId, request: {
      operation: "regression", algorithm: "random-forest-regressor", dataset_name: "sine",
      hyperparameters: { n_estimators: 12 }, noise: 0.3, n_samples: 100, resolution: 32,
      ...patch,
    } });
    const error = harness.messages.find((entry) => entry.request_id === requestId && entry.type === "error");
    assert.ok(error);
    assert.match(error.message, message);
    assert.equal(harness.computationCount, 0);
  }
});

test("Gaussian Process returns measured posterior standard deviations through the shared core", async () => {
  const harness = createHarness();
  await harness.dispatch({ type: "run", request_id: 56, request: {
    operation: "regression", algorithm: "gaussian-process-regressor", dataset_name: "sine",
    hyperparameters: { alpha: 0.02 }, noise: 0.3, n_samples: 100, resolution: 32,
  } });
  const result = harness.messages.find((message) => message.request_id === 56 && message.type === "result");
  assert.ok(result);
  assert.deepEqual(result.result.uncertainty_grid, [[0.2, 0.1], [0.4, 0.3]]);
  const computeCode = harness.pythonRuns.find((code) => code.includes("fit_regression_grid"));
  assert.match(computeCode, /return_uncertainty=True/);
  assert.match(computeCode, /uncertainty_grid\.tolist\(\)/);
});

test("bundled sklearn Diabetes presets dispatch through the shared seeded loader", async () => {
  for (const [index, dataset_name] of ["diabetes", "diabetes-full"].entries()) {
    const harness = createHarness();
    const requestId = 63 + index;
    await harness.dispatch({ type: "run", request_id: requestId, request: {
      operation: "regression", algorithm: "linear-regression", dataset_name,
      hyperparameters: {}, noise: 0, n_samples: 100, resolution: 32,
    } });
    assert.ok(harness.messages.some((message) => message.request_id === requestId && message.type === "result"));
    const computeCode = harness.pythonRuns.find((code) => code.includes("make_regression_dataset"));
    assert.match(computeCode, /make_regression_dataset\(dataset_name=request\["dataset_name"\]/u);
    assert.match(computeCode, /prepare_regression_visualization_features\(X, request\["algorithm"\], request\["dataset_name"\]\)/u);
    assert.deepEqual(harness.packageLoads, [["scikit-learn"]]);
  }
});

test("Gaussian Process rejects invalid alpha and over-budget posterior grids before Python starts", async () => {
  for (const [requestId, patch, message] of [
    [57, { hyperparameters: { alpha: 0 } }, /Gaussian Process alpha must be between/u],
    [58, { n_samples: 200, resolution: 60 }, /cubic-fit and posterior-grid budget/u],
  ]) {
    const harness = createHarness();
    await harness.dispatch({ type: "run", request_id: requestId, request: {
      operation: "regression", algorithm: "gaussian-process-regressor", dataset_name: "sine",
      hyperparameters: { alpha: 0.02 }, noise: 0.3, n_samples: 100, resolution: 32,
      ...patch,
    } });
    const error = harness.messages.find((entry) => entry.request_id === requestId && entry.type === "error");
    assert.ok(error);
    assert.match(error.message, message);
    assert.equal(harness.computationCount, 0);
  }
});

test("MLP Regressor forwards its bounded hidden width to the existing shared estimator", async () => {
  const harness = createHarness();
  await harness.dispatch({ type: "run", request_id: 59, request: {
    operation: "regression", algorithm: "mlp-regressor", dataset_name: "sine",
    hyperparameters: { hidden_layer_sizes: 32 }, noise: 0.3, n_samples: 100, resolution: 32,
  } });
  const result = harness.messages.find((message) => message.request_id === 59 && message.type === "result");
  assert.ok(result);
  assert.equal(result.result.algorithm, "mlp-regressor");
  const computeCode = harness.pythonRuns.find((code) => code.includes("fit_regression_grid"));
  assert.match(computeCode, /request\["hyperparameters"\]/);
});

test("MLP Regressor rejects unsafe hidden widths and work before Python starts", async () => {
  for (const [requestId, patch, message] of [
    [60, { hyperparameters: { hidden_layer_sizes: 101 } }, /hidden_layer_sizes must be an integer/u],
    [61, { n_samples: 251 }, /training and prediction-work budget/u],
    [62, { n_samples: 250, resolution: 60, hyperparameters: { hidden_layer_sizes: 100 } }, /training and prediction-work budget/u],
  ]) {
    const harness = createHarness();
    await harness.dispatch({ type: "run", request_id: requestId, request: {
      operation: "regression", algorithm: "mlp-regressor", dataset_name: "sine",
      hyperparameters: { hidden_layer_sizes: 32 }, noise: 0.3, n_samples: 100, resolution: 32,
      ...patch,
    } });
    const error = harness.messages.find((entry) => entry.request_id === requestId && entry.type === "error");
    assert.ok(error);
    assert.match(error.message, message);
    assert.equal(harness.computationCount, 0);
  }
});

test("local regression metrics call the shared five-fold Python implementation", async () => {
  const harness = createHarness();
  await harness.dispatch({ type: "run", request_id: 65, request: {
    operation: "regression-metrics", algorithm: "ridge", dataset_name: "diabetes-full",
    hyperparameters: { alpha: 0.75 }, noise: 0, n_samples: 60,
  } });
  const result = harness.messages.find((message) => message.request_id === 65 && message.type === "result");
  assert.ok(result);
  assert.equal(result.result.r2, 0.8);
  assert.equal(result.result.actual.length, 2);
  assert.equal(result.provenance.scikit_image_version, null);
  assert.deepEqual(harness.packageLoads, [["scikit-learn"]]);
  const computeCode = harness.pythonRuns.find((code) => code.includes("compute_regression_metrics"));
  assert.ok(computeCode, "worker dispatches to the extracted five-fold regression metric implementation");
  assert.match(computeCode, /request\["dataset_name"\]/u);
  assert.match(computeCode, /request\["hyperparameters"\]/u);
});

test("local classification metrics use shared stratified out-of-fold computation", async () => {
  const harness = createHarness();
  await harness.dispatch({ type: "run", request_id: 70, request: {
    operation: "classification-metrics", algorithm: "logistic-regression", dataset_name: "blobs",
    hyperparameters: { C: 1 }, noise: 0.4, n_samples: 100,
  } });
  const result = harness.messages.find((message) => message.request_id === 70 && message.type === "result");
  assert.ok(result);
  assert.equal(result.result.accuracy, 0.8);
  assert.equal(result.result.roc_curve.average, "binary");
  assert.equal(result.provenance.scikit_image_version, null);
  assert.deepEqual(harness.packageLoads, [["scikit-learn"]]);
  const computeCode = harness.pythonRuns.find((code) => code.includes("compute_classification_metrics"));
  assert.ok(computeCode, "worker dispatches to the shared classification metric implementation");
  assertSharedBuiltinDatasetGenerator(computeCode);
  assert.match(computeCode, /request\["hyperparameters"\]/u);
});

test("local classification metric evaluation rejects unsupported or over-budget work before Python starts", async () => {
  for (const [requestId, request, message] of [
    [71, { algorithm: "gp-classifier", dataset_name: "blobs", hyperparameters: { length_scale: 1 }, noise: 0.4, n_samples: 100 }, /13 bounded classifiers/u],
    [72, { algorithm: "rbf-svm", dataset_name: "blobs", hyperparameters: { C: 1 }, noise: 0.4, n_samples: 401 }, /limited to 400 synthetic rows/u],
    [73, { algorithm: "knn", dataset_name: "blobs", hyperparameters: { n_neighbors: 11 }, noise: 0.4, n_samples: 20 }, /KNN neighbors cannot exceed the smallest possible stratified training fold/u],
    [74, { algorithm: "logistic-regression", dataset_name: "blobs-4class", hyperparameters: { C: 1 }, noise: 0.4, n_samples: 19 }, /at least five rows per generated class/u],
  ]) {
    const harness = createHarness();
    await harness.dispatch({ type: "run", request_id: requestId, request: { operation: "classification-metrics", ...request } });
    const error = harness.messages.find((entry) => entry.request_id === requestId && entry.type === "error");
    assert.ok(error);
    assert.match(error.message, message);
    assert.equal(harness.fetchCount, 0);
  }
});

test("classification learning curve dispatches the shared Python kernel", async () => {
  const harness = createHarness();
  await harness.dispatch({ type: "run", request_id: 82, request: {
    operation: "classification-learning-curve", algorithm: "logistic-regression", dataset_name: "blobs-3class",
    hyperparameters: { C: 1 }, noise: 0.4, n_samples: 90,
  } });
  const result = harness.messages.find((message) => message.request_id === 82 && message.type === "result");
  assert.ok(result);
  assert.deepEqual(result.result.train_sizes, [10, 20]);
  assert.equal(result.provenance.scikit_image_version, null);
  assert.deepEqual(harness.packageLoads, [["scikit-learn"]]);
  const computeCode = harness.pythonRuns.find((code) => code.includes("compute_classification_learning_curve_from_data"));
  assert.ok(computeCode, "worker dispatches to the shared classification learning-curve implementation");
  assertSharedBuiltinDatasetGenerator(computeCode);
});

test("classification learning curves reject unsupported and costly configurations before runtime loading", async () => {
  for (const [requestId, request, message] of [
    [83, { algorithm: "mlp", dataset_name: "blobs", hyperparameters: { hidden_layer_sizes: 32 }, noise: 0.4, n_samples: 100 }, /13 reviewed classifiers/u],
    [84, { algorithm: "rbf-svm", dataset_name: "blobs", hyperparameters: { C: 1 }, noise: 0.4, n_samples: 121 }, /SVM learning curves are limited to 120 rows/u],
    [85, { algorithm: "random-forest", dataset_name: "blobs", hyperparameters: { n_estimators: 26 }, noise: 0.4, n_samples: 100 }, /limited to 25 estimators/u],
    [86, { algorithm: "logistic-regression", dataset_name: "blobs-4class", hyperparameters: { C: 1 }, noise: 0.4, n_samples: 19 }, /at least five rows per class/u],
  ]) {
    const harness = createHarness();
    await harness.dispatch({ type: "run", request_id: requestId, request: { operation: "classification-learning-curve", ...request } });
    const error = harness.messages.find((entry) => entry.request_id === requestId && entry.type === "error");
    assert.ok(error);
    assert.match(error.message, message);
    assert.equal(harness.fetchCount, 0);
  }
});

test("classification cross-validation dispatches the shared fold-surface kernel", async () => {
  const harness = createHarness();
  await harness.dispatch({ type: "run", request_id: 87, request: {
    operation: "classification-cross-validation", algorithm: "logistic-regression", dataset_name: "blobs-3class",
    hyperparameters: { C: 1 }, noise: 0.4, n_samples: 90, n_folds: 5,
  } });
  const result = harness.messages.find((message) => message.request_id === 87 && message.type === "result");
  assert.ok(result);
  assert.equal(result.result.mean_accuracy, 0.8);
  assert.equal(result.result.folds[0].grid_bounds.x_min, -1);
  assert.equal(result.provenance.scikit_image_version, "0.25.0");
  assert.deepEqual(harness.packageLoads, [["scikit-learn", "scikit-image"]]);
  const computeCode = harness.pythonRuns.find((code) => code.includes("compute_classification_cross_validation_from_data"));
  assert.ok(computeCode);
  assert.match(computeCode, /find_contours\(grid, level=0\.5\)/u);
  assert.match(computeCode, /n_folds=request\["n_folds"\]/u);
});

test("classification cross-validation rejects repeated-fit work before runtime loading", async () => {
  for (const [requestId, request, message] of [
    [88, { algorithm: "mlp", dataset_name: "blobs", hyperparameters: {}, noise: 0.4, n_samples: 100, n_folds: 5 }, /13 reviewed classifiers/u],
    [89, { algorithm: "rbf-svm", dataset_name: "blobs", hyperparameters: { C: 1 }, noise: 0.4, n_samples: 121, n_folds: 5 }, /120 rows/u],
    [90, { algorithm: "random-forest", dataset_name: "blobs", hyperparameters: { n_estimators: 26 }, noise: 0.4, n_samples: 100, n_folds: 5 }, /25 estimators/u],
    [91, { algorithm: "logistic-regression", dataset_name: "blobs-4class", hyperparameters: { C: 1 }, noise: 0.4, n_samples: 19, n_folds: 5 }, /enough rows per class/u],
    [92, { algorithm: "logistic-regression", dataset_name: "blobs", hyperparameters: { C: 1 }, noise: 0.4, n_samples: 100, n_folds: 11 }, /3 to 10 folds/u],
  ]) {
    const harness = createHarness();
    await harness.dispatch({ type: "run", request_id: requestId, request: { operation: "classification-cross-validation", ...request } });
    const error = harness.messages.find((entry) => entry.request_id === requestId && entry.type === "error");
    assert.ok(error);
    assert.match(error.message, message);
    assert.equal(harness.fetchCount, 0);
  }
});

test("classification coefficients dispatch the shared fit-and-extract kernel", async () => {
  const harness = createHarness();
  await harness.dispatch({ type: "run", request_id: 93, request: {
    operation: "classification-coefficients", algorithm: "logistic-regression", dataset_name: "blobs",
    hyperparameters: { C: 1 }, noise: 0.4, n_samples: 90,
  } });
  const result = harness.messages.find((message) => message.request_id === 93 && message.type === "result");
  assert.ok(result);
  assert.deepEqual(result.result.coefficients, [0.25, -0.5]);
  assert.equal(result.result.model_type, "linear");
  assert.equal(result.provenance.scikit_image_version, null);
  assert.deepEqual(harness.packageLoads, [["scikit-learn"]]);
  const computeCode = harness.pythonRuns.find((code) => code.includes("compute_classification_coefficients_from_data"));
  assert.ok(computeCode, "worker dispatches to the shared fitted estimator summary");
  assertSharedBuiltinDatasetGenerator(computeCode);
});

test("coefficient requests enforce synthetic source, model and row bounds before loading Pyodide", async () => {
  for (const [requestId, request, message] of [
    [94, { algorithm: "logistic-regression", dataset_name: "iris", hyperparameters: { C: 1 }, noise: 0.4, n_samples: 90 }, /15 shared classifiers/u],
    [95, { algorithm: "mlp", dataset_name: "blobs", hyperparameters: { hidden_layer_sizes: 100 }, noise: 0.4, n_samples: 251 }, /250 rows/u],
    [96, { algorithm: "gp-classifier", dataset_name: "blobs-3class", hyperparameters: { length_scale: 1 }, noise: 0.4, n_samples: 90 }, /30 rows/u],
  ]) {
    const harness = createHarness();
    await harness.dispatch({ type: "run", request_id: requestId, request: { operation: "classification-coefficients", ...request } });
    const error = harness.messages.find((entry) => entry.request_id === requestId && entry.type === "error");
    assert.ok(error);
    assert.match(error.message, message);
    assert.equal(harness.fetchCount, 0);
  }
});

test("local regression metric MLP validation normalizes hidden width before dispatch", async () => {
  const harness = createHarness();
  await harness.dispatch({ type: "run", request_id: 66, request: {
    operation: "regression-metrics", algorithm: "mlp-regressor", dataset_name: "sine",
    hyperparameters: { hidden_layer_sizes: 8 }, noise: 0.3, n_samples: 60,
  } });
  assert.ok(harness.messages.some((message) => message.request_id === 66 && message.type === "result"));
  assert.deepEqual(harness.packageLoads, [["scikit-learn"]]);
});

test("regression learning curves and cross-validation dispatch shared data kernels", async () => {
  for (const [requestId, operation, expectedCall] of [
    [75, "regression-learning-curve", "compute_regression_learning_curve_from_data"],
    [76, "regression-cross-validation", "compute_regression_cross_validation_from_data"],
  ]) {
    const harness = createHarness();
    await harness.dispatch({ type: "run", request_id: requestId, request: {
      operation, algorithm: "ridge", dataset_name: "diabetes", hyperparameters: { alpha: 0.75 },
      noise: 0, n_samples: 60, ...(operation === "regression-cross-validation" ? { n_folds: 5 } : {}),
    } });
    const result = harness.messages.find((message) => message.request_id === requestId && message.type === "result");
    assert.ok(result);
    assert.equal(result.provenance.scikit_image_version, null);
    assert.deepEqual(harness.packageLoads, [["scikit-learn"]]);
    const computeCode = harness.pythonRuns.find((code) => code.includes(expectedCall));
    assert.ok(computeCode, `worker dispatches to ${expectedCall}`);
    assert.match(computeCode, /make_regression_dataset/u);
    assert.match(computeCode, /request\["hyperparameters"\]/u);
  }
});

test("regression repeated-fit commands reject costly configurations before runtime loading", async () => {
  for (const [requestId, operation, request, message] of [
    [77, "regression-learning-curve", { algorithm: "ridge", dataset_name: "sine", hyperparameters: {}, noise: 0.3, n_samples: 301 }, /limited to 300 rows/u],
    [78, "regression-learning-curve", { algorithm: "svr-rbf", dataset_name: "sine", hyperparameters: {}, noise: 0.3, n_samples: 201 }, /SVR evaluation is limited/u],
    [79, "regression-cross-validation", { algorithm: "gaussian-process-regressor", dataset_name: "sine", hyperparameters: { alpha: 0.01 }, noise: 0.3, n_samples: 101, n_folds: 5 }, /Gaussian Process supports only up to 100 rows/u],
    [80, "regression-cross-validation", { algorithm: "mlp-regressor", dataset_name: "sine", hyperparameters: { hidden_layer_sizes: 100 }, noise: 0.3, n_samples: 151, n_folds: 5 }, /MLP Regressor supports only bounded cross-validation/u],
    [81, "regression-cross-validation", { algorithm: "ridge", dataset_name: "sine", hyperparameters: {}, noise: 0.3, n_samples: 20, n_folds: 11 }, /supports 3 to 10 folds/u],
  ]) {
    const harness = createHarness();
    await harness.dispatch({ type: "run", request_id: requestId, request: { operation, ...request } });
    const error = harness.messages.find((entry) => entry.request_id === requestId && entry.type === "error");
    assert.ok(error);
    assert.match(error.message, message);
    assert.equal(harness.fetchCount, 0);
  }
});

test("local regression metric compute budgets reject before runtime loading", async () => {
  for (const [requestId, request, message] of [
    [67, { algorithm: "svr-rbf", dataset_name: "sine", hyperparameters: {}, noise: 0.3, n_samples: 401 }, /SVR regression metrics are limited to 400 rows/u],
    [68, { algorithm: "knn-regressor", dataset_name: "sine", hyperparameters: { n_neighbors: 9 }, noise: 0.3, n_samples: 10 }, /cannot exceed the smallest five-fold training split/u],
    [69, { algorithm: "mlp-regressor", dataset_name: "sine", hyperparameters: { hidden_layer_sizes: 100 }, noise: 0.3, n_samples: 250 }, /five-fold training-work budget/u],
  ]) {
    const harness = createHarness();
    await harness.dispatch({ type: "run", request_id: requestId, request: { operation: "regression-metrics", ...request } });
    const error = harness.messages.find((entry) => entry.request_id === requestId && entry.type === "error");
    assert.ok(error);
    assert.match(error.message, message);
    assert.equal(harness.fetchCount, 0);
  }
});

test("local regression rejects unsupported datasets and unsafe bounds before runtime loading", async () => {
  const harness = createHarness();
  await harness.dispatch({ type: "run", request_id: 36, request: {
    operation: "regression", algorithm: "linear-regression", dataset_name: "custom",
    hyperparameters: {}, noise: 0.3, n_samples: 100, resolution: 32,
  } });
  assert.equal(harness.messages.at(-1).type, "error");
  assert.match(harness.messages.at(-1).message, /bounded sine and bundled sklearn Diabetes datasets/u);
  assert.equal(harness.fetchCount, 0);

  await harness.dispatch({ type: "run", request_id: 37, request: {
    operation: "regression", algorithm: "linear-regression", dataset_name: "sine",
    hyperparameters: {}, noise: 0.3, n_samples: 1001, resolution: 32,
  } });
  assert.equal(harness.messages.at(-1).type, "error");
  assert.match(harness.messages.at(-1).message, /between 10 and 1000 samples/);
  assert.equal(harness.fetchCount, 0);

  await harness.dispatch({ type: "run", request_id: 64, request: {
    operation: "regression", algorithm: "linear-regression", dataset_name: "diabetes-full",
    hyperparameters: {}, noise: 0.1, n_samples: 100, resolution: 32,
  } });
  assert.equal(harness.messages.at(-1).type, "error");
  assert.match(harness.messages.at(-1).message, /Noise applies only to sine regression/u);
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
  assert.equal(result.provenance.ml_core_sha256, "2a2dee660493589131a31053b97994542d46f8e10725907c56c462d48378f5e5");
  assert.deepEqual(harness.packageLoads, [["scikit-learn"]]);
  const computeCode = harness.pythonRuns.find((code) => code.includes("build_failure_autopsy"));
  assert.ok(computeCode, "worker runs the shared Python autopsy implementation");
  assert.match(computeCode, /build_autopsy_classifier/);
  assert.match(computeCode, /engine="Pyodide Web Worker"/);
});

test("synthetic Model Autopsy admits the 13 bounded shared classifiers and keeps GP/MLP excluded", async () => {
  const examples = [
    ["logistic-regression", { C: 1 }], ["knn", { n_neighbors: 5 }], ["decision-tree", { max_depth: 5 }],
    ["rbf-svm", { C: 1 }], ["linear-svm", { C: 1 }], ["poly-svm", { C: 1, degree: 3 }],
    ["random-forest", { n_estimators: 8 }], ["extra-trees", { n_estimators: 8 }],
    ["adaboost", { n_estimators: 8 }], ["gradient-boosting", { n_estimators: 8 }],
    ["gaussian-nb", { var_smoothing: 1e-9 }], ["qda", { reg_param: 0.01 }],
    ["perceptron", { alpha: 0.0001 }],
  ];
  for (const [index, [algorithm, hyperparameters]] of examples.entries()) {
    const harness = createHarness();
    await harness.dispatch({ type: "run", request_id: 890 + index, request: {
      operation: "autopsy", algorithm, dataset_name: "blobs", hyperparameters,
      noise: 0.4, n_samples: 30, test_fraction: 0.25, random_state: 42, max_cases: 1, neighbor_count: 1,
    } });
    assert.ok(harness.messages.some((message) => message.request_id === 890 + index && message.type === "result"), algorithm);
    assert.deepEqual(harness.packageLoads, [["scikit-learn"]]);
  }
  for (const algorithm of ["gp-classifier", "mlp"]) {
    const harness = createHarness();
    await harness.dispatch({ type: "run", request_id: 910, request: {
      operation: "autopsy", algorithm, dataset_name: "blobs", hyperparameters: {},
      noise: 0.4, n_samples: 30, test_fraction: 0.25, random_state: 42, max_cases: 1, neighbor_count: 1,
    } });
    assert.equal(harness.computationCount, 0);
    assert.ok(harness.messages.some((message) => message.type === "error"));
  }
});

test("synthetic Model Autopsy uses seeded multiclass fixtures and enforces rows per class", async () => {
  for (const [index, [dataset_name, n_samples]] of [["blobs-3class", 12], ["blobs-4class", 16]].entries()) {
    const harness = createHarness();
    await harness.dispatch({ type: "run", request_id: 920 + index, request: {
      operation: "autopsy", algorithm: "decision-tree", dataset_name, hyperparameters: { max_depth: 5 },
      noise: 0.4, n_samples, test_fraction: 0.25, random_state: 42, max_cases: 1, neighbor_count: 1,
    } });
    assert.ok(harness.messages.some((message) => message.request_id === 920 + index && message.type === "result"), dataset_name);
    const computeCode = harness.pythonRuns.find((code) => code.includes("build_failure_autopsy"));
    assertSharedBuiltinDatasetGenerator(computeCode);
  }
  const harness = createHarness();
  await harness.dispatch({ type: "run", request_id: 922, request: {
    operation: "autopsy", algorithm: "decision-tree", dataset_name: "blobs-4class", hyperparameters: { max_depth: 5 },
    noise: 0.4, n_samples: 15, test_fraction: 0.25, random_state: 42, max_cases: 1, neighbor_count: 1,
  } });
  assert.equal(harness.messages.at(-1).type, "error");
  assert.match(harness.messages.at(-1).message, /16 to 1000 rows/u);
});

test("local Model Autopsy rejects unsupported synthetic data before loading Pyodide", async () => {
  const harness = createHarness();
  await harness.dispatch({ type: "run", request_id: 19, request: {
    operation: "autopsy", algorithm: "decision-tree", dataset_name: "custom",
    hyperparameters: { max_depth: 5 }, noise: 0.8, n_samples: 100,
    test_fraction: 0.25, random_state: 42, max_cases: 10, neighbor_count: 3,
  } });
  const error = harness.messages.find((message) => message.request_id === 19 && message.type === "error");
  assert.match(error.message, /nine seeded synthetic datasets and registered Iris, Wine, and Breast Cancer rows/u);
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
  assert.ok(events.every((message) => message.protocol_version === 3 && message.schema_version === 1));
  assert.deepEqual(events.slice(0, 2).map((message) => message.type), ["queued", "started"]);
  assert.ok(events.every((message) => message.run_id === "run-21" && message.attempt_id === "attempt-21"));
  assert.ok(events.every((message) => Number.isFinite(Date.parse(message.timestamp))));
  assert.deepEqual(events.map((message) => message.sequence), events.map((_, index) => index + 1));
  assert.ok(events.slice(0, -1).every((message) => ["queued", "started", "progress"].includes(message.type)));
  assert.equal(events.at(-1).type, "result");
  assert.equal(harness.messages.some((message) => message.request_id !== 21), false);
});

test("unsupported protocol versions fail with a versioned correlated error", async () => {
  const harness = createHarness();
  await harness.dispatch({ protocol_version: 99, type: "run", request_id: 22, sequence: 0, request: {} });
  assert.equal(harness.messages.length, 1);
  assert.equal(harness.messages[0].protocol_version, 3);
  assert.equal(harness.messages[0].type, "error");
  assert.equal(harness.messages[0].request_id, 22);
  assert.equal(harness.messages[0].sequence, 1);
  assert.match(harness.messages[0].message, /Unsupported local worker protocol version: 99/);
  assert.equal(harness.fetchCount, 0);
});

test("worker rejects a stale request sequence before computation", async () => {
  const harness = createHarness();
  await harness.dispatch({ protocol_version: 3, type: "run", request_id: 23, sequence: 3, request: {} });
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
  assert.equal(error.protocol_version, 3);
  assert.equal(error.request_id, 24);
  assert.ok(error.sequence > 1, "queued and started events precede an execution error");
  assert.match(error.message, /lower than the sample count/);
});

test("cancel command has a correlated terminal acknowledgment and prevents execution", async () => {
  const harness = createHarness();
  await harness.dispatch({ protocol_version: 3, type: "cancel", request_id: 25, sequence: 0 });
  assert.equal(harness.messages.length, 2);
  assert.equal(harness.messages[0].protocol_version, 3);
  assert.equal(harness.messages[0].type, "cancel_requested");
  assert.equal(harness.messages[1].type, "canceled");
  assert.equal(harness.messages[1].request_id, 25);
  assert.equal(harness.messages[1].sequence, 2);
  assert.equal(harness.fetchCount, 0);
  await harness.dispatch({ type: "run", request_id: 25, request: {
    algorithm: "kmeans", dataset_name: "blobs", hyperparameters: { n_clusters: 3 },
    noise: 0.5, n_samples: 100, resolution: 24,
  } });
  assert.equal(harness.messages.length, 2);
});

test("worker ignores a cancel command bound to a different active attempt", async () => {
  const harness = createHarness();
  harness.blockComputations();
  const run = harness.dispatch({
    type: "run", request_id: 251, run_id: "run-251", attempt_id: "attempt-actual",
    request: {
      algorithm: "kmeans", dataset_name: "blobs", hyperparameters: { n_clusters: 3 },
      noise: 0.5, n_samples: 100, resolution: 24,
    },
  });
  await waitForComputationCount(harness, 1);
  await harness.dispatch({
    type: "cancel", request_id: 251, run_id: "run-251", attempt_id: "attempt-stale",
  });
  assert.equal(harness.messages.some((message) => message.type === "cancel_requested"), false);
  harness.releaseComputations();
  await run;
  assert.equal(harness.messages.at(-1).type, "result");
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
  const acknowledgment = harness.messages.find((message) => message.request_id === 29 && message.type === "canceled");
  assert.deepEqual(harness.messages.filter((message) => message.request_id === 29).map((message) => message.type), ["queued", "cancel_requested", "canceled"]);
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
  assert.equal(result.provenance.ml_core_sha256, "2a2dee660493589131a31053b97994542d46f8e10725907c56c462d48378f5e5");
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
  assert.equal(result.provenance.ml_core_sha256, "2a2dee660493589131a31053b97994542d46f8e10725907c56c462d48378f5e5");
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

test("local point explanations dispatch to shared Python without loading contour support", async () => {
  const harness = createHarness();
  await harness.dispatch({ type: "run", request_id: 91, request: {
    operation: "prediction-explanation", algorithm: "logistic-regression", dataset_name: "moons",
    hyperparameters: { C: 1 }, point: [0.25, -0.5], noise: 0.35, n_samples: 80,
  } });
  const result = harness.messages.find((message) => message.request_id === 91 && message.type === "result");
  assert.ok(result);
  assert.equal(result.result.prediction, 0);
  assert.equal(result.result.explanation.model_type, "linear");
  assert.equal(result.provenance.ml_core_sha256, "2a2dee660493589131a31053b97994542d46f8e10725907c56c462d48378f5e5");
  assert.deepEqual(harness.packageLoads, [["scikit-learn"]]);
  const computeCode = harness.pythonRuns.find((code) => code.includes("compute_classification_prediction_explanation_from_data"));
  assert.ok(computeCode, "worker calls the extracted shared prediction explainer");
  assert.match(computeCode, /generate_builtin_dataset/u);

  const invalid = createHarness();
  await invalid.dispatch({ type: "run", request_id: 92, request: {
    operation: "prediction-explanation", algorithm: "mlp", dataset_name: "moons",
    hyperparameters: { hidden_layer_sizes: 100 }, point: [0.25, -0.5], noise: 0.35, n_samples: 80,
  } });
  assert.equal(invalid.messages.at(-1).type, "error");
  assert.equal(invalid.fetchCount, 0);
});

test("dimensionality reducers dispatch to the extracted Python core without contour-only packages", async () => {
  const examples = [
    ["pca", "iris", {}], ["tsne", "moons", { perplexity: 20 }],
    ["umap", "blobs-3class", { n_neighbors: 15 }], ["isomap", "wine", { n_neighbors: 5 }],
    ["lda", "blobs-3class", {}],
  ];
  for (const [algorithm, dataset_name, hyperparameters] of examples) {
    const harness = createHarness();
    await harness.dispatch({ type: "run", request_id: 80, request: {
      operation: "dim-reduction", algorithm, dataset_name, hyperparameters,
      n_components: 2, noise: 0.3, n_samples: 100,
    } });
    const result = harness.messages.find((message) => message.type === "result");
    assert.ok(result, algorithm);
    assert.equal(result.result.algorithm, algorithm);
    assert.deepEqual(harness.packageLoads, [["scikit-learn"]]);
    const computeCode = harness.pythonRuns.find((code) => code.includes("fit_and_reduce"));
    assert.ok(computeCode, "worker dispatches to confluence_ml.algorithms.dim_reduction");
    assert.match(computeCode, /generate_builtin_dataset/u);
  }
});

test("PCA Explorer uses the shared unscaled analysis and enforces local limits before loading assets", async () => {
  const harness = createHarness();
  await harness.dispatch({ type: "run", request_id: 82, request: {
    operation: "pca-explore", dataset_name: "iris", n_components: 3, noise: 0.25, n_samples: 120,
  } });
  const result = harness.messages.find((message) => message.type === "result");
  assert.ok(result, JSON.stringify(harness.messages));
  assert.equal(result.result.n_components, 2);
  assert.deepEqual(harness.packageLoads, [["scikit-learn"]]);
  const computeCode = harness.pythonRuns.find((code) => code.includes("explore_pca"));
  assert.ok(computeCode, "worker dispatches PCA Explorer to confluence_ml.algorithms.pca_explorer");
  assert.match(computeCode, /builtin_feature_names/u);
  assert.equal(result.provenance.ml_core_sha256, "2a2dee660493589131a31053b97994542d46f8e10725907c56c462d48378f5e5");

  const oversized = createHarness();
  await oversized.dispatch({ type: "run", request_id: 83, request: {
    operation: "pca-explore", dataset_name: "iris", n_components: 2, noise: 0.25, n_samples: 1001,
  } });
  assert.equal(oversized.messages.at(-1).type, "error");
  assert.match(oversized.messages.at(-1).message, /10–1,000 rows/u);
  assert.equal(oversized.fetchCount, 0);
});

test("dimensionality-reduction work limits reject expensive requests before runtime loading", async () => {
  const harness = createHarness();
  await harness.dispatch({ type: "run", request_id: 81, request: {
    operation: "dim-reduction", algorithm: "tsne", dataset_name: "moons",
    hyperparameters: { perplexity: 30 }, n_components: 2, noise: 0.2, n_samples: 401,
  } });
  assert.equal(harness.messages.at(-1).type, "error");
  assert.match(harness.messages.at(-1).message, /limited to 400 rows/u);
  assert.equal(harness.fetchCount, 0);
});

test("bounded clustering routes reuse the extracted five-algorithm Python core", async () => {
  for (const algorithm of ["dbscan", "agglomerative", "gmm", "spectral"]) {
    const harness = createHarness();
    await harness.dispatch({ type: "run", request_id: 90, request: {
      operation: "clustering", algorithm, dataset_name: "blobs",
      hyperparameters: algorithm === "dbscan" ? { eps: 0.5, min_samples: 5 } : { n_clusters: 3 },
      noise: 0.3, n_samples: 80, resolution: 30,
    } });
    const result = harness.messages.find((message) => message.type === "result");
    assert.ok(result, algorithm);
    assert.equal(result.result.algorithm, algorithm);
    assert.deepEqual(harness.packageLoads, [["scikit-learn"]]);
    assert.match(harness.pythonRuns.find((code) => code.includes("fit_and_predict_clustering")), /confluence_ml\.algorithms\.clustering/u);
  }
});

test("spectral sample and DBSCAN prediction-work limits reject before runtime loading", async () => {
  const spectral = createHarness();
  await spectral.dispatch({ type: "run", request_id: 91, request: {
    operation: "clustering", algorithm: "spectral", dataset_name: "blobs", hyperparameters: { n_clusters: 3 }, noise: 0.3, n_samples: 251, resolution: 30,
  } });
  assert.equal(spectral.messages.at(-1).type, "error");
  assert.match(spectral.messages.at(-1).message, /Spectral clustering is limited to 250 rows/u);
  assert.equal(spectral.fetchCount, 0);
  const dbscan = createHarness();
  await dbscan.dispatch({ type: "run", request_id: 92, request: {
    operation: "clustering", algorithm: "dbscan", dataset_name: "blobs", hyperparameters: { eps: 0.5, min_samples: 5 }, noise: 0.3, n_samples: 500, resolution: 120,
  } });
  assert.equal(dbscan.messages.at(-1).type, "error");
  assert.match(dbscan.messages.at(-1).message, /grid assignment exceeds/u);
  assert.equal(dbscan.fetchCount, 0);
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
