/* A narrow, fixed-command worker. It never accepts or evaluates user Python. */
const PYODIDE_VERSION = "0.27.7";
const INDEX_URL = new URL(`/pyodide/v${PYODIDE_VERSION}/full/`, self.location.origin).href;
const UPSTREAM_INDEX_URL = `https://cdn.jsdelivr.net/pyodide/v${PYODIDE_VERSION}/full/`;
const CORE_WHEEL_URL = "/ml-core/v0.1.58/confluence_ml_core-0.1.58-py3-none-any.whl";
const CORE_WHEEL_SHA256 = "d297afb921d613716a1f2c74304eb5f83df48ae43746fb52756b959f98f2f7a0";
const MAX_SAMPLES = 1000;
const MAX_RESOLUTION = 120;
const MAX_KNN_DISTANCE_FEATURE_OPS = 15_000_000;
const MAX_SVR_PREDICTION_FEATURE_OPS = 15_000_000;
const MAX_TREE_REGRESSION_WORK = 150_000_000;
const MAX_GAUSSIAN_PROCESS_WORK = 150_000_000;
const EVENT_SCHEMA_VERSION = 1;
const PROTOCOL_VERSION = 3;
let runtimePromise;
const loadedPackages = new Set();
const requestSequences = new Map();
const requestContexts = new Map();
const terminalRequests = new Set();
const canceledRequests = new Set();
const queuedRequests = new Set();
const requestStartedAt = new Map();
const MAX_IN_FLIGHT_REQUESTS = 2;
let runQueue = Promise.resolve();
const TERMINAL_REQUEST_HISTORY = 256;

function sendEvent(requestId, type, payload = {}) {
  if (terminalRequests.has(requestId)) return;
  const sequence = (requestSequences.get(requestId) ?? 0) + 1;
  requestSequences.set(requestId, sequence);
  let eventPayload = payload;
  if (type === "result" && typeof payload.provenance === "object" && payload.provenance !== null) {
    const startedAt = requestStartedAt.get(requestId);
    if (Number.isFinite(startedAt)) {
      eventPayload = {
        ...payload,
        provenance: { ...payload.provenance, worker_elapsed_ms: Math.max(0, Math.round(performance.now() - startedAt)) },
      };
    }
  }
  const context = requestContexts.get(requestId) || {
    run_id: `worker-run-${requestId}`,
    attempt_id: `worker-attempt-${requestId}`,
  };
  self.postMessage({
    schema_version: EVENT_SCHEMA_VERSION,
    protocol_version: PROTOCOL_VERSION,
    ...context,
    request_id: requestId,
    sequence,
    timestamp: new Date().toISOString(),
    source: "Pyodide Web Worker",
    type,
    ...eventPayload,
  });
  if (["result", "error", "canceled"].includes(type)) {
    terminalRequests.add(requestId);
    requestSequences.delete(requestId);
    requestContexts.delete(requestId);
    canceledRequests.delete(requestId);
    requestStartedAt.delete(requestId);
    if (terminalRequests.size > TERMINAL_REQUEST_HISTORY) {
      const oldest = terminalRequests.values().next().value;
      terminalRequests.delete(oldest);
    }
  }
}

function sendProgress(requestId, message) {
  if (!canceledRequests.has(requestId)) sendEvent(requestId, "progress", { message });
}

const LOCAL_CSV_CLASSIFIERS = [
  "logistic-regression", "knn", "decision-tree", "rbf-svm", "linear-svm", "poly-svm",
  "random-forest", "extra-trees", "adaboost", "gradient-boosting", "gaussian-nb",
  "qda", "gp-classifier", "perceptron", "mlp",
];
const LOCAL_AUTOPSY_CLASSIFIERS = LOCAL_CSV_CLASSIFIERS.filter((algorithm) => !["gp-classifier", "mlp"].includes(algorithm));
const LOCAL_CLASSIFIER_PARAMETER_KEYS = {
  "logistic-regression": ["C"], knn: ["n_neighbors"], "decision-tree": ["max_depth"],
  "rbf-svm": ["C"], "linear-svm": ["C"], "poly-svm": ["C", "degree"],
  "random-forest": ["n_estimators"], "extra-trees": ["n_estimators"],
  adaboost: ["n_estimators"], "gradient-boosting": ["n_estimators"],
  "gaussian-nb": ["var_smoothing"], qda: ["reg_param"],
  "gp-classifier": ["length_scale"], perceptron: ["alpha"], mlp: ["hidden_layer_sizes"],
};
const LOCAL_SYNTHETIC_CLASS_COUNTS = {
  blobs: 2, "blobs-3class": 3, "blobs-4class": 4,
  moons: 2, circles: 2, spirals: 2, xor: 2, "linearly-separable": 2, checkerboard: 2,
};
const LOCAL_BUILTIN_CLASSIFICATION_DATASETS = {
  iris: { classCount: 3, maxRows: 150, loader: "load_iris", columns: [2, 3] },
  wine: { classCount: 3, maxRows: 178, loader: "load_wine", columns: [0, 12] },
  "breast-cancer": { classCount: 2, maxRows: 569, loader: "load_breast_cancer", columns: [0, 1] },
};

function validateUploadedClassifierBudget(request, classCount) {
  const algorithm = request.algorithm;
  const h = request.hyperparameters;
  const rowCount = request.X?.length ?? request.n_samples;
  const supportVector = ["rbf-svm", "linear-svm", "poly-svm"].includes(algorithm);
  const ensemble = ["random-forest", "extra-trees", "adaboost", "gradient-boosting"].includes(algorithm);
  const budget = algorithm === "gp-classifier" ? { rows: 30, resolution: 20, classes: 2 }
    : algorithm === "mlp" ? { rows: 250, resolution: 40, classes: 10 }
      : supportVector ? { rows: 400, resolution: 60, classes: 10 }
        : ensemble ? { rows: 400, resolution: 60, classes: 10 }
          : { rows: MAX_SAMPLES, resolution: MAX_RESOLUTION, classes: 10 };
  if (rowCount > budget.rows || request.resolution > budget.resolution || classCount > budget.classes) {
    throw new Error(`${algorithm} local limits are ${budget.rows} rows, grid ${budget.resolution}, and ${budget.classes} classes.`);
  }
  const allowed = {
    "logistic-regression": ["C"], "knn": ["n_neighbors"], "decision-tree": ["max_depth"],
    "rbf-svm": ["C"], "linear-svm": ["C"], "poly-svm": ["C", "degree"],
    "random-forest": ["n_estimators"], "extra-trees": ["n_estimators"],
    "adaboost": ["n_estimators"], "gradient-boosting": ["n_estimators"],
    "gaussian-nb": ["var_smoothing"], "qda": ["reg_param"],
    "gp-classifier": ["length_scale"], "perceptron": ["alpha"], "mlp": ["hidden_layer_sizes"],
  }[algorithm];
  if (Object.keys(h).some((key) => !allowed?.includes(key))) throw new Error("The classifier received an unsupported parameter.");
  const value = (key, fallback) => h[key] ?? fallback;
  const inRange = (number, min, max) => Number.isFinite(number) && number >= min && number <= max;
  if (["logistic-regression", "rbf-svm", "linear-svm", "poly-svm"].includes(algorithm)
    && !inRange(value("C", 1), Number.EPSILON, algorithm === "logistic-regression" ? 10_000 : 100)) throw new Error("Classifier C is outside its reviewed local bounds.");
  if (["knn", "decision-tree", "random-forest", "extra-trees", "adaboost", "gradient-boosting", "poly-svm", "mlp"].includes(algorithm)) {
    const key = algorithm === "knn" ? "n_neighbors" : algorithm === "decision-tree" ? "max_depth" : algorithm === "poly-svm" ? "degree" : algorithm === "mlp" ? "hidden_layer_sizes" : "n_estimators";
    const defaults = { n_neighbors: 5, max_depth: 5, degree: 3, hidden_layer_sizes: 100, n_estimators: algorithm === "adaboost" ? 50 : 100 };
    const max = key === "n_neighbors" ? Math.min(30, rowCount - 1) : key === "max_depth" ? 20 : key === "degree" ? 5 : key === "hidden_layer_sizes" ? 100 : 100;
    if (!Number.isInteger(value(key, defaults[key])) || value(key, defaults[key]) < (key === "degree" ? 2 : 1) || value(key, defaults[key]) > max) throw new Error(`${key} exceeds this classifier's reviewed local bounds.`);
  }
  if (algorithm === "gaussian-nb" && !inRange(value("var_smoothing", 1e-9), 0, 1)) throw new Error("Gaussian Naive Bayes smoothing is outside its reviewed local bounds.");
  if (algorithm === "qda" && !inRange(value("reg_param", 0.01), 0, 1)) throw new Error("QDA regularization is outside its reviewed local bounds.");
  if (algorithm === "gp-classifier" && !inRange(value("length_scale", 1), 0.1, 10)) throw new Error("Gaussian Process length scale is outside its reviewed local bounds.");
  if (algorithm === "perceptron" && !inRange(value("alpha", 0.0001), 0.0001, 1)) throw new Error("Perceptron alpha is outside its reviewed local bounds.");
  if (algorithm === "knn" && rowCount * request.resolution * request.resolution * 2 > MAX_KNN_DISTANCE_FEATURE_OPS) throw new Error("KNN local distance work exceeds the reviewed limit; reduce grid resolution.");
  if (ensemble && rowCount * request.resolution * request.resolution * value("n_estimators", algorithm === "adaboost" ? 50 : 100) > 150_000_000) throw new Error("Local ensemble prediction work exceeds the reviewed limit; reduce rows, grid resolution or estimator count.");
}

function validateSyntheticDiagnosticClassifier(request) {
  const { algorithm, n_samples: rowCount, hyperparameters } = request;
  if (!LOCAL_AUTOPSY_CLASSIFIERS.includes(algorithm)) throw new Error("This local diagnostic supports the 13 reviewed one-fit classifiers; Gaussian Process and MLP remain excluded by the fit budget.");
  if (!Number.isInteger(rowCount) || rowCount < 10 || rowCount > MAX_SAMPLES) throw new Error(`Choose between 10 and ${MAX_SAMPLES} rows for this local diagnostic.`);
  if (["rbf-svm", "linear-svm", "poly-svm", "extra-trees", "adaboost", "gradient-boosting"].includes(algorithm) && rowCount > 400) {
    throw new Error("SVM and non-Random-Forest ensemble diagnostics are limited to 400 synthetic rows.");
  }
  if (["qda", "perceptron"].includes(algorithm) && rowCount < 12) {
    throw new Error(`${algorithm} needs at least 12 generated rows for a stratified training fit.`);
  }
  if (algorithm === "random-forest") {
    const trees = hyperparameters.n_estimators ?? 100;
    if (Object.keys(hyperparameters).some((key) => key !== "n_estimators") || !Number.isInteger(trees) || trees < 1 || trees > 100) {
      throw new Error("Random Forest diagnostics support 1 to 100 trees and no other classifier parameters.");
    }
  } else {
    validateUploadedClassifierBudget({ ...request, resolution: 1 }, 2);
  }
}

function validate(request) {
  if (!request || Object.getPrototypeOf(request) !== Object.prototype) {
    throw new Error("The local preview request must be a plain object.");
  }
  const requestKeys = Object.keys(request);
  const operation = request.operation ?? "visualization";
  const allowedKeys = operation === "uploaded-classification"
    ? ["operation", "algorithm", "hyperparameters", "X", "y", "feature_names", "class_names", "resolution"]
    : operation === "synthetic-classification"
      ? ["operation", "algorithm", "dataset_name", "hyperparameters", "noise", "n_samples", "resolution"]
    : operation === "builtin-classification"
      ? ["operation", "algorithm", "dataset_name", "hyperparameters", "noise", "n_samples", "resolution"]
    : operation === "classification-metrics"
      ? ["operation", "algorithm", "dataset_name", "hyperparameters", "noise", "n_samples"]
    : operation === "classification-learning-curve"
      ? ["operation", "algorithm", "dataset_name", "hyperparameters", "noise", "n_samples"]
    : operation === "classification-cross-validation"
      ? ["operation", "algorithm", "dataset_name", "hyperparameters", "noise", "n_samples", "n_folds"]
    : operation === "classification-coefficients"
      ? ["operation", "algorithm", "dataset_name", "hyperparameters", "noise", "n_samples"]
    : operation === "uploaded-autopsy"
    ? ["operation", "algorithm", "hyperparameters", "X", "y", "feature_names", "class_names", "source_sha256", "row_ids", "test_fraction", "random_state", "max_cases", "neighbor_count"]
    : operation === "uploaded-permutation"
    ? ["operation", "algorithm", "hyperparameters", "X", "y", "feature_names", "class_names", "source_sha256", "row_ids", "scoring", "n_repeats", "random_state"]
    : operation === "uploaded-calibration"
    ? ["operation", "algorithm", "hyperparameters", "X", "y", "feature_names", "class_names", "source_sha256", "row_ids", "n_bins", "random_state"]
    : operation === "uploaded-fairness"
    ? ["operation", "algorithm", "hyperparameters", "X", "y", "feature_names", "class_names", "source_sha256", "row_ids", "group_feature_index", "group_quantile", "random_state"]
    : operation === "uploaded-robustness"
    ? ["operation", "algorithm", "hyperparameters", "X", "y", "feature_names", "class_names", "source_sha256", "row_ids", "shift_kind", "shift_feature_index", "shift_value", "positive_prevalence", "random_state"]
    : operation === "recommendations"
    ? ["operation", "dataset_name", "noise", "n_samples"]
    : operation === "training-errors"
    ? ["operation", "algorithm", "dataset_name", "hyperparameters", "noise", "n_samples"]
    : operation === "training-playground"
    ? ["operation", "algorithm", "dataset_name", "hyperparameters", "noise", "n_samples", "resolution"]
    : operation === "algorithm-race"
    ? ["operation", "algorithms", "dataset_name", "noise", "n_samples", "resolution"]
    : operation === "benchmark-suite"
    ? ["operation", "algorithms", "datasets", "noise", "n_samples"]
    : operation === "hyperparameter-comparison"
    ? ["operation", "algorithm", "dataset_name", "configs", "noise", "n_samples", "resolution"]
    : operation === "dataset-generator-preview"
    ? ["operation", "generator", "n_samples", "noise", "n_classes"]
    : operation === "autopsy"
    ? ["operation", "algorithm", "dataset_name", "hyperparameters", "noise", "n_samples", "test_fraction", "random_state", "max_cases", "neighbor_count"]
    : operation === "permutation"
      ? ["operation", "algorithm", "dataset_name", "hyperparameters", "noise", "n_samples", "scoring", "n_repeats", "random_state"]
    : operation === "calibration"
      ? ["operation", "algorithm", "dataset_name", "hyperparameters", "noise", "n_samples", "n_bins", "random_state"]
    : operation === "fairness"
      ? ["operation", "algorithm", "dataset_name", "hyperparameters", "noise", "n_samples", "group_feature", "group_quantile", "random_state"]
    : operation === "robustness"
      ? ["operation", "algorithm", "dataset_name", "hyperparameters", "noise", "n_samples", "shift_kind", "shift_feature", "shift_value", "positive_prevalence", "random_state"]
    : operation === "pipeline"
      ? ["operation", "dataset_kind", "n_samples", "n_features", "scaler", "select_features", "pca_components", "classifier", "hyperparameters", "leakage", "random_state"]
    : operation === "clustering"
      ? ["operation", "algorithm", "dataset_name", "hyperparameters", "noise", "n_samples", "resolution"]
    : operation === "clustering-elbow"
      ? ["operation", "algorithm", "dataset_name", "hyperparameters", "noise", "n_samples", "k_min", "k_max"]
    : operation === "decision-path"
      ? ["operation", "algorithm", "dataset_name", "hyperparameters", "point", "noise", "n_samples"]
    : operation === "prediction-explanation"
      ? ["operation", "algorithm", "dataset_name", "hyperparameters", "point", "noise", "n_samples"]
    : operation === "regression"
      ? ["operation", "algorithm", "dataset_name", "hyperparameters", "noise", "n_samples", "resolution"]
    : operation === "regression-metrics"
        ? ["operation", "algorithm", "dataset_name", "hyperparameters", "noise", "n_samples"]
      : operation === "regression-learning-curve"
        ? ["operation", "algorithm", "dataset_name", "hyperparameters", "noise", "n_samples"]
      : operation === "regression-cross-validation"
        ? ["operation", "algorithm", "dataset_name", "hyperparameters", "noise", "n_samples", "n_folds"]
    : operation === "pca-explore"
      ? ["operation", "dataset_name", "n_components", "noise", "n_samples"]
    : operation === "dim-reduction"
        ? ["operation", "algorithm", "dataset_name", "hyperparameters", "n_components", "noise", "n_samples"]
      : ["operation", "algorithm", "dataset_name", "hyperparameters", "noise", "n_samples", "resolution"];
  if (requestKeys.some((key) => !allowedKeys.includes(key))) {
    throw new Error("The local preview request contains unsupported fields.");
  }
  if (operation === "dim-reduction") {
    const datasets = ["blobs", "blobs-3class", "blobs-4class", "moons", "circles", "spirals", "xor", "linearly-separable", "checkerboard", "iris", "wine", "breast-cancer"];
    if (!datasets.includes(request.dataset_name) || !["pca", "tsne", "umap", "isomap", "lda"].includes(request.algorithm)) {
      throw new Error("Choose an existing built-in dataset and one of the five shared dimensionality reducers.");
    }
    if (!Number.isInteger(request.n_samples) || request.n_samples < 10 || request.n_samples > 1000
      || !Number.isFinite(request.noise) || request.noise < 0 || request.noise > 5
      || ![2, 3].includes(request.n_components)) {
      throw new Error("Dimensionality reduction inputs exceed the reviewed sample, noise or output-dimension limits.");
    }
    if (["tsne", "isomap"].includes(request.algorithm) && request.n_samples > 400) throw new Error(`${request.algorithm} is limited to 400 rows on the local worker to bound neighborhood work.`);
    if (!request.hyperparameters || Object.getPrototypeOf(request.hyperparameters) !== Object.prototype) throw new Error("Reducer parameters must be a plain object.");
    const keys = request.algorithm === "tsne" ? ["perplexity"] : ["umap", "isomap"].includes(request.algorithm) ? ["n_neighbors"] : [];
    if (Object.keys(request.hyperparameters).some((key) => !keys.includes(key))) throw new Error("The reducer request contains an unsupported parameter.");
    if (request.algorithm === "tsne") {
      const perplexity = request.hyperparameters.perplexity ?? 30;
      if (!Number.isInteger(perplexity) || perplexity < 1 || perplexity > Math.min(50, request.n_samples - 1)) throw new Error("t-SNE perplexity must be from 1 to the smaller of 50 or the sample count minus one.");
    }
    if (["umap", "isomap"].includes(request.algorithm)) {
      const neighbors = request.hyperparameters.n_neighbors ?? (request.algorithm === "umap" ? 15 : 5);
      if (!Number.isInteger(neighbors) || neighbors < 2 || neighbors > Math.min(50, request.n_samples - 1)) throw new Error("Neighbor count must be from 2 to the smaller of 50 or the sample count minus one.");
    }
    if (request.algorithm === "lda" && !["blobs-3class", "blobs-4class", "iris", "wine"].includes(request.dataset_name)) throw new Error("LDA needs a built-in dataset with at least three classes.");
    return { ...request, operation, hyperparameters: { ...request.hyperparameters } };
  }
  if (operation === "pca-explore") {
    const datasets = ["blobs", "blobs-3class", "blobs-4class", "moons", "circles", "spirals", "xor", "linearly-separable", "checkerboard", "iris", "wine", "breast-cancer"];
    if (!datasets.includes(request.dataset_name)) throw new Error("Choose a built-in dataset supported by the local PCA Explorer.");
    if (!Number.isInteger(request.n_samples) || request.n_samples < 10 || request.n_samples > 1000
      || !Number.isFinite(request.noise) || request.noise < 0 || request.noise > 5
      || ![2, 3].includes(request.n_components)) {
      throw new Error("Local PCA Explorer supports 10–1,000 rows, noise from 0 to 5, and two or three requested components.");
    }
    return { ...request, operation };
  }
  if (operation === "uploaded-classification") {
    if (!LOCAL_CSV_CLASSIFIERS.includes(request.algorithm)) throw new Error("Choose one of the reviewed local classifiers.");
    if (!Array.isArray(request.X) || request.X.length < 10 || request.X.length > MAX_SAMPLES
      || request.X.some((row) => !Array.isArray(row) || row.length < 2 || row.length > 10 || row.some((value) => !Number.isFinite(value)))) {
      throw new Error("Mapped local input must contain 10 to 1,000 complete rows and 2 to 10 finite numeric features.");
    }
    if (!Array.isArray(request.feature_names) || request.feature_names.length !== request.X[0].length
      || request.X.some((row) => row.length !== request.feature_names.length)
      || request.feature_names.some((name) => typeof name !== "string" || !name.trim() || name.length > 128)
      || new Set(request.feature_names.map((name) => name.trim())).size !== request.feature_names.length) throw new Error("Provide one unique, bounded name for each mapped numeric feature.");
    const labels = Array.isArray(request.y) ? [...new Set(request.y)].sort((a, b) => a - b) : [];
    if (!Array.isArray(request.y) || request.y.length !== request.X.length
      || request.y.some((value) => !Number.isInteger(value) || value < 0 || value > 9)
      || labels.length < 2 || labels.length > 10 || labels.some((value, index) => value !== index)) throw new Error("The mapped target must contain 2 to 10 contiguous integer-coded classes.");
    if (!Array.isArray(request.class_names) || request.class_names.length !== labels.length
      || request.class_names.some((name) => typeof name !== "string" || !name.trim() || name.length > 128)
      || new Set(request.class_names).size !== request.class_names.length) throw new Error("Provide a unique, bounded label for each encoded target class.");
    if (!Number.isInteger(request.resolution) || request.resolution < 20 || request.resolution > MAX_RESOLUTION) throw new Error("Choose a local grid resolution between 20 and 120.");
    if (!request.hyperparameters || Object.getPrototypeOf(request.hyperparameters) !== Object.prototype) throw new Error("Classifier parameters must be a plain object.");
    validateUploadedClassifierBudget(request, labels.length);
    return { ...request, operation, X: request.X.map((row) => [...row]), y: [...request.y], feature_names: [...request.feature_names], class_names: [...request.class_names], hyperparameters: { ...request.hyperparameters } };
  }
  if (operation === "synthetic-classification") {
    const classCount = Object.hasOwn(LOCAL_SYNTHETIC_CLASS_COUNTS, request.dataset_name)
      ? LOCAL_SYNTHETIC_CLASS_COUNTS[request.dataset_name]
      : null;
    if (!classCount || !LOCAL_CSV_CLASSIFIERS.includes(request.algorithm)) {
      throw new Error("Choose one of the shared classifiers with a supported seeded synthetic blobs dataset.");
    }
    if (!Number.isInteger(request.n_samples) || request.n_samples < 10 || request.n_samples > MAX_SAMPLES
      || !Number.isInteger(request.resolution) || request.resolution < 10 || request.resolution > MAX_RESOLUTION
      || !Number.isFinite(request.noise) || request.noise < 0 || request.noise > 5) {
      throw new Error("Synthetic local classification inputs are outside the reviewed sample, grid or noise limits.");
    }
    if (request.n_samples < Math.max(10, classCount * 4)) {
      throw new Error(`${request.dataset_name} requires at least ${classCount * 4} rows to preserve four examples per generated class.`);
    }
    if (!request.hyperparameters || Object.getPrototypeOf(request.hyperparameters) !== Object.prototype) {
      throw new Error("Synthetic local classification parameters must be a plain object.");
    }
    if (request.algorithm === "random-forest") {
      const trees = request.hyperparameters.n_estimators ?? 100;
      if (Object.keys(request.hyperparameters).some((key) => key !== "n_estimators") || !Number.isInteger(trees) || trees < 1 || trees > 100) throw new Error("Random Forest preview supports 1 to 100 trees and no other classifier parameters.");
      if (trees * request.resolution * request.resolution > 1_500_000) throw new Error("Random Forest preview exceeds the reviewed local prediction budget; reduce tree count or grid resolution.");
    } else {
      validateUploadedClassifierBudget(request, classCount);
    }
    return { ...request, operation, hyperparameters: { ...request.hyperparameters } };
  }
  if (operation === "builtin-classification") {
    const dataset = Object.hasOwn(LOCAL_BUILTIN_CLASSIFICATION_DATASETS, request.dataset_name)
      ? LOCAL_BUILTIN_CLASSIFICATION_DATASETS[request.dataset_name]
      : null;
    if (!dataset || !LOCAL_CSV_CLASSIFIERS.includes(request.algorithm)) {
      throw new Error("Choose one of the shared classifiers and a bundled two-feature scikit-learn dataset.");
    }
    if (!Number.isInteger(request.n_samples) || request.n_samples < 10 || request.n_samples > dataset.maxRows
      || !Number.isInteger(request.resolution) || request.resolution < 10 || request.resolution > MAX_RESOLUTION
      || request.noise !== 0) {
      throw new Error(`The bundled ${request.dataset_name} preview supports 10 to ${dataset.maxRows} sampled rows, grid resolution 10 to ${MAX_RESOLUTION}, and preserves the registered dataset values without added noise.`);
    }
    if (!request.hyperparameters || Object.getPrototypeOf(request.hyperparameters) !== Object.prototype) {
      throw new Error("Built-in classification parameters must be a plain object.");
    }
    validateUploadedClassifierBudget(request, dataset.classCount);
    return { ...request, operation, hyperparameters: { ...request.hyperparameters } };
  }
  if (operation === "classification-metrics") {
    const classCount = Object.hasOwn(LOCAL_SYNTHETIC_CLASS_COUNTS, request.dataset_name)
      ? LOCAL_SYNTHETIC_CLASS_COUNTS[request.dataset_name]
      : null;
    if (!classCount || !LOCAL_AUTOPSY_CLASSIFIERS.includes(request.algorithm)) {
      throw new Error("Local classification metrics support the nine seeded synthetic datasets and 13 bounded classifiers; Gaussian Process and MLP remain excluded from five-fold evaluation.");
    }
    if (!Number.isInteger(request.n_samples) || request.n_samples < Math.max(20, classCount * 5) || request.n_samples > MAX_SAMPLES
      || !Number.isFinite(request.noise) || request.noise < 0 || request.noise > 5) {
      throw new Error("Local classification metrics need at least five rows per generated class and at most 1,000 rows; noise must be between 0 and 5.");
    }
    if (!request.hyperparameters || Object.getPrototypeOf(request.hyperparameters) !== Object.prototype) {
      throw new Error("Classification metric parameters must be a plain object.");
    }
    validateSyntheticDiagnosticClassifier({ ...request, resolution: 1 });
    if (request.algorithm === "knn") {
      const neighbors = request.hyperparameters.n_neighbors ?? 5;
      if (neighbors > Math.floor(request.n_samples * 0.5)) throw new Error("KNN neighbors cannot exceed the smallest possible stratified training fold.");
      if (request.n_samples ** 2 * 10 > MAX_KNN_DISTANCE_FEATURE_OPS) throw new Error("KNN five-fold metrics exceed the local distance-computation budget.");
    }
    if (["random-forest", "extra-trees", "adaboost", "gradient-boosting"].includes(request.algorithm)
      && request.n_samples * (request.hyperparameters.n_estimators ?? (request.algorithm === "adaboost" ? 50 : 100)) * 5 > 5_000_000) {
      throw new Error("Tree ensemble metrics exceed the local five-fold fit budget.");
    }
    return { ...request, operation, hyperparameters: { ...request.hyperparameters } };
  }
  if (operation === "classification-learning-curve") {
    const classCount = Object.hasOwn(LOCAL_SYNTHETIC_CLASS_COUNTS, request.dataset_name)
      ? LOCAL_SYNTHETIC_CLASS_COUNTS[request.dataset_name]
      : null;
    if (!classCount || !LOCAL_AUTOPSY_CLASSIFIERS.includes(request.algorithm)) {
      throw new Error("Local classification learning curves support nine seeded datasets and 13 reviewed classifiers; Gaussian Process and MLP remain excluded from repeated fitting.");
    }
    if (!Number.isInteger(request.n_samples) || request.n_samples < Math.max(20, classCount * 5) || request.n_samples > 250
      || !Number.isFinite(request.noise) || request.noise < 0 || request.noise > 5) {
      throw new Error("Local learning curves need at least five rows per class, between 20 and 250 rows overall, and noise from 0 to 5.");
    }
    if (!request.hyperparameters || Object.getPrototypeOf(request.hyperparameters) !== Object.prototype) {
      throw new Error("Classification learning-curve parameters must be a plain object.");
    }
    validateSyntheticDiagnosticClassifier({ ...request, resolution: 1 });
    if (["rbf-svm", "linear-svm", "poly-svm"].includes(request.algorithm) && request.n_samples > 120) {
      throw new Error("SVM learning curves are limited to 120 rows because probability fitting repeats inside every fold.");
    }
    if (["extra-trees", "adaboost", "gradient-boosting"].includes(request.algorithm) && request.n_samples > 100) {
      throw new Error("Non-Random-Forest ensemble learning curves are limited to 100 rows.");
    }
    if (["random-forest", "extra-trees", "adaboost", "gradient-boosting"].includes(request.algorithm)) {
      const trees = request.hyperparameters.n_estimators ?? (request.algorithm === "adaboost" ? 50 : 100);
      if (trees > 25) throw new Error("Repeated local ensemble fits are limited to 25 estimators per model.");
      if (request.n_samples * trees * 30 > 5_000_000) throw new Error("Ensemble learning-curve work exceeds the local repeated-fit budget.");
    }
    if (request.algorithm === "perceptron" && request.n_samples > 120) {
      throw new Error("Perceptron learning curves are limited to 120 rows because calibration fits three internal models per fold.");
    }
    if (request.algorithm === "knn") {
      const neighbors = request.hyperparameters.n_neighbors ?? 5;
      if (neighbors > Math.floor(request.n_samples * 0.4)) throw new Error("KNN neighbors exceed the smallest conservative learning-curve training-fold bound.");
      if (request.n_samples ** 2 * 30 > 5_000_000) throw new Error("KNN learning-curve distance work exceeds the local repeated-fit budget.");
    }
    return { ...request, operation, hyperparameters: { ...request.hyperparameters } };
  }
  if (operation === "classification-cross-validation") {
    const classCount = Object.hasOwn(LOCAL_SYNTHETIC_CLASS_COUNTS, request.dataset_name)
      ? LOCAL_SYNTHETIC_CLASS_COUNTS[request.dataset_name]
      : null;
    if (!classCount || !LOCAL_AUTOPSY_CLASSIFIERS.includes(request.algorithm)) {
      throw new Error("Local classification cross-validation supports nine seeded datasets and 13 reviewed classifiers; Gaussian Process and MLP are excluded from repeated fitting.");
    }
    if (!Number.isInteger(request.n_folds) || request.n_folds < 3 || request.n_folds > 10
      || !Number.isInteger(request.n_samples) || request.n_samples < Math.max(20, classCount * request.n_folds) || request.n_samples > 250
      || !Number.isFinite(request.noise) || request.noise < 0 || request.noise > 5) {
      throw new Error("Local classification cross-validation supports 3 to 10 folds, needs enough rows per class, is limited to 250 rows, and requires noise from 0 to 5.");
    }
    if (!request.hyperparameters || Object.getPrototypeOf(request.hyperparameters) !== Object.prototype) {
      throw new Error("Classification cross-validation parameters must be a plain object.");
    }
    validateSyntheticDiagnosticClassifier({ ...request, resolution: 1 });
    const folds = request.n_folds;
    if (["rbf-svm", "linear-svm", "poly-svm"].includes(request.algorithm) && request.n_samples > 120) {
      throw new Error("SVM cross-validation is limited to 120 rows because probability fitting repeats inside every fold.");
    }
    if (["extra-trees", "adaboost", "gradient-boosting"].includes(request.algorithm) && request.n_samples > 100) {
      throw new Error("Non-Random-Forest ensemble cross-validation is limited to 100 rows.");
    }
    if (["random-forest", "extra-trees", "adaboost", "gradient-boosting"].includes(request.algorithm)) {
      const trees = request.hyperparameters.n_estimators ?? (request.algorithm === "adaboost" ? 50 : 100);
      if (trees > 25) throw new Error("Local cross-validation ensemble fits are limited to 25 estimators per model.");
      if (request.n_samples * trees * folds + 2500 * trees * folds > 5_000_000) {
        throw new Error("Ensemble cross-validation exceeds the fold-fit and decision-surface work budget.");
      }
    }
    if (request.algorithm === "perceptron" && request.n_samples > 120) {
      throw new Error("Perceptron cross-validation is limited to 120 rows because probability calibration repeats inside every fold.");
    }
    if (request.algorithm === "knn" && request.n_samples * 2500 * folds * 2 > MAX_KNN_DISTANCE_FEATURE_OPS) {
      throw new Error("KNN cross-validation decision-surface work exceeds its distance budget.");
    }
    if (request.algorithm === "knn" && request.hyperparameters.n_neighbors > Math.floor(request.n_samples * (folds - 1) / folds)) {
      throw new Error("KNN neighbors cannot exceed the smallest stratified cross-validation training fold.");
    }
    return { ...request, operation, hyperparameters: { ...request.hyperparameters } };
  }
  if (operation === "classification-coefficients") {
    const classCount = Object.hasOwn(LOCAL_SYNTHETIC_CLASS_COUNTS, request.dataset_name)
      ? LOCAL_SYNTHETIC_CLASS_COUNTS[request.dataset_name]
      : null;
    if (!classCount || !LOCAL_CSV_CLASSIFIERS.includes(request.algorithm)) {
      throw new Error("Local coefficient summaries support nine seeded synthetic datasets and the 15 shared classifiers.");
    }
    if (!Number.isInteger(request.n_samples) || request.n_samples < Math.max(10, classCount * 4) || request.n_samples > MAX_SAMPLES
      || !Number.isFinite(request.noise) || request.noise < 0 || request.noise > 5) {
      throw new Error("Local coefficient summaries require enough rows per generated class, no more than 1,000 rows, and noise from 0 to 5.");
    }
    if (["qda", "perceptron"].includes(request.algorithm) && request.n_samples < Math.max(12, classCount * 5)) {
      throw new Error(`${request.algorithm} coefficient analysis needs at least five rows per generated class and 12 rows overall.`);
    }
    if (!request.hyperparameters || Object.getPrototypeOf(request.hyperparameters) !== Object.prototype) {
      throw new Error("Classifier coefficient parameters must be a plain object.");
    }
    validateUploadedClassifierBudget({ ...request, resolution: 1 }, classCount);
    return { ...request, operation, hyperparameters: { ...request.hyperparameters } };
  }
  if (operation === "uploaded-autopsy") {
    const supported = ["logistic-regression", "knn", "decision-tree", "rbf-svm", "linear-svm", "poly-svm", "random-forest", "extra-trees", "adaboost", "gradient-boosting", "gaussian-nb", "qda", "perceptron"];
    if (!supported.includes(request.algorithm)) throw new Error("Local uploaded-data Autopsy supports 13 reviewed classifiers; Gaussian Process and MLP remain excluded by the existing one-fit budget policy.");
    if (!Array.isArray(request.X) || request.X.length < 10 || request.X.length > MAX_SAMPLES
      || request.X.some((row) => !Array.isArray(row) || row.length < 2 || row.length > 10 || row.some((value) => !Number.isFinite(value)))) {
      throw new Error(`Local Autopsy requires 10 to ${MAX_SAMPLES} complete rows and 2 to 10 finite numeric features.`);
    }
    const dimensions = request.X[0].length;
    if (request.X.some((row) => row.length !== dimensions)
      || !Array.isArray(request.feature_names) || request.feature_names.length !== dimensions
      || request.feature_names.some((name) => typeof name !== "string" || !name.trim() || name.length > 128)
      || new Set(request.feature_names.map((name) => name.trim())).size !== dimensions) throw new Error("Provide one unique name for every mapped feature.");
    if (!Array.isArray(request.y) || request.y.length !== request.X.length
      || request.y.some((value) => !Number.isInteger(value) || value < 0 || value > 9)) throw new Error("Mapped target labels must be integer-coded and aligned with the rows.");
    const labels = [...new Set(request.y)].sort((a, b) => a - b);
    if (labels.length < 2 || labels.length > 10 || labels.some((value, index) => value !== index)
      || !Array.isArray(request.class_names) || request.class_names.length !== labels.length
      || request.class_names.some((name) => typeof name !== "string" || !name.trim() || name.length > 128)
      || new Set(request.class_names.map((name) => name.trim())).size !== labels.length) throw new Error("Provide 2 to 10 contiguous encoded classes with a unique name for each class.");
    if (typeof request.source_sha256 !== "string" || !/^[a-f0-9]{64}$/i.test(request.source_sha256)
      || !Array.isArray(request.row_ids) || request.row_ids.length !== request.X.length
      || request.row_ids.some((rowId) => typeof rowId !== "string" || rowId.length > 96 || !new RegExp(`^${request.source_sha256}:[0-9]+$`, "i").test(rowId))
      || new Set(request.row_ids).size !== request.row_ids.length) throw new Error("Provide one unique stable source row ID for every mapped row.");
    if (!Number.isFinite(request.test_fraction) || request.test_fraction < 0.1 || request.test_fraction > 0.5) throw new Error("The holdout fraction must be between 0.1 and 0.5.");
    if (["rbf-svm", "linear-svm", "poly-svm", "random-forest", "extra-trees", "adaboost", "gradient-boosting"].includes(request.algorithm) && request.X.length > 400) throw new Error("SVM and ensemble held-out fits are limited to 400 rows on the local browser worker.");
    const testRows = Math.ceil(request.X.length * request.test_fraction);
    const trainRows = request.X.length - testRows;
    const classCounts = labels.map((label) => request.y.filter((value) => value === label).length);
    if (classCounts.some((count) => count < 2) || testRows < labels.length || trainRows < labels.length) throw new Error("Each class needs at least two rows, and both stratified folds must contain every class.");
    const minimumTrainingCounts = classCounts.map((count) => count - Math.ceil(count * request.test_fraction));
    if (request.algorithm === "perceptron" && minimumTrainingCounts.some((count) => count < 3)) throw new Error("Perceptron calibration needs at least three training rows in every class for its three-fold probability calibration.");
    if (request.algorithm === "qda" && minimumTrainingCounts.some((count) => count < dimensions + 1)) throw new Error("QDA needs at least one more training row per class than the mapped feature count to estimate covariance.");
    if (request.random_state !== 42) throw new Error("Local uploaded-data Autopsy uses the reviewed seed 42.");
    if (!Number.isInteger(request.max_cases) || request.max_cases < 1 || request.max_cases > 20
      || !Number.isInteger(request.neighbor_count) || request.neighbor_count < 1 || request.neighbor_count > 10) throw new Error("Autopsy failure and neighbor counts exceed their reviewed limits.");
    if (!request.hyperparameters || Object.getPrototypeOf(request.hyperparameters) !== Object.prototype) throw new Error("Autopsy classifier parameters must be a plain object.");
    const keys = request.algorithm === "logistic-regression" || ["rbf-svm", "linear-svm"].includes(request.algorithm) ? ["C"]
      : request.algorithm === "poly-svm" ? ["C", "degree"]
        : request.algorithm === "gaussian-nb" ? ["var_smoothing"]
          : request.algorithm === "decision-tree" ? ["max_depth"] : request.algorithm === "knn" ? ["n_neighbors"]
            : ["random-forest", "extra-trees", "adaboost", "gradient-boosting"].includes(request.algorithm) ? ["n_estimators"]
              : request.algorithm === "qda" ? ["reg_param"] : ["alpha"];
    if (Object.keys(request.hyperparameters).some((key) => !keys.includes(key))) throw new Error("Autopsy received an unsupported classifier parameter.");
    if (request.algorithm === "knn" && (!Number.isInteger(request.hyperparameters.n_neighbors ?? 5) || (request.hyperparameters.n_neighbors ?? 5) < 1 || (request.hyperparameters.n_neighbors ?? 5) >= Math.ceil(request.X.length * (1 - request.test_fraction)))) throw new Error("KNN neighbors must be lower than the held-out training row count.");
    if (request.algorithm === "decision-tree" && (!Number.isInteger(request.hyperparameters.max_depth ?? 5) || (request.hyperparameters.max_depth ?? 5) < 1 || (request.hyperparameters.max_depth ?? 5) > 20)) throw new Error("Tree depth must be from 1 to 20.");
    if (["random-forest", "extra-trees", "adaboost", "gradient-boosting"].includes(request.algorithm) && (!Number.isInteger(request.hyperparameters.n_estimators ?? (request.algorithm === "adaboost" ? 50 : 100)) || (request.hyperparameters.n_estimators ?? (request.algorithm === "adaboost" ? 50 : 100)) < 1 || (request.hyperparameters.n_estimators ?? (request.algorithm === "adaboost" ? 50 : 100)) > 100)) throw new Error("Ensemble size must be from 1 to 100.");
    if (request.algorithm === "logistic-regression" && (!Number.isFinite(request.hyperparameters.C ?? 1) || (request.hyperparameters.C ?? 1) <= 0 || (request.hyperparameters.C ?? 1) > 10000)) throw new Error("Logistic-regression C must be finite and between 0 and 10,000.");
    if (request.algorithm === "gaussian-nb" && (!Number.isFinite(request.hyperparameters.var_smoothing ?? 1e-9) || (request.hyperparameters.var_smoothing ?? 1e-9) < 0 || (request.hyperparameters.var_smoothing ?? 1e-9) > 1)) throw new Error("Gaussian Naive Bayes var_smoothing must be between 0 and 1.");
    if (["rbf-svm", "linear-svm", "poly-svm"].includes(request.algorithm) && (!Number.isFinite(request.hyperparameters.C ?? 1) || (request.hyperparameters.C ?? 1) <= 0 || (request.hyperparameters.C ?? 1) > 100)) throw new Error("SVM C must be finite and between 0 and 100.");
    if (request.algorithm === "poly-svm" && (!Number.isInteger(request.hyperparameters.degree ?? 3) || (request.hyperparameters.degree ?? 3) < 2 || (request.hyperparameters.degree ?? 3) > 5)) throw new Error("Polynomial SVM degree must be an integer from 2 to 5.");
    if (request.algorithm === "qda" && (!Number.isFinite(request.hyperparameters.reg_param ?? 0.01) || (request.hyperparameters.reg_param ?? 0.01) < 0 || (request.hyperparameters.reg_param ?? 0.01) > 1)) throw new Error("QDA regularization must be between 0 and 1.");
    if (request.algorithm === "perceptron" && (!Number.isFinite(request.hyperparameters.alpha ?? 0.0001) || (request.hyperparameters.alpha ?? 0.0001) < 0.0001 || (request.hyperparameters.alpha ?? 0.0001) > 1)) throw new Error("Perceptron alpha must be between 0.0001 and 1.");
    return { ...request, operation, X: request.X.map((row) => [...row]), y: [...request.y], feature_names: [...request.feature_names], class_names: [...request.class_names], row_ids: [...request.row_ids], hyperparameters: { ...request.hyperparameters } };
  }
  if (operation === "uploaded-permutation") {
    if (!LOCAL_AUTOPSY_CLASSIFIERS.includes(request.algorithm)) throw new Error("Local CSV permutation importance supports 13 reviewed classifiers; Gaussian Process and MLP remain excluded by the fit budget.");
    if (!Array.isArray(request.X) || request.X.length < 12 || request.X.length > MAX_SAMPLES
      || request.X.some((row) => !Array.isArray(row) || row.length < 2 || row.length > 10 || row.some((value) => !Number.isFinite(value)))) {
      throw new Error(`Mapped CSV permutation requires 12 to ${MAX_SAMPLES} complete rows and 2 to 10 finite numeric features.`);
    }
    const dimensions = request.X[0].length;
    if (request.X.some((row) => row.length !== dimensions)
      || !Array.isArray(request.feature_names) || request.feature_names.length !== dimensions
      || request.feature_names.some((name) => typeof name !== "string" || !name.trim() || name.length > 128)
      || new Set(request.feature_names.map((name) => name.trim())).size !== dimensions) throw new Error("Provide one unique name for every mapped feature.");
    if (!Array.isArray(request.y) || request.y.length !== request.X.length
      || request.y.some((value) => !Number.isInteger(value) || value < 0 || value > 9)) throw new Error("Mapped permutation targets must be integer-coded and aligned with the rows.");
    const labels = [...new Set(request.y)].sort((a, b) => a - b);
    if (labels.length < 2 || labels.length > 10 || labels.some((value, index) => value !== index)
      || !Array.isArray(request.class_names) || request.class_names.length !== labels.length
      || request.class_names.some((name) => typeof name !== "string" || !name.trim() || name.length > 128)
      || new Set(request.class_names.map((name) => name.trim())).size !== labels.length) throw new Error("Provide 2 to 10 contiguous encoded classes with a unique name for each class.");
    if (typeof request.source_sha256 !== "string" || !/^[a-f0-9]{64}$/i.test(request.source_sha256)
      || !Array.isArray(request.row_ids) || request.row_ids.length !== request.X.length
      || request.row_ids.some((rowId) => typeof rowId !== "string" || rowId.length > 96 || !new RegExp(`^${request.source_sha256}:[0-9]+$`, "i").test(rowId))
      || new Set(request.row_ids).size !== request.row_ids.length) throw new Error("Provide one unique stable source row ID for every mapped row.");
    if (!LOCAL_CLASSIFIER_PARAMETER_KEYS[request.algorithm]
      || !request.hyperparameters || Object.getPrototypeOf(request.hyperparameters) !== Object.prototype) throw new Error("Permutation classifier parameters must be a plain object.");
    if (Object.keys(request.hyperparameters).some((key) => !LOCAL_CLASSIFIER_PARAMETER_KEYS[request.algorithm].includes(key))) throw new Error("Permutation importance received unsupported classifier parameters.");
    if (!Number.isInteger(request.n_repeats) || request.n_repeats < 2 || request.n_repeats > 5) throw new Error("Local CSV permutation supports 2 to 5 repeats.");
    if (!Number.isInteger(request.random_state) || request.random_state !== 42) throw new Error("Local CSV permutation importance uses the reviewed seed 42.");
    if (!["accuracy", "balanced_accuracy", "f1_macro"].includes(request.scoring)) throw new Error("Choose accuracy, balanced accuracy or macro F1 scoring.");
    const testRows = Math.ceil(request.X.length * 0.25);
    const trainRows = request.X.length - testRows;
    const classCounts = labels.map((label) => request.y.filter((value) => value === label).length);
    if (classCounts.some((count) => count < 3) || testRows < labels.length || trainRows < labels.length) throw new Error("Each mapped class needs at least three rows, and both stratified folds must contain every class.");
    if (testRows * dimensions * request.n_repeats > 50_000) throw new Error("Mapped permutation repeats exceed the reviewed feature/holdout work budget.");
    if (["rbf-svm", "linear-svm", "poly-svm", "random-forest", "extra-trees", "adaboost", "gradient-boosting"].includes(request.algorithm) && request.X.length > 400) throw new Error("SVM and ensemble permutation fits are limited to 400 mapped rows.");
    const minimumTrainingCounts = classCounts.map((count) => count - Math.ceil(count * 0.25));
    if (request.algorithm === "qda" && minimumTrainingCounts.some((count) => count < dimensions + 1)) throw new Error("QDA needs at least one more training row per class than the mapped feature count.");
    if (request.algorithm === "knn" && (!Number.isInteger(request.hyperparameters.n_neighbors ?? 5)
      || (request.hyperparameters.n_neighbors ?? 5) < 1 || (request.hyperparameters.n_neighbors ?? 5) >= trainRows)) throw new Error("KNN neighbors must be lower than the training rows in the stratified 75/25 split.");
    validateUploadedClassifierBudget({ ...request, resolution: 1 }, labels.length);
    return { ...request, operation, X: request.X.map((row) => [...row]), y: [...request.y], feature_names: [...request.feature_names], class_names: [...request.class_names], row_ids: [...request.row_ids], hyperparameters: { ...request.hyperparameters } };
  }
  if (operation === "uploaded-calibration") {
    if (!LOCAL_AUTOPSY_CLASSIFIERS.includes(request.algorithm)) throw new Error("Local CSV calibration supports the 13 reviewed probability classifiers; Gaussian Process and MLP remain excluded by the fit budget.");
    if (!Array.isArray(request.X) || request.X.length < 12 || request.X.length > MAX_SAMPLES
      || request.X.some((row) => !Array.isArray(row) || row.length < 2 || row.length > 10 || row.some((value) => !Number.isFinite(value)))) {
      throw new Error(`Mapped CSV calibration requires 12 to ${MAX_SAMPLES} complete rows and 2 to 10 finite numeric features.`);
    }
    const dimensions = request.X[0].length;
    if (request.X.some((row) => row.length !== dimensions)
      || !Array.isArray(request.feature_names) || request.feature_names.length !== dimensions
      || request.feature_names.some((name) => typeof name !== "string" || !name.trim() || name.length > 128)
      || new Set(request.feature_names.map((name) => name.trim())).size !== dimensions) throw new Error("Provide one unique name for every mapped feature.");
    if (!Array.isArray(request.y) || request.y.length !== request.X.length
      || request.y.some((value) => !Number.isInteger(value) || value < 0 || value > 1)) throw new Error("Mapped calibration requires binary integer-coded targets aligned with the rows.");
    const classCounts = [request.y.filter((value) => value === 0).length, request.y.filter((value) => value === 1).length];
    if (classCounts.some((count) => count < 3)
      || !Array.isArray(request.class_names) || request.class_names.length !== 2
      || request.class_names.some((name) => typeof name !== "string" || !name.trim() || name.length > 128)
      || new Set(request.class_names.map((name) => name.trim())).size !== 2) throw new Error("Each mapped class needs at least three rows and one unique name.");
    if (typeof request.source_sha256 !== "string" || !/^[a-f0-9]{64}$/i.test(request.source_sha256)
      || !Array.isArray(request.row_ids) || request.row_ids.length !== request.X.length
      || request.row_ids.some((rowId) => typeof rowId !== "string" || rowId.length > 96 || !new RegExp(`^${request.source_sha256}:[0-9]+$`, "i").test(rowId))
      || new Set(request.row_ids).size !== request.row_ids.length) throw new Error("Provide one unique stable source row ID for every mapped row.");
    if (!LOCAL_CLASSIFIER_PARAMETER_KEYS[request.algorithm]
      || !request.hyperparameters || Object.getPrototypeOf(request.hyperparameters) !== Object.prototype) throw new Error("Calibration classifier parameters must be a plain object.");
    if (Object.keys(request.hyperparameters).some((key) => !LOCAL_CLASSIFIER_PARAMETER_KEYS[request.algorithm].includes(key))) throw new Error("Calibration received unsupported classifier parameters.");
    if (!Number.isInteger(request.n_bins) || request.n_bins < 2 || request.n_bins > 20) throw new Error("Choose between 2 and 20 reliability bins.");
    if (!Number.isInteger(request.random_state) || request.random_state !== 42) throw new Error("Local CSV calibration uses the reviewed seed 42.");
    const trainRows = request.X.length - Math.ceil(request.X.length * 0.25);
    const minimumTrainingCounts = classCounts.map((count) => count - Math.ceil(count * 0.25));
    if (minimumTrainingCounts.some((count) => count < 1)) throw new Error("Both binary classes must appear in the stratified training and holdout folds.");
    if (request.algorithm === "perceptron" && minimumTrainingCounts.some((count) => count < 3)) throw new Error("Perceptron calibration needs at least three training rows per class for its internal calibration folds.");
    if (request.algorithm === "qda" && minimumTrainingCounts.some((count) => count < dimensions + 1)) throw new Error("QDA needs at least one more training row per class than the mapped feature count.");
    if (request.algorithm === "knn" && (request.hyperparameters.n_neighbors ?? 5) >= trainRows) throw new Error("KNN neighbors must be lower than the training rows in the stratified 75/25 split.");
    validateUploadedClassifierBudget({ ...request, resolution: 1 }, 2);
    return { ...request, operation, X: request.X.map((row) => [...row]), y: [...request.y], feature_names: [...request.feature_names], class_names: [...request.class_names], row_ids: [...request.row_ids], hyperparameters: { ...request.hyperparameters } };
  }
  if (operation === "uploaded-fairness") {
    if (!LOCAL_AUTOPSY_CLASSIFIERS.includes(request.algorithm)) throw new Error("Local CSV group diagnostics support the 13 reviewed probability classifiers; Gaussian Process and MLP remain excluded by the fit budget.");
    if (!Array.isArray(request.X) || request.X.length < 40 || request.X.length > MAX_SAMPLES
      || request.X.some((row) => !Array.isArray(row) || row.length < 2 || row.length > 10 || row.some((value) => !Number.isFinite(value)))) {
      throw new Error(`Mapped CSV group diagnostics require 40 to ${MAX_SAMPLES} complete rows and 2 to 10 finite numeric features.`);
    }
    const dimensions = request.X[0].length;
    if (request.X.some((row) => row.length !== dimensions)
      || !Array.isArray(request.feature_names) || request.feature_names.length !== dimensions
      || request.feature_names.some((name) => typeof name !== "string" || !name.trim() || name.length > 128)
      || new Set(request.feature_names.map((name) => name.trim())).size !== dimensions) throw new Error("Provide one unique name for every mapped feature.");
    if (!Array.isArray(request.y) || request.y.length !== request.X.length
      || request.y.some((value) => !Number.isInteger(value) || value < 0 || value > 1)) throw new Error("Mapped group diagnostics require binary integer-coded targets aligned with the rows.");
    const classCounts = [request.y.filter((value) => value === 0).length, request.y.filter((value) => value === 1).length];
    if (classCounts.some((count) => count < 4)
      || !Array.isArray(request.class_names) || request.class_names.length !== 2
      || request.class_names.some((name) => typeof name !== "string" || !name.trim() || name.length > 128)
      || new Set(request.class_names.map((name) => name.trim())).size !== 2) throw new Error("Each mapped class needs at least four rows and one unique name.");
    if (typeof request.source_sha256 !== "string" || !/^[a-f0-9]{64}$/i.test(request.source_sha256)
      || !Array.isArray(request.row_ids) || request.row_ids.length !== request.X.length
      || request.row_ids.some((rowId) => typeof rowId !== "string" || rowId.length > 96 || !new RegExp(`^${request.source_sha256}:[0-9]+$`, "i").test(rowId))
      || new Set(request.row_ids).size !== request.row_ids.length) throw new Error("Provide one unique stable source row ID for every mapped row.");
    if (!Number.isInteger(request.group_feature_index) || request.group_feature_index < 0 || request.group_feature_index >= dimensions) throw new Error("Choose an existing mapped feature for the exploratory slices.");
    if (!Number.isFinite(request.group_quantile) || request.group_quantile < 0.25 || request.group_quantile > 0.75) throw new Error("Group cutoff quantile must be between 0.25 and 0.75.");
    if (!LOCAL_CLASSIFIER_PARAMETER_KEYS[request.algorithm]
      || !request.hyperparameters || Object.getPrototypeOf(request.hyperparameters) !== Object.prototype) throw new Error("Group classifier parameters must be a plain object.");
    if (Object.keys(request.hyperparameters).some((key) => !LOCAL_CLASSIFIER_PARAMETER_KEYS[request.algorithm].includes(key))) throw new Error("Group diagnostics received unsupported classifier parameters.");
    if (!Number.isInteger(request.random_state) || request.random_state !== 42) throw new Error("Local CSV group diagnostics use the reviewed seed 42.");
    const trainRows = request.X.length - Math.ceil(request.X.length * 0.25);
    const minimumTrainingCounts = classCounts.map((count) => count - Math.ceil(count * 0.25));
    if (minimumTrainingCounts.some((count) => count < 1)) throw new Error("Both binary classes must appear in the stratified training and holdout folds.");
    if (request.algorithm === "perceptron" && minimumTrainingCounts.some((count) => count < 3)) throw new Error("Perceptron calibration needs at least three training rows per class for its internal calibration folds.");
    if (request.algorithm === "qda" && minimumTrainingCounts.some((count) => count < dimensions + 1)) throw new Error("QDA needs at least one more training row per class than the mapped feature count.");
    if (request.algorithm === "knn" && (request.hyperparameters.n_neighbors ?? 5) >= trainRows) throw new Error("KNN neighbors must be lower than the training rows in the stratified 75/25 split.");
    validateUploadedClassifierBudget({ ...request, resolution: 1 }, 2);
    return { ...request, operation, X: request.X.map((row) => [...row]), y: [...request.y], feature_names: [...request.feature_names], class_names: [...request.class_names], row_ids: [...request.row_ids], hyperparameters: { ...request.hyperparameters } };
  }
  if (operation === "uploaded-robustness") {
    if (!LOCAL_AUTOPSY_CLASSIFIERS.includes(request.algorithm)) throw new Error("Local CSV shift diagnostics support the 13 reviewed one-fit classifiers; Gaussian Process and MLP remain excluded by the fit budget.");
    if (!Array.isArray(request.X) || request.X.length < 40 || request.X.length > MAX_SAMPLES
      || request.X.some((row) => !Array.isArray(row) || row.length < 2 || row.length > 10 || row.some((value) => !Number.isFinite(value)))) {
      throw new Error(`Mapped CSV shift diagnostics require 40 to ${MAX_SAMPLES} complete rows and 2 to 10 finite numeric features.`);
    }
    const dimensions = request.X[0].length;
    if (request.X.some((row) => row.length !== dimensions)
      || !Array.isArray(request.feature_names) || request.feature_names.length !== dimensions
      || request.feature_names.some((name) => typeof name !== "string" || !name.trim() || name.length > 128)
      || new Set(request.feature_names.map((name) => name.trim())).size !== dimensions) throw new Error("Provide one unique name for every mapped feature.");
    if (!Array.isArray(request.y) || request.y.length !== request.X.length
      || request.y.some((value) => !Number.isInteger(value) || value < 0 || value > 1)) throw new Error("Mapped shift diagnostics require binary integer-coded targets aligned with the rows.");
    const classCounts = [request.y.filter((value) => value === 0).length, request.y.filter((value) => value === 1).length];
    if (classCounts.some((count) => count < 4)
      || !Array.isArray(request.class_names) || request.class_names.length !== 2
      || request.class_names.some((name) => typeof name !== "string" || !name.trim() || name.length > 128)
      || new Set(request.class_names.map((name) => name.trim())).size !== 2) throw new Error("Each mapped class needs at least four rows and one unique name.");
    if (typeof request.source_sha256 !== "string" || !/^[a-f0-9]{64}$/i.test(request.source_sha256)
      || !Array.isArray(request.row_ids) || request.row_ids.length !== request.X.length
      || request.row_ids.some((rowId) => typeof rowId !== "string" || rowId.length > 96 || !new RegExp(`^${request.source_sha256}:[0-9]+$`, "i").test(rowId))
      || new Set(request.row_ids).size !== request.row_ids.length) throw new Error("Provide one unique stable source row ID for every mapped row.");
    if (!['covariate', 'label'].includes(request.shift_kind)) throw new Error("Choose a supported covariate or label shift.");
    if (!Number.isInteger(request.shift_feature_index) || request.shift_feature_index < 0 || request.shift_feature_index >= dimensions) throw new Error("Choose an existing mapped feature for the covariate shift.");
    if (!Number.isFinite(request.shift_value) || request.shift_value < -5 || request.shift_value > 5) throw new Error("Standardized feature shift must be between -5 and 5 training standard deviations.");
    if (!Number.isFinite(request.positive_prevalence) || request.positive_prevalence < 0.1 || request.positive_prevalence > 0.9) throw new Error("Shifted positive prevalence must be between 10% and 90%.");
    if (request.random_state !== 42) throw new Error("Local CSV shift diagnostics use the reviewed seed 42.");
    if (!LOCAL_CLASSIFIER_PARAMETER_KEYS[request.algorithm] || !request.hyperparameters || Object.getPrototypeOf(request.hyperparameters) !== Object.prototype
      || Object.keys(request.hyperparameters).some((key) => !LOCAL_CLASSIFIER_PARAMETER_KEYS[request.algorithm].includes(key))) throw new Error("Shift diagnostics received unsupported classifier parameters.");
    const trainRows = request.X.length - Math.ceil(request.X.length * 0.25);
    const minimumTrainingCounts = classCounts.map((count) => count - Math.ceil(count * 0.25));
    if (minimumTrainingCounts.some((count) => count < 1)) throw new Error("Both binary classes must appear in the stratified training and holdout folds.");
    if (request.algorithm === "perceptron" && minimumTrainingCounts.some((count) => count < 3)) throw new Error("Perceptron probability calibration needs at least three training rows per class.");
    if (request.algorithm === "qda" && minimumTrainingCounts.some((count) => count < dimensions + 1)) throw new Error("QDA needs one more training row per class than the mapped feature count.");
    if (request.algorithm === "knn" && (request.hyperparameters.n_neighbors ?? 5) >= trainRows) throw new Error("KNN neighbors must be lower than the mapped CSV training row count.");
    validateUploadedClassifierBudget({ ...request, resolution: 1 }, 2);
    return { ...request, operation, X: request.X.map((row) => [...row]), y: [...request.y], feature_names: [...request.feature_names], class_names: [...request.class_names], row_ids: [...request.row_ids], hyperparameters: { ...request.hyperparameters } };
  }
  if (operation === "autopsy") {
    const syntheticClassCount = Object.hasOwn(LOCAL_SYNTHETIC_CLASS_COUNTS, request.dataset_name)
      ? LOCAL_SYNTHETIC_CLASS_COUNTS[request.dataset_name] : null;
    const builtin = Object.hasOwn(LOCAL_BUILTIN_CLASSIFICATION_DATASETS, request.dataset_name)
      ? LOCAL_BUILTIN_CLASSIFICATION_DATASETS[request.dataset_name] : null;
    const classCount = syntheticClassCount ?? builtin?.classCount ?? null;
    if (!classCount || !LOCAL_AUTOPSY_CLASSIFIERS.includes(request.algorithm)) {
      throw new Error("Local Model Autopsy supports the nine seeded synthetic datasets and registered Iris, Wine, and Breast Cancer rows with 13 bounded shared classifiers; Gaussian Process and MLP remain excluded by the current fit budget.");
    }
    if (!request.hyperparameters || Object.getPrototypeOf(request.hyperparameters) !== Object.prototype) {
      throw new Error("Model Autopsy hyperparameters must be a plain object.");
    }
    const minimumRows = Math.max(10, classCount * 4);
    const maximumRows = builtin?.maxRows ?? MAX_SAMPLES;
    if (!Number.isInteger(request.n_samples) || request.n_samples < minimumRows || request.n_samples > maximumRows) {
      throw new Error(`${request.dataset_name} local Model Autopsy requires ${minimumRows} to ${maximumRows} rows.`);
    }
    if (builtin && request.noise !== 0) throw new Error("Registered scikit-learn source rows are evaluated unchanged; bundled-data Autopsy requires noise fixed at zero.");
    if (["perceptron", "qda"].includes(request.algorithm) && request.n_samples < 12) throw new Error(`${request.algorithm} local Autopsy needs at least 12 rows for its stratified training fit.`);
    if (["rbf-svm", "linear-svm", "poly-svm", "extra-trees", "adaboost", "gradient-boosting", ...(builtin ? ["random-forest"] : [])].includes(request.algorithm) && request.n_samples > 400) throw new Error("SVM and ensemble Autopsy fits are limited to 400 rows on the local browser worker.");
    if (request.algorithm === "random-forest") {
      const trees = request.hyperparameters.n_estimators ?? 100;
      if (Object.keys(request.hyperparameters).some((key) => key !== "n_estimators") || !Number.isInteger(trees) || trees < 1 || trees > 100) throw new Error("Random Forest Autopsy supports 1 to 100 trees and no other classifier parameters.");
    } else {
      validateUploadedClassifierBudget({ ...request, resolution: 1 }, classCount);
    }
    if (!Number.isFinite(request.noise) || request.noise < 0 || request.noise > 5) throw new Error("Noise must be between 0 and 5.");
    if (!Number.isFinite(request.test_fraction) || request.test_fraction < 0.1 || request.test_fraction > 0.5) throw new Error("The holdout fraction must be between 0.1 and 0.5.");
    if (!Number.isInteger(request.random_state) || request.random_state !== 42) throw new Error("The local autopsy pilot uses the reviewed seed 42.");
    if (!Number.isInteger(request.max_cases) || request.max_cases < 1 || request.max_cases > 20) throw new Error("The local autopsy can return at most 20 failure cases.");
    if (!Number.isInteger(request.neighbor_count) || request.neighbor_count < 1 || request.neighbor_count > 10) throw new Error("The local autopsy can return at most 10 neighbors.");
    if (request.algorithm === "knn") {
      const n = request.hyperparameters.n_neighbors ?? 5;
      if (!Number.isInteger(n) || n < 1 || n > 30 || n >= Math.ceil(request.n_samples * (1 - request.test_fraction))) throw new Error("KNN neighbors must be positive, at most 30, and lower than the training row count.");
    }
    if (request.algorithm === "decision-tree") {
      const depth = request.hyperparameters.max_depth ?? 5;
      if (!Number.isInteger(depth) || depth < 1 || depth > 20) throw new Error("Tree depth must be an integer from 1 to 20.");
    }
    if (request.algorithm === "random-forest") {
      const trees = request.hyperparameters.n_estimators ?? 100;
      if (!Number.isInteger(trees) || trees < 1 || trees > 100) throw new Error("Random Forest tree count must be an integer from 1 to 100.");
    }
    if (request.algorithm === "logistic-regression") {
      const c = request.hyperparameters.C ?? 1;
      if (!Number.isFinite(c) || c <= 0 || c > 10000) throw new Error("Logistic-regression C must be a finite value between 0 and 10,000.");
    }
    if (request.algorithm === "gaussian-nb") {
      const v = request.hyperparameters.var_smoothing ?? 1e-9;
      if (!Number.isFinite(v) || v < 0 || v > 1) throw new Error("Gaussian Naive Bayes var_smoothing must be between 0 and 1.");
    }
    if (syntheticClassCount) validateSyntheticDiagnosticClassifier(request);
    return { ...request, operation, dataset_name: request.dataset_name };
  }
  if (operation === "training-errors") {
    const classCount = Object.hasOwn(LOCAL_SYNTHETIC_CLASS_COUNTS, request.dataset_name)
      ? LOCAL_SYNTHETIC_CLASS_COUNTS[request.dataset_name] : null;
    if (!classCount || !LOCAL_AUTOPSY_CLASSIFIERS.includes(request.algorithm)) {
      throw new Error("Local training-error inspection supports the nine seeded synthetic classification datasets and 13 bounded classifiers.");
    }
    if (!Number.isInteger(request.n_samples) || request.n_samples < Math.max(10, classCount * 4) || request.n_samples > MAX_SAMPLES) {
      throw new Error(`Choose between ${Math.max(10, classCount * 4)} and ${MAX_SAMPLES} rows for local training-error inspection.`);
    }
    if (!Number.isFinite(request.noise) || request.noise < 0 || request.noise > 5) throw new Error("Noise must be between 0 and 5.");
    if (!request.hyperparameters || Object.getPrototypeOf(request.hyperparameters) !== Object.prototype) throw new Error("Training-error parameters must be a plain object.");
    validateSyntheticDiagnosticClassifier(request);
    return { ...request, operation, hyperparameters: { ...request.hyperparameters } };
  }
  if (operation === "training-playground") {
    const algorithms = ["logistic-regression", "mlp", "decision-tree", "knn", "adaboost", "gradient-boosting", "random-forest"];
    const datasets = Object.keys(LOCAL_SYNTHETIC_CLASS_COUNTS);
    if (!algorithms.includes(request.algorithm) || !datasets.includes(request.dataset_name)) {
      throw new Error("Local training playback supports the seven existing classifiers on nine seeded synthetic datasets.");
    }
    if (!Number.isInteger(request.n_samples) || request.n_samples < 20 || request.n_samples > 250
      || !Number.isFinite(request.noise) || request.noise < 0 || request.noise > 5
      || !Number.isInteger(request.resolution) || request.resolution < 10 || request.resolution > 48) {
      throw new Error("Local training playback supports 20–250 rows, noise from 0 to 5, and a 10–48 grid resolution.");
    }
    const keys = request.algorithm === "logistic-regression" ? ["n_epochs"]
      : request.algorithm === "mlp" ? ["max_epochs", "hidden_layer_sizes"]
        : request.algorithm === "decision-tree" ? ["max_depth"]
          : request.algorithm === "knn" ? ["max_k"] : ["n_estimators"];
    const h = request.hyperparameters;
    if (!h || Object.getPrototypeOf(h) !== Object.prototype || Object.keys(h).some((key) => !keys.includes(key))) {
      throw new Error("Training playback contains unsupported algorithm parameters.");
    }
    const value = (key, fallback) => h[key] ?? fallback;
    const nGrid = request.resolution ** 2;
    const levels = request.algorithm === "decision-tree" ? value("max_depth", 10)
      : request.algorithm === "knn" ? value("max_k", 15)
        : request.algorithm === "logistic-regression" ? value("n_epochs", 50)
          : request.algorithm === "mlp" ? value("max_epochs", 50)
            : Math.ceil(value("n_estimators", request.algorithm === "adaboost" ? 50 : 50) / Math.max(1, Math.floor(value("n_estimators", 50) / 25))) * value("n_estimators", 50) / 2;
    const predictionWork = request.n_samples * nGrid * levels;
    const allowedWork = request.algorithm === "mlp" ? 45_000_000 : 35_000_000;
    if (predictionWork > allowedWork) throw new Error("Training playback exceeds the local frame-generation budget; reduce rows, grid resolution, or iteration count.");
    if (request.algorithm === "knn" && value("max_k", 15) > request.n_samples) throw new Error("K cannot exceed the number of training rows.");
    if (request.algorithm === "decision-tree" && (!Number.isInteger(value("max_depth", 10)) || value("max_depth", 10) < 1 || value("max_depth", 10) > 20)) throw new Error("Tree depth must be between 1 and 20.");
    if (request.algorithm === "mlp" && (!Number.isInteger(value("max_epochs", 50)) || value("max_epochs", 50) < 1 || value("max_epochs", 50) > 100 || !Number.isInteger(value("hidden_layer_sizes", 50)) || value("hidden_layer_sizes", 50) < 1 || value("hidden_layer_sizes", 50) > 100)) throw new Error("MLP playback supports 1–100 epochs and 1–100 hidden units.");
    if (request.algorithm === "logistic-regression" && (!Number.isInteger(value("n_epochs", 50)) || value("n_epochs", 50) < 1 || value("n_epochs", 50) > 100)) throw new Error("Logistic-regression playback supports 1–100 iterations.");
    if (["adaboost", "gradient-boosting", "random-forest"].includes(request.algorithm) && (!Number.isInteger(value("n_estimators", 50)) || value("n_estimators", 50) < 1 || value("n_estimators", 50) > 100)) throw new Error("Ensemble playback supports 1–100 estimators within the local work budget.");
    if (request.algorithm === "knn" && (!Number.isInteger(value("max_k", 15)) || value("max_k", 15) < 1 || value("max_k", 15) > 30)) throw new Error("KNN playback supports K values from 1 to 30.");
    return { ...request, operation, hyperparameters: { ...h } };
  }
  if (operation === "algorithm-race") {
    const datasets = Object.keys(LOCAL_SYNTHETIC_CLASS_COUNTS);
    const algorithms = ["logistic-regression", "knn", "decision-tree", "rbf-svm", "linear-svm", "poly-svm", "random-forest", "extra-trees", "adaboost", "gradient-boosting", "gaussian-nb", "qda", "perceptron"];
    const classCount = LOCAL_SYNTHETIC_CLASS_COUNTS[request.dataset_name];
    if (!classCount || !datasets.includes(request.dataset_name) || !Array.isArray(request.algorithms)
      || request.algorithms.length < 2 || request.algorithms.length > 6
      || new Set(request.algorithms).size !== request.algorithms.length
      || Array.from(request.algorithms).some((algorithm) => !algorithms.includes(algorithm))) {
      throw new Error("Local Algorithm Race supports two to six distinct bounded classifiers on nine seeded datasets; Gaussian Process and MLP remain excluded by the fit budget.");
    }
    if (!Number.isInteger(request.n_samples) || request.n_samples < Math.max(20, classCount * 5) || request.n_samples > 400
      || !Number.isFinite(request.noise) || request.noise < 0 || request.noise > 5
      || !Number.isInteger(request.resolution) || request.resolution < 10 || request.resolution > 48) {
      throw new Error(`Local Algorithm Race supports ${Math.max(20, classCount * 5)}–400 rows, noise from 0 to 5, and a 10–48 grid resolution.`);
    }
    const work = request.algorithms.length * (request.n_samples ** 2 + request.resolution ** 2 * request.n_samples * 4)
      + request.algorithms.filter((algorithm) => ["rbf-svm", "linear-svm", "poly-svm"].includes(algorithm)).length * request.n_samples ** 3 * 5;
    if (work > 200_000_000) throw new Error("This Algorithm Race exceeds the local fit and surface budget; reduce rows, grid resolution, or selected algorithms.");
    for (const algorithm of request.algorithms) {
      validateUploadedClassifierBudget({ algorithm, hyperparameters: {}, n_samples: request.n_samples, resolution: request.resolution }, classCount);
    }
    return { ...request, operation, algorithms: [...request.algorithms] };
  }
  if (operation === "benchmark-suite") {
    const datasets = ["blobs", "blobs-3class", "blobs-4class", "moons", "circles", "spirals", "xor", "linearly-separable", "checkerboard", "iris", "wine", "breast-cancer"];
    const algorithms = ["logistic-regression", "knn", "decision-tree", "rbf-svm", "linear-svm", "poly-svm", "random-forest", "extra-trees", "adaboost", "gradient-boosting", "gaussian-nb", "qda", "perceptron"];
    if (!Array.isArray(request.datasets) || request.datasets.length < 1 || request.datasets.length > 4
      || new Set(request.datasets).size !== request.datasets.length || request.datasets.some((dataset) => !datasets.includes(dataset))
      || !Array.isArray(request.algorithms) || request.algorithms.length < 2 || request.algorithms.length > 6
      || new Set(request.algorithms).size !== request.algorithms.length || request.algorithms.some((algorithm) => !algorithms.includes(algorithm))) {
      throw new Error("Local Benchmark supports one to four bundled datasets and two to six bounded classifiers; Gaussian Process and MLP require explicit server fallback.");
    }
    if (!Number.isInteger(request.n_samples) || request.n_samples < 60 || request.n_samples > 400
      || !Number.isFinite(request.noise) || request.noise < 0 || request.noise > 5) {
      throw new Error("Local Benchmark supports 60–400 samples and noise from 0 to 5.");
    }
    const svmCount = request.algorithms.filter((algorithm) => ["rbf-svm", "linear-svm", "poly-svm"].includes(algorithm)).length;
    const work = request.datasets.length * (request.algorithms.length * request.n_samples ** 2 + svmCount * request.n_samples ** 3 * 5);
    if (work > 600_000_000) throw new Error("This Benchmark selection exceeds the local fit budget; reduce datasets, rows, or selected algorithms.");
    return { ...request, operation, algorithms: [...request.algorithms], datasets: [...request.datasets] };
  }
  if (operation === "hyperparameter-comparison") {
    const datasets = ["blobs", "moons", "circles", "spirals", "xor", "linearly-separable", "checkerboard", "breast-cancer"];
    const parameterKeys = {
      "logistic-regression": ["C"], "knn": ["n_neighbors"], "decision-tree": ["max_depth"],
      "rbf-svm": ["C"], "linear-svm": ["C"], "random-forest": ["n_estimators"],
      "gradient-boosting": ["n_estimators"], "gaussian-nb": ["var_smoothing"],
    };
    if (!Object.hasOwn(parameterKeys, request.algorithm) || !datasets.includes(request.dataset_name)
      || !Array.isArray(request.configs) || request.configs.length !== 4
      || !Number.isInteger(request.n_samples) || request.n_samples < 60 || request.n_samples > 400
      || !Number.isFinite(request.noise) || request.noise < 0 || request.noise > 5
      || !Number.isInteger(request.resolution) || request.resolution < 10 || request.resolution > 48) {
      throw new Error("Local hyperparameter comparison supports four reviewed presets, eight bounded classifiers, eight bundled binary datasets, 60–400 rows and a 10–48 grid.");
    }
    const key = parameterKeys[request.algorithm][0];
    const values = request.configs.map((config) => {
      if (!config || Object.getPrototypeOf(config) !== Object.prototype || Object.keys(config).length !== 1 || !Object.hasOwn(config, key)) {
        throw new Error(`Each local preset must contain only ${key}.`);
      }
      const value = config[key];
      const valid = key === "C" ? Number.isFinite(value) && value > 0 && value <= 100
        : key === "n_neighbors" ? Number.isInteger(value) && value >= 1 && value <= Math.min(30, request.n_samples - 1)
        : key === "max_depth" ? Number.isInteger(value) && value >= 1 && value <= 20
        : key === "var_smoothing" ? Number.isFinite(value) && value >= 0 && value <= 1
        : Number.isInteger(value) && value >= 1 && value <= 100;
      if (!valid) throw new Error(`The ${key} preset exceeds its reviewed local range.`);
      return value;
    });
    if (new Set(values).size !== values.length) throw new Error("Local comparison presets must be unique.");
    const svmWork = ["rbf-svm", "linear-svm"].includes(request.algorithm) ? request.n_samples ** 3 * 5 * request.configs.length : 0;
    const work = svmWork + request.configs.length * request.n_samples * request.resolution ** 2 * 4;
    if (work > 600_000_000) throw new Error("This comparison exceeds the local fit and surface budget; reduce rows or grid resolution.");
    return { ...request, operation, configs: request.configs.map((config) => ({ ...config })) };
  }
  if (operation === "dataset-generator-preview") {
    if (!["spiral", "xor", "gaussian", "swiss-roll", "circles", "moons", "linearly-separable"].includes(request.generator)
      || !Number.isInteger(request.n_samples) || request.n_samples < 50 || request.n_samples > 1_000
      || !Number.isFinite(request.noise) || request.noise < 0 || request.noise > 2
      || !Number.isInteger(request.n_classes) || request.n_classes < 2 || request.n_classes > 4) {
      throw new Error("Local dataset previews support seven seeded generators, 50–1,000 rows, noise 0–2 and two to four classes.");
    }
    return { ...request, operation };
  }
  if (operation === "recommendations") {
    if (!Object.hasOwn(LOCAL_SYNTHETIC_CLASS_COUNTS, request.dataset_name)) throw new Error("Local algorithm suggestions support the nine seeded synthetic classification datasets.");
    if (!Number.isInteger(request.n_samples) || request.n_samples < 10 || request.n_samples > MAX_SAMPLES) throw new Error(`Choose between 10 and ${MAX_SAMPLES} rows for local suggestions.`);
    if (!Number.isFinite(request.noise) || request.noise < 0 || request.noise > 5) throw new Error("Noise must be between 0 and 5.");
    return { ...request, operation };
  }
  if (operation === "permutation") {
    const supported = LOCAL_AUTOPSY_CLASSIFIERS;
    const classCount = Object.hasOwn(LOCAL_SYNTHETIC_CLASS_COUNTS, request.dataset_name)
      ? LOCAL_SYNTHETIC_CLASS_COUNTS[request.dataset_name]
      : null;
    if (!classCount || !supported.includes(request.algorithm)) {
      throw new Error("Local permutation importance supports nine seeded synthetic classification datasets with 13 bounded shared classifiers; Gaussian Process and MLP remain excluded by the fit budget.");
    }
    const keys = LOCAL_CLASSIFIER_PARAMETER_KEYS[request.algorithm];
    if (!request.hyperparameters || Object.getPrototypeOf(request.hyperparameters) !== Object.prototype
      || Object.keys(request.hyperparameters).some((key) => !keys.includes(key))) {
      throw new Error("Local permutation importance received unsupported hyperparameters.");
    }
    if (!Number.isInteger(request.n_samples) || request.n_samples < Math.max(12, classCount * 4) || request.n_samples > MAX_SAMPLES) {
      throw new Error(`Choose between 12 and ${MAX_SAMPLES} samples for local permutation importance.`);
    }
    if (!Number.isFinite(request.noise) || request.noise < 0 || request.noise > 5) throw new Error("Noise must be between 0 and 5.");
    if (!["accuracy", "balanced_accuracy", "f1_macro"].includes(request.scoring)) throw new Error("Choose accuracy, balanced accuracy or macro F1 scoring.");
    if (!Number.isInteger(request.n_repeats) || request.n_repeats < 2 || request.n_repeats > 5) throw new Error("Local permutation importance supports 2 to 5 repeats.");
    if (request.random_state !== 42) throw new Error("The local permutation pilot uses the reviewed seed 42.");
    if (request.algorithm === "knn") {
      const n = request.hyperparameters.n_neighbors ?? 5;
      if (!Number.isInteger(n) || n < 1 || n > 30 || n >= Math.floor(request.n_samples * 0.75)) throw new Error("KNN neighbors must be lower than the training rows in the stratified 75/25 split.");
    }
    if (request.algorithm === "decision-tree") {
      const depth = request.hyperparameters.max_depth ?? 5;
      if (!Number.isInteger(depth) || depth < 1 || depth > 20) throw new Error("Tree depth must be an integer from 1 to 20.");
    }
    if (request.algorithm === "random-forest") {
      const trees = request.hyperparameters.n_estimators ?? 100;
      if (!Number.isInteger(trees) || trees < 1 || trees > 100) throw new Error("Random Forest tree count must be an integer from 1 to 100.");
    }
    if (request.algorithm === "logistic-regression") {
      const c = request.hyperparameters.C ?? 1;
      if (!Number.isFinite(c) || c <= 0 || c > 10000) throw new Error("Logistic-regression C must be a finite value between 0 and 10,000.");
    }
    if (request.algorithm === "gaussian-nb") {
      const v = request.hyperparameters.var_smoothing ?? 1e-9;
      if (!Number.isFinite(v) || v < 0 || v > 1) throw new Error("Gaussian Naive Bayes var_smoothing must be between 0 and 1.");
    }
    validateSyntheticDiagnosticClassifier(request);
    return { ...request, operation, dataset_name: request.dataset_name };
  }
  if (operation === "calibration") {
    const supported = LOCAL_AUTOPSY_CLASSIFIERS;
    const classCount = Object.hasOwn(LOCAL_SYNTHETIC_CLASS_COUNTS, request.dataset_name)
      ? LOCAL_SYNTHETIC_CLASS_COUNTS[request.dataset_name]
      : null;
    if (classCount !== 2 || !supported.includes(request.algorithm)) {
      throw new Error("Local calibration diagnostics support 13 bounded shared classifiers on the seven seeded binary synthetic datasets; Gaussian Process and MLP remain excluded by the fit budget.");
    }
    const keys = LOCAL_CLASSIFIER_PARAMETER_KEYS[request.algorithm];
    if (!request.hyperparameters || Object.getPrototypeOf(request.hyperparameters) !== Object.prototype
      || Object.keys(request.hyperparameters).some((key) => !keys.includes(key))) {
      throw new Error("Local calibration diagnostics received unsupported hyperparameters.");
    }
    if (!Number.isInteger(request.n_samples) || request.n_samples < 12 || request.n_samples > MAX_SAMPLES) {
      throw new Error(`Choose between 12 and ${MAX_SAMPLES} samples for local calibration diagnostics.`);
    }
    if (!Number.isFinite(request.noise) || request.noise < 0 || request.noise > 5) throw new Error("Noise must be between 0 and 5.");
    if (!Number.isInteger(request.n_bins) || request.n_bins < 2 || request.n_bins > 20) throw new Error("Choose between 2 and 20 reliability bins.");
    if (request.random_state !== 42) throw new Error("The local calibration pilot uses the reviewed seed 42.");
    if (request.algorithm === "knn") {
      const n = request.hyperparameters.n_neighbors ?? 5;
      if (!Number.isInteger(n) || n < 1 || n > 30 || n >= Math.floor(request.n_samples * 0.75)) throw new Error("KNN neighbors must be lower than the training rows in the stratified 75/25 split.");
    }
    if (request.algorithm === "decision-tree") {
      const depth = request.hyperparameters.max_depth ?? 5;
      if (!Number.isInteger(depth) || depth < 1 || depth > 20) throw new Error("Tree depth must be an integer from 1 to 20.");
    }
    if (request.algorithm === "random-forest") {
      const trees = request.hyperparameters.n_estimators ?? 100;
      if (!Number.isInteger(trees) || trees < 1 || trees > 100) throw new Error("Random Forest tree count must be an integer from 1 to 100.");
    }
    if (request.algorithm === "logistic-regression") {
      const c = request.hyperparameters.C ?? 1;
      if (!Number.isFinite(c) || c <= 0 || c > 10000) throw new Error("Logistic-regression C must be a finite value between 0 and 10,000.");
    }
    if (request.algorithm === "gaussian-nb") {
      const v = request.hyperparameters.var_smoothing ?? 1e-9;
      if (!Number.isFinite(v) || v < 0 || v > 1) throw new Error("Gaussian Naive Bayes var_smoothing must be between 0 and 1.");
    }
    validateSyntheticDiagnosticClassifier(request);
    return { ...request, operation, dataset_name: request.dataset_name };
  }
  if (operation === "fairness") {
    const supported = LOCAL_AUTOPSY_CLASSIFIERS;
    const classCount = Object.hasOwn(LOCAL_SYNTHETIC_CLASS_COUNTS, request.dataset_name)
      ? LOCAL_SYNTHETIC_CLASS_COUNTS[request.dataset_name]
      : null;
    if (classCount !== 2 || !supported.includes(request.algorithm)) {
      throw new Error("Local subgroup diagnostics support 13 bounded shared classifiers on the seven seeded binary synthetic datasets; Gaussian Process and MLP remain excluded by the fit budget.");
    }
    const keys = LOCAL_CLASSIFIER_PARAMETER_KEYS[request.algorithm];
    if (!request.hyperparameters || Object.getPrototypeOf(request.hyperparameters) !== Object.prototype
      || Object.keys(request.hyperparameters).some((key) => !keys.includes(key))) {
      throw new Error("Local subgroup diagnostics received unsupported hyperparameters.");
    }
    if (!Number.isInteger(request.n_samples) || request.n_samples < 40 || request.n_samples > MAX_SAMPLES) {
      throw new Error(`Choose between 40 and ${MAX_SAMPLES} samples for subgroup diagnostics.`);
    }
    if (!Number.isFinite(request.noise) || request.noise < 0 || request.noise > 5) throw new Error("Noise must be between 0 and 5.");
    if (!["feature-1", "feature-2"].includes(request.group_feature)) throw new Error("Choose Feature 1 or Feature 2 as the exploratory slice definition.");
    if (!Number.isFinite(request.group_quantile) || request.group_quantile < 0.25 || request.group_quantile > 0.75) throw new Error("Group cutoff quantile must be between 0.25 and 0.75.");
    if (request.random_state !== 42) throw new Error("The local subgroup pilot uses the reviewed seed 42.");
    if (request.algorithm === "knn") {
      const n = request.hyperparameters.n_neighbors ?? 5;
      if (!Number.isInteger(n) || n < 1 || n > 30 || n >= Math.floor(request.n_samples * 0.75)) throw new Error("KNN neighbors must be lower than the training rows in the stratified 75/25 split.");
    }
    if (request.algorithm === "decision-tree") {
      const depth = request.hyperparameters.max_depth ?? 5;
      if (!Number.isInteger(depth) || depth < 1 || depth > 20) throw new Error("Tree depth must be an integer from 1 to 20.");
    }
    if (request.algorithm === "random-forest") {
      const trees = request.hyperparameters.n_estimators ?? 100;
      if (!Number.isInteger(trees) || trees < 1 || trees > 100) throw new Error("Random Forest tree count must be an integer from 1 to 100.");
    }
    if (request.algorithm === "logistic-regression") {
      const c = request.hyperparameters.C ?? 1;
      if (!Number.isFinite(c) || c <= 0 || c > 10000) throw new Error("Logistic-regression C must be a finite value between 0 and 10,000.");
    }
    if (request.algorithm === "gaussian-nb") {
      const v = request.hyperparameters.var_smoothing ?? 1e-9;
      if (!Number.isFinite(v) || v < 0 || v > 1) throw new Error("Gaussian Naive Bayes var_smoothing must be between 0 and 1.");
    }
    validateSyntheticDiagnosticClassifier(request);
    return { ...request, operation, dataset_name: request.dataset_name };
  }
  if (operation === "robustness") {
    const supported = LOCAL_AUTOPSY_CLASSIFIERS;
    const classCount = Object.hasOwn(LOCAL_SYNTHETIC_CLASS_COUNTS, request.dataset_name)
      ? LOCAL_SYNTHETIC_CLASS_COUNTS[request.dataset_name]
      : null;
    if (classCount !== 2 || !supported.includes(request.algorithm)) {
      throw new Error("Local robustness diagnostics support 13 bounded shared classifiers on the seven seeded binary synthetic datasets; Gaussian Process and MLP remain excluded by the fit budget.");
    }
    const keys = LOCAL_CLASSIFIER_PARAMETER_KEYS[request.algorithm];
    if (!request.hyperparameters || Object.getPrototypeOf(request.hyperparameters) !== Object.prototype
      || Object.keys(request.hyperparameters).some((key) => !keys.includes(key))) {
      throw new Error("Local robustness diagnostics received unsupported hyperparameters.");
    }
    if (!Number.isInteger(request.n_samples) || request.n_samples < 40 || request.n_samples > MAX_SAMPLES) {
      throw new Error(`Choose between 40 and ${MAX_SAMPLES} samples for local robustness diagnostics.`);
    }
    if (!Number.isFinite(request.noise) || request.noise < 0 || request.noise > 5) throw new Error("Noise must be between 0 and 5.");
    if (!["covariate", "label"].includes(request.shift_kind)) throw new Error("Choose covariate or label shift.");
    if (!["feature-1", "feature-2"].includes(request.shift_feature)) throw new Error("Choose Feature 1 or Feature 2 for the controlled perturbation.");
    if (!Number.isFinite(request.shift_value) || request.shift_value < -5 || request.shift_value > 5) throw new Error("Feature perturbation must be between -5 and 5.");
    if (!Number.isFinite(request.positive_prevalence) || request.positive_prevalence < 0.1 || request.positive_prevalence > 0.9) throw new Error("Positive prevalence must be between 0.1 and 0.9.");
    if (request.random_state !== 42) throw new Error("The local robustness pilot uses the reviewed seed 42.");
    if (request.algorithm === "knn") {
      const n = request.hyperparameters.n_neighbors ?? 5;
      if (!Number.isInteger(n) || n < 1 || n > 30 || n >= Math.floor(request.n_samples * 0.75)) throw new Error("KNN neighbors must be lower than the training rows in the stratified 75/25 split.");
    }
    if (request.algorithm === "decision-tree") {
      const depth = request.hyperparameters.max_depth ?? 5;
      if (!Number.isInteger(depth) || depth < 1 || depth > 20) throw new Error("Tree depth must be an integer from 1 to 20.");
    }
    if (request.algorithm === "random-forest") {
      const trees = request.hyperparameters.n_estimators ?? 100;
      if (!Number.isInteger(trees) || trees < 1 || trees > 100) throw new Error("Random Forest tree count must be an integer from 1 to 100.");
    }
    if (request.algorithm === "logistic-regression") {
      const c = request.hyperparameters.C ?? 1;
      if (!Number.isFinite(c) || c <= 0 || c > 10000) throw new Error("Logistic-regression C must be a finite value between 0 and 10,000.");
    }
    if (request.algorithm === "gaussian-nb") {
      const v = request.hyperparameters.var_smoothing ?? 1e-9;
      if (!Number.isFinite(v) || v < 0 || v > 1) throw new Error("Gaussian Naive Bayes var_smoothing must be between 0 and 1.");
    }
    validateSyntheticDiagnosticClassifier(request);
    return { ...request, operation, dataset_name: request.dataset_name };
  }
  if (operation === "pipeline") {
    if (!["signal", "null"].includes(request.dataset_kind)) throw new Error("Choose the signal or null-signal teaching dataset.");
    if (!Number.isInteger(request.n_samples) || request.n_samples < 120 || request.n_samples > MAX_SAMPLES) {
      throw new Error(`Choose between 120 and ${MAX_SAMPLES} rows for the pipeline lesson.`);
    }
    if (!Number.isInteger(request.n_features) || request.n_features < 8 || request.n_features > 64) {
      throw new Error("Choose between 8 and 64 numeric input features.");
    }
    if (!["standard", "robust", "minmax"].includes(request.scaler)) throw new Error("Choose StandardScaler, RobustScaler, or MinMaxScaler.");
    if (!Number.isInteger(request.select_features) || request.select_features < 1 || request.select_features > request.n_features + 4) {
      throw new Error("Selected feature count must be between 1 and the maximum encoded width.");
    }
    if (!Number.isInteger(request.pca_components) || request.pca_components < 0 || request.pca_components > request.select_features) {
      throw new Error("PCA components must be zero (off) or no greater than the selected feature count.");
    }
    if (!["logistic-regression", "decision-tree", "random-forest"].includes(request.classifier)) {
      throw new Error("Choose Logistic Regression, Decision Tree, or Random Forest.");
    }
    const allowed = request.classifier === "logistic-regression" ? ["C"]
      : request.classifier === "decision-tree" ? ["max_depth"] : ["n_estimators"];
    if (!request.hyperparameters || Object.getPrototypeOf(request.hyperparameters) !== Object.prototype
      || Object.keys(request.hyperparameters).some((key) => !allowed.includes(key))) {
      throw new Error("Pipeline classifier parameters contain unsupported fields.");
    }
    if (request.classifier === "logistic-regression") {
      const c = request.hyperparameters.C ?? 1;
      if (!Number.isFinite(c) || c <= 0 || c > 1000) throw new Error("Logistic Regression C must be finite and between 0 and 1,000.");
    } else if (request.classifier === "decision-tree") {
      const depth = request.hyperparameters.max_depth ?? 5;
      if (!Number.isInteger(depth) || depth < 1 || depth > 20) throw new Error("Tree depth must be an integer from 1 to 20.");
    } else {
      const trees = request.hyperparameters.n_estimators ?? 100;
      if (!Number.isInteger(trees) || trees < 1 || trees > 100) throw new Error("Random Forest trees must be an integer from 1 to 100.");
    }
    if (typeof request.leakage !== "boolean") throw new Error("Leakage mode must be an explicit boolean.");
    if (request.random_state !== 42) throw new Error("The reviewed pipeline lesson uses seed 42.");
    return { ...request, operation, hyperparameters: { ...request.hyperparameters } };
  }
  if (["regression", "regression-metrics", "regression-learning-curve", "regression-cross-validation"].includes(operation)) {
    if (!["sine", "diabetes", "diabetes-full"].includes(request.dataset_name) || !["linear-regression", "ridge", "lasso", "elastic-net", "svr-linear", "svr-rbf", "svr-poly", "decision-tree-regressor", "knn-regressor", "random-forest-regressor", "gradient-boosting-regressor", "gaussian-process-regressor", "mlp-regressor"].includes(request.algorithm)) {
      throw new Error("The local regression preview supports the bounded sine and bundled sklearn Diabetes datasets with the shared regression estimators.");
    }
    const treeEnsemble = ["random-forest-regressor", "gradient-boosting-regressor"].includes(request.algorithm);
    const gaussianProcess = request.algorithm === "gaussian-process-regressor";
    const mlpRegressor = request.algorithm === "mlp-regressor";
    const allowedHyperparameters = ["ridge", "lasso", "gaussian-process-regressor"].includes(request.algorithm) ? ["alpha"] : request.algorithm === "elastic-net" ? ["alpha", "l1_ratio"] : request.algorithm === "svr-poly" ? ["C", "degree"] : ["svr-linear", "svr-rbf"].includes(request.algorithm) ? ["C"] : request.algorithm === "decision-tree-regressor" ? ["max_depth"] : request.algorithm === "knn-regressor" ? ["n_neighbors"] : treeEnsemble ? ["n_estimators"] : mlpRegressor ? ["hidden_layer_sizes"] : [];
    if (!request.hyperparameters || Object.getPrototypeOf(request.hyperparameters) !== Object.prototype || Object.keys(request.hyperparameters).some((key) => !allowedHyperparameters.includes(key))) {
      throw new Error(request.algorithm === "ridge" ? "The local Ridge preview accepts only alpha." : request.algorithm === "lasso" ? "The local Lasso preview accepts only alpha." : gaussianProcess ? "Gaussian Process Regressor accepts only alpha." : request.algorithm === "elastic-net" ? "The local ElasticNet preview accepts only alpha and l1_ratio." : request.algorithm === "svr-poly" ? "The local polynomial SVR preview accepts only C and degree." : ["svr-linear", "svr-rbf"].includes(request.algorithm) ? "The local SVR preview accepts only C." : request.algorithm === "decision-tree-regressor" ? "The local Decision Tree Regressor preview accepts only max_depth." : request.algorithm === "knn-regressor" ? "The local KNN Regressor preview accepts only n_neighbors." : treeEnsemble ? "The local tree ensemble preview accepts only n_estimators." : mlpRegressor ? "MLP Regressor accepts only hidden_layer_sizes." : "The local linear-regression preview does not accept hyperparameters.");
    }
    const alpha = request.hyperparameters.alpha ?? 1;
    if (request.algorithm === "ridge" && (!Number.isFinite(alpha) || alpha <= 0 || alpha > 100)) throw new Error("Ridge alpha must be finite and greater than 0 and at most 100.");
    if (gaussianProcess && (!Number.isFinite(alpha) || alpha < 0.0001 || alpha > 1)) throw new Error("Gaussian Process alpha must be between 0.0001 and 1.");
    if (["lasso", "elastic-net"].includes(request.algorithm) && (!Number.isFinite(alpha) || alpha < 0.01 || alpha > 100)) throw new Error(`${request.algorithm} alpha must be finite and between 0.01 and 100.`);
    const l1Ratio = request.hyperparameters.l1_ratio ?? 0.5;
    if (request.algorithm === "elastic-net" && (!Number.isFinite(l1Ratio) || l1Ratio < 0 || l1Ratio > 1)) throw new Error("ElasticNet l1_ratio must be finite and between 0 and 1.");
    const c = request.hyperparameters.C ?? 1;
    if (["svr-linear", "svr-rbf", "svr-poly"].includes(request.algorithm) && (!Number.isFinite(c) || c < 0.01 || c > 100)) throw new Error("SVR C must be finite and between 0.01 and 100.");
    const degree = request.hyperparameters.degree ?? 3;
    if (request.algorithm === "svr-poly" && (!Number.isInteger(degree) || degree < 2 || degree > 5)) throw new Error("Polynomial SVR degree must be an integer from 2 to 5.");
    const maxDepth = request.hyperparameters.max_depth ?? 5;
    if (request.algorithm === "decision-tree-regressor" && (!Number.isInteger(maxDepth) || maxDepth < 1 || maxDepth > 20)) throw new Error("Decision Tree Regressor max_depth must be an integer from 1 to 20.");
    if (!Number.isInteger(request.n_samples) || request.n_samples < 10 || request.n_samples > MAX_SAMPLES) {
      throw new Error(`Choose between 10 and ${MAX_SAMPLES} samples for this local pilot.`);
    }
    if (request.dataset_name !== "sine" && request.n_samples > 442) throw new Error("The bundled Diabetes datasets contain 442 rows; choose between 10 and 442 samples.");
    if (request.dataset_name !== "sine" && request.noise !== 0) throw new Error("Noise applies only to sine regression; bundled Diabetes observations are unchanged.");
    const neighbors = request.hyperparameters.n_neighbors ?? 5;
    if (request.algorithm === "knn-regressor" && (!Number.isInteger(neighbors) || neighbors < 1 || neighbors > Math.min(30, request.n_samples))) {
      throw new Error(`KNN Regressor n_neighbors must be an integer from 1 to the smaller of 30 or ${request.n_samples} training samples.`);
    }
    const nEstimators = request.hyperparameters.n_estimators ?? 100;
    const hiddenLayerSizes = request.hyperparameters.hidden_layer_sizes ?? 100;
    const hyperparameters = ["ridge", "lasso", "gaussian-process-regressor"].includes(request.algorithm) ? { alpha } : request.algorithm === "elastic-net" ? { alpha, l1_ratio: l1Ratio } : request.algorithm === "svr-linear" || request.algorithm === "svr-rbf" ? { C: c } : request.algorithm === "svr-poly" ? { C: c, degree } : request.algorithm === "decision-tree-regressor" ? { max_depth: maxDepth } : request.algorithm === "knn-regressor" ? { n_neighbors: neighbors } : treeEnsemble ? { n_estimators: nEstimators } : mlpRegressor ? { hidden_layer_sizes: hiddenLayerSizes } : {};
    if (treeEnsemble && (!Number.isInteger(nEstimators) || nEstimators < 1 || nEstimators > 100)) {
      throw new Error("Tree ensemble n_estimators must be an integer from 1 to 100 in the local pilot.");
    }
    if (operation === "regression" && (!Number.isInteger(request.resolution) || request.resolution < 10 || request.resolution > MAX_RESOLUTION)) {
      throw new Error(`Choose a grid resolution between 10 and ${MAX_RESOLUTION}.`);
    }
    if (gaussianProcess && (request.n_samples > 200 || request.resolution > 60 || request.n_samples ** 3 + request.resolution ** 2 * request.n_samples ** 2 > MAX_GAUSSIAN_PROCESS_WORK)) {
      throw new Error("Gaussian Process exceeds its local cubic-fit and posterior-grid budget; reduce samples or grid resolution (maximum 200 samples and 60 grid points).");
    }
    if (mlpRegressor && (!Number.isInteger(hiddenLayerSizes) || hiddenLayerSizes < 1 || hiddenLayerSizes > 100)) throw new Error("MLP Regressor hidden_layer_sizes must be an integer from 1 to 100 in the local pilot.");
    if (mlpRegressor && (request.n_samples > 250 || request.resolution > 60 || 3 * (request.n_samples * hiddenLayerSizes * 500 + request.resolution ** 2 * hiddenLayerSizes) > 30_000_000)) {
      throw new Error("MLP Regressor exceeds its local training and prediction-work budget; reduce samples, hidden units, or grid resolution.");
    }
    if (!Number.isFinite(request.noise) || request.noise < 0 || request.noise > 5) {
      throw new Error("Noise must be between 0 and 5.");
    }
    if (["regression-metrics", "regression-learning-curve", "regression-cross-validation"].includes(operation)) {
      const folds = operation === "regression-cross-validation" ? (request.n_folds ?? 5) : 5;
      if (!Number.isInteger(folds) || folds < 3 || folds > 10 || folds > request.n_samples) throw new Error("Local regression cross-validation supports 3 to 10 folds, no greater than the row count.");
      if (operation === "regression-cross-validation" && request.n_samples > 442) throw new Error("Local regression cross-validation is limited to 442 rows.");
      if (operation === "regression-learning-curve" && request.n_samples > 300) throw new Error("Local regression learning curves are limited to 300 rows because they fit up to 50 estimators.");
      if (request.algorithm.startsWith("svr-") && request.n_samples > (operation === "regression-learning-curve" ? 200 : 400)) {
        throw new Error(operation === "regression-metrics"
          ? "Local SVR regression metrics are limited to 400 rows across five folds."
          : "Local SVR evaluation is limited to 200 learning-curve rows or 400 cross-validation rows.");
      }
      if (request.algorithm === "knn-regressor" && neighbors > Math.floor(request.n_samples * (folds - 1) / folds)) {
        throw new Error(`KNN Regressor neighbors cannot exceed the smallest ${operation === "regression-metrics" ? "five-fold" : `${folds}-fold`} training split.`);
      }
      if (request.algorithm === "knn-regressor" && request.n_samples * request.n_samples * 2 > MAX_KNN_DISTANCE_FEATURE_OPS) {
        throw new Error("KNN regression metrics exceed the local five-fold distance budget.");
      }
      if (gaussianProcess && (operation === "regression-learning-curve"
        || (operation === "regression-cross-validation" && (request.n_samples > 100 || request.n_samples ** 3 * folds > 12_000_000))
        || (operation === "regression-metrics" && (request.n_samples > 200 || request.n_samples ** 3 * 0.52 > MAX_GAUSSIAN_PROCESS_WORK)))) {
        throw new Error(operation === "regression-cross-validation"
          ? "Gaussian Process supports only up to 100 rows in local cross-validation because of its cubic-fit budget."
          : operation === "regression-learning-curve"
            ? "Gaussian Process learning curves exceed the local repeated cubic-fit budget."
            : "Gaussian Process metrics exceed the local five-fold cubic-fit budget; reduce samples (maximum 200).");
      }
      if (mlpRegressor && ((operation === "regression-learning-curve")
        || (operation === "regression-cross-validation" && (request.n_samples > 150 || folds * 3 * request.n_samples * hiddenLayerSizes * 500 > 30_000_000))
        || (operation === "regression-metrics" && (request.n_samples > 250 || 5 * 3 * request.n_samples * hiddenLayerSizes * 500 > 30_000_000)))) {
        throw new Error(operation === "regression-metrics"
          ? "MLP Regressor metrics exceed the local five-fold training-work budget; reduce samples or hidden units."
          : "MLP Regressor supports only bounded cross-validation up to 150 rows; repeated learning curves are excluded by the iterative training budget.");
      }
      if (treeEnsemble && request.n_samples * nEstimators * folds * (operation === "regression-learning-curve" ? 5 : 1) > 5_000_000) {
        throw new Error("Tree ensemble evaluation exceeds the local repeated-fit budget; reduce rows or estimator count.");
      }
      const normalized = { ...request, operation, hyperparameters };
      if (operation === "regression-cross-validation") normalized.n_folds = folds;
      return normalized;
    }
    if (["svr-linear", "svr-rbf", "svr-poly"].includes(request.algorithm) && request.n_samples * request.resolution * request.resolution * 2 > MAX_SVR_PREDICTION_FEATURE_OPS) {
      throw new Error("SVR preview exceeds the local prediction-work budget; reduce samples or grid resolution.");
    }
    if (request.algorithm === "knn-regressor" && request.n_samples * request.resolution * request.resolution * 2 > MAX_KNN_DISTANCE_FEATURE_OPS) {
      throw new Error("KNN Regressor prediction work exceeds the local budget; reduce samples or grid resolution.");
    }
    if (treeEnsemble && request.n_samples * request.resolution * request.resolution * nEstimators > MAX_TREE_REGRESSION_WORK) {
      throw new Error("Tree ensemble regression exceeds the local prediction-work budget; reduce samples, tree count, or grid resolution.");
    }
    return { ...request, operation, hyperparameters };
  }
  if (operation === "clustering") {
    const algorithms = ["kmeans", "dbscan", "agglomerative", "gmm", "spectral"];
    const datasets = ["blobs", "blobs-3class", "blobs-4class", "moons", "circles", "spirals", "xor", "linearly-separable", "checkerboard", "iris", "wine", "breast-cancer"];
    if (!datasets.includes(request.dataset_name) || !algorithms.includes(request.algorithm)) {
      throw new Error("Local clustering supports the 12 reviewed built-in datasets with K-Means, DBSCAN, Agglomerative, Gaussian Mixture or Spectral clustering.");
    }
    if (!Number.isInteger(request.n_samples) || request.n_samples < 10 || request.n_samples > (request.algorithm === "kmeans" ? MAX_SAMPLES : 500)
      || !Number.isInteger(request.resolution) || request.resolution < 10 || request.resolution > MAX_RESOLUTION
      || !Number.isFinite(request.noise) || request.noise < 0 || request.noise > 5) {
      throw new Error("Clustering inputs exceed the reviewed local sample, grid or noise limits.");
    }
    if (!request.hyperparameters || Object.getPrototypeOf(request.hyperparameters) !== Object.prototype) throw new Error("Clustering parameters must be a plain object.");
    const allowed = request.algorithm === "dbscan" ? ["eps", "min_samples"] : ["n_clusters"];
    if (Object.keys(request.hyperparameters).some((key) => !allowed.includes(key))) throw new Error("The clustering request contains an unsupported parameter.");
    if (request.algorithm === "dbscan") {
      const eps = request.hyperparameters.eps ?? 0.5;
      const minSamples = request.hyperparameters.min_samples ?? 5;
      if (!Number.isFinite(eps) || eps < 0.1 || eps > 5 || !Number.isInteger(minSamples) || minSamples < 1 || minSamples > 20) throw new Error("DBSCAN eps must be 0.1–5 and min_samples must be an integer from 1 to 20.");
      if (request.n_samples * request.resolution * request.resolution > 2_000_000) throw new Error("DBSCAN grid assignment exceeds its local prediction budget; reduce rows or grid resolution.");
      return { ...request, operation, hyperparameters: { eps, min_samples: minSamples } };
    }
    const clusters = request.hyperparameters.n_clusters ?? 3;
    if (!Number.isInteger(clusters) || clusters < 2 || clusters > 10 || clusters >= request.n_samples) throw new Error("Clustering requires 2–10 clusters, fewer than the sample count.");
    if (request.algorithm === "spectral" && request.n_samples > 250) throw new Error("Spectral clustering is limited to 250 rows to bound pairwise affinity work.");
    return { ...request, operation, hyperparameters: { n_clusters: clusters } };
  }
  if (operation === "clustering-elbow") {
    const datasets = ["blobs", "blobs-3class", "blobs-4class", "moons", "circles", "spirals", "xor", "linearly-separable", "checkerboard", "iris", "wine", "breast-cancer"];
    if (request.algorithm !== "kmeans" || !datasets.includes(request.dataset_name)) {
      throw new Error("Local Elbow supports the existing built-in datasets with deterministic K-Means.");
    }
    if (!Number.isInteger(request.n_samples) || request.n_samples < 20 || request.n_samples > 500
      || !Number.isFinite(request.noise) || request.noise < 0 || request.noise > 5
      || !Number.isInteger(request.k_min) || request.k_min < 2 || !Number.isInteger(request.k_max)
      || request.k_max < request.k_min || request.k_max > 15 || request.k_max >= request.n_samples) {
      throw new Error("Local Elbow needs 20–500 rows and a nonempty cluster-count range from 2 to 15, below the row count.");
    }
    if (!request.hyperparameters || Object.getPrototypeOf(request.hyperparameters) !== Object.prototype || Object.keys(request.hyperparameters).length !== 0) {
      throw new Error("Local Elbow does not accept clustering hyperparameters; each K-Means fit uses the fixed seed and ten initializations.");
    }
    const fitCount = request.k_max - request.k_min + 1;
    const summedClusters = fitCount * (request.k_min + request.k_max) / 2;
    const worstCaseFitOperations = request.n_samples * 2 * 300 * 10 * summedClusters;
    if (worstCaseFitOperations > 150_000_000) {
      throw new Error("The local Elbow K-Means fit budget is exceeded; reduce rows or the cluster-count range.");
    }
    return { ...request, operation, hyperparameters: {} };
  }
  if (operation === "decision-path") {
    const datasets = ["blobs", "blobs-3class", "blobs-4class", "moons", "circles", "spirals", "xor", "linearly-separable", "checkerboard"];
    const classCount = LOCAL_SYNTHETIC_CLASS_COUNTS[request.dataset_name];
    if (!datasets.includes(request.dataset_name) || !LOCAL_CLASSIFIER_PARAMETER_KEYS[request.algorithm]) {
      throw new Error("Local decision paths support the reviewed seeded synthetic datasets and classifier registry.");
    }
    if (!Number.isInteger(request.n_samples) || request.n_samples < Math.max(10, classCount * 4) || request.n_samples > 1000
      || !Number.isFinite(request.noise) || request.noise < 0 || request.noise > 5
      || !Array.isArray(request.point) || Object.getPrototypeOf(request.point) !== Array.prototype
      || request.point.length !== 2 || Object.keys(request.point).length !== 2
      || !Object.keys(request.point).every((key, index) => key === String(index))
      || !request.point.every((value) => typeof value === "number" && Number.isFinite(value) && Math.abs(value) <= 1000)) {
      throw new Error("Decision paths need 10–1,000 seeded rows and two finite query coordinates in [−1,000, 1,000].");
    }
    if (!request.hyperparameters || Object.getPrototypeOf(request.hyperparameters) !== Object.prototype
      || Object.keys(request.hyperparameters).some((key) => !LOCAL_CLASSIFIER_PARAMETER_KEYS[request.algorithm].includes(key))) {
      throw new Error("The classifier parameters do not match the reviewed decision-path model schema.");
    }
    validateUploadedClassifierBudget({ ...request, resolution: 1 }, classCount);
    return { ...request, operation, hyperparameters: { ...request.hyperparameters }, point: [...request.point] };
  }
  if (operation === "prediction-explanation") {
    const datasets = ["blobs", "blobs-3class", "blobs-4class", "moons", "circles", "spirals", "xor", "linearly-separable", "checkerboard"];
    const classCount = LOCAL_SYNTHETIC_CLASS_COUNTS[request.dataset_name];
    if (!datasets.includes(request.dataset_name) || !LOCAL_AUTOPSY_CLASSIFIERS.includes(request.algorithm)) {
      throw new Error("Local prediction explanations support the reviewed seeded datasets and 13 bounded classifiers; GP and MLP remain excluded.");
    }
    if (!Number.isInteger(request.n_samples) || request.n_samples < Math.max(10, classCount * 4) || request.n_samples > 1000
      || !Number.isFinite(request.noise) || request.noise < 0 || request.noise > 5
      || !Array.isArray(request.point) || Object.getPrototypeOf(request.point) !== Array.prototype
      || request.point.length !== 2 || Object.keys(request.point).length !== 2
      || !Object.keys(request.point).every((key, index) => key === String(index))
      || !request.point.every((value) => typeof value === "number" && Number.isFinite(value) && Math.abs(value) <= 1000)) {
      throw new Error("Local prediction explanations need 10–1,000 seeded rows and two finite query coordinates in [−1,000, 1,000].");
    }
    if (!request.hyperparameters || Object.getPrototypeOf(request.hyperparameters) !== Object.prototype
      || Object.keys(request.hyperparameters).some((key) => !LOCAL_CLASSIFIER_PARAMETER_KEYS[request.algorithm].includes(key))) {
      throw new Error("The classifier parameters do not match the reviewed local explanation schema.");
    }
    validateSyntheticDiagnosticClassifier(request);
    return { ...request, operation, hyperparameters: { ...request.hyperparameters }, point: [...request.point] };
  }
  if (operation !== "visualization") throw new Error("The local worker operation is not supported.");
  if (request.dataset_name !== "blobs" || !["logistic-regression", "gaussian-nb", "decision-tree", "knn", "random-forest", "kmeans"].includes(request.algorithm)) {
    throw new Error("The local pilot supports logistic regression, Gaussian Naive Bayes, decision trees, KNN, Random Forest, or K-Means with the built-in blobs dataset only.");
  }
  const allowedHyperparameters = request.algorithm === "logistic-regression" ? ["C"]
    : request.algorithm === "gaussian-nb" ? ["var_smoothing"]
      : request.algorithm === "decision-tree" ? ["max_depth"] : request.algorithm === "knn" ? ["n_neighbors"] : request.algorithm === "random-forest" ? ["n_estimators"] : ["n_clusters"];
  if (!request.hyperparameters || Object.getPrototypeOf(request.hyperparameters) !== Object.prototype || Object.keys(request.hyperparameters).some((key) => !allowedHyperparameters.includes(key))) {
    throw new Error(request.algorithm === "logistic-regression"
      ? "The local preview accepts only the logistic-regression C parameter."
      : request.algorithm === "gaussian-nb" ? "The local preview accepts only Gaussian Naive Bayes var_smoothing."
        : request.algorithm === "decision-tree" ? "The local preview accepts only the decision-tree max_depth parameter."
          : request.algorithm === "knn" ? "The local preview accepts only the KNN n_neighbors parameter."
              : request.algorithm === "random-forest" ? "The local preview accepts only the Random Forest n_estimators parameter."
                : "The local preview accepts only the K-Means n_clusters parameter.");
  }
  if (!Number.isInteger(request.n_samples) || request.n_samples < 10 || request.n_samples > MAX_SAMPLES) {
    throw new Error(`Choose between 10 and ${MAX_SAMPLES} samples for this local pilot.`);
  }
  if (!Number.isInteger(request.resolution) || request.resolution < 10 || request.resolution > MAX_RESOLUTION) {
    throw new Error(`Choose a grid resolution between 10 and ${MAX_RESOLUTION}.`);
  }
  if (request.algorithm === "knn" && request.n_samples * request.resolution * request.resolution * 2 > MAX_KNN_DISTANCE_FEATURE_OPS) {
    throw new Error("KNN preview exceeds the local distance-computation budget; reduce samples or grid resolution.");
  }
  if (!Number.isFinite(request.noise) || request.noise < 0 || request.noise > 5) {
    throw new Error("Noise must be between 0 and 5.");
  }
  let hyperparameters;
  if (request.algorithm === "logistic-regression") {
    const c = request.hyperparameters?.C ?? 1;
    if (!Number.isFinite(c) || c <= 0 || c > 10000) {
      throw new Error("Logistic-regression C must be a finite value between 0 and 10,000.");
    }
    hyperparameters = { C: c };
  } else if (request.algorithm === "gaussian-nb") {
    const varSmoothing = request.hyperparameters?.var_smoothing ?? 1e-9;
    if (!Number.isFinite(varSmoothing) || varSmoothing < 0 || varSmoothing > 1) {
      throw new Error("Gaussian Naive Bayes var_smoothing must be between 0 and 1.");
    }
    hyperparameters = { var_smoothing: varSmoothing };
  } else if (request.algorithm === "decision-tree") {
    const maxDepth = request.hyperparameters?.max_depth ?? 5;
    if (!Number.isInteger(maxDepth) || maxDepth < 1 || maxDepth > 20) {
      throw new Error("Decision-tree max_depth must be an integer between 1 and 20.");
    }
    hyperparameters = { max_depth: maxDepth };
  } else if (request.algorithm === "knn") {
    const nNeighbors = request.hyperparameters?.n_neighbors ?? 5;
    if (!Number.isInteger(nNeighbors) || nNeighbors < 1 || nNeighbors > 30 || nNeighbors >= request.n_samples) {
      throw new Error("KNN neighbor count must be an integer from 1 to 30 and lower than the sample count.");
    }
    hyperparameters = { n_neighbors: nNeighbors };
  } else if (request.algorithm === "random-forest") {
    const nEstimators = request.hyperparameters?.n_estimators ?? 100;
    if (!Number.isInteger(nEstimators) || nEstimators < 1 || nEstimators > 100) {
      throw new Error("Random Forest tree count must be an integer between 1 and 100 for this local preview.");
    }
    if (nEstimators * request.resolution * request.resolution > 1_500_000) {
      throw new Error("Random Forest preview exceeds the local prediction budget; reduce tree count or grid resolution.");
    }
    hyperparameters = { n_estimators: nEstimators };
  } else {
    const nClusters = request.hyperparameters?.n_clusters ?? 3;
    if (!Number.isInteger(nClusters) || nClusters < 2 || nClusters > 10 || nClusters >= request.n_samples) {
      throw new Error("K-Means cluster count must be an integer from 2 to 10 and lower than the sample count.");
    }
    hyperparameters = { n_clusters: nClusters };
  }
  return {
    algorithm: request.algorithm,
    dataset_name: "blobs",
    hyperparameters,
    noise: request.noise,
    n_samples: request.n_samples,
    resolution: request.resolution,
  };
}

async function readBoundedResponse(response, limit) {
  const declaredLength = Number(response.headers.get("content-length"));
  if (Number.isFinite(declaredLength) && declaredLength > limit) {
    throw new Error("The local scientific package exceeded its size limit.");
  }
  if (!response.body) {
    const bytes = new Uint8Array(await response.arrayBuffer());
    if (bytes.byteLength > limit) throw new Error("The local scientific package exceeded its size limit.");
    return bytes;
  }
  const reader = response.body.getReader();
  const chunks = [];
  let size = 0;
  while (true) {
    const { value, done } = await reader.read();
    if (done) break;
    size += value.byteLength;
    if (size > limit) {
      await reader.cancel();
      throw new Error("The local scientific package exceeded its size limit.");
    }
    chunks.push(value);
  }
  const bytes = new Uint8Array(size);
  let offset = 0;
  for (const chunk of chunks) {
    bytes.set(chunk, offset);
    offset += chunk.byteLength;
  }
  return bytes;
}

async function getRuntime(requestId) {
  if (!runtimePromise) {
    runtimePromise = (async () => {
      sendProgress(requestId, "Loading pinned Pyodide runtime assets from the versioned local cache…");
      let pyodide;
      try {
        importScripts(`${INDEX_URL}pyodide.js`);
        pyodide = await self.loadPyodide({ indexURL: INDEX_URL });
      } catch {
        sendProgress(requestId, "Local runtime assets are unavailable; trying the pinned upstream assets…");
        importScripts(`${UPSTREAM_INDEX_URL}pyodide.js`);
        pyodide = await self.loadPyodide({ indexURL: UPSTREAM_INDEX_URL });
      }

      sendProgress(requestId, "Verifying and loading Confluence’s local scientific package…");
      const wheelResponse = await fetch(CORE_WHEEL_URL, { credentials: "same-origin", cache: "force-cache" });
      if (!wheelResponse.ok) throw new Error("The local scientific package could not be loaded.");
      const wheelBytes = await readBoundedResponse(wheelResponse, 65536);
      const wheelDigest = Array.from(new Uint8Array(await self.crypto.subtle.digest("SHA-256", wheelBytes)))
        .map((byte) => byte.toString(16).padStart(2, "0")).join("");
      if (wheelDigest !== CORE_WHEEL_SHA256) throw new Error("The local scientific package checksum did not match the reviewed version.");
      pyodide.FS.writeFile("/confluence_ml_core.whl", wheelBytes);
      pyodide.globals.set("confluence_wheel_path", "/confluence_ml_core.whl");
      await pyodide.runPythonAsync(
        "import sys\nsys.path.insert(0, confluence_wheel_path)\n"
      );
      pyodide.globals.delete("confluence_wheel_path");
      return pyodide;
    })().catch((error) => {
      runtimePromise = undefined;
      throw error;
    });
  }
  return runtimePromise;
}

async function ensurePackages(pyodide, requestId, algorithm) {
  const required = ["kmeans", "clustering", "clustering-elbow", "decision-path", "prediction-explanation", "autopsy", "training-errors", "training-playground", "algorithm-race", "benchmark-suite", "hyperparameter-comparison", "dataset-generator-preview", "recommendations", "permutation", "calibration", "fairness", "robustness", "pipeline", "regression", "dim-reduction", "pca-explore"].includes(algorithm) ? ["scikit-learn"] : ["scikit-learn", "scikit-image"];
  const missing = required.filter((name) => !loadedPackages.has(name));
  if (!missing.length) return;
  sendProgress(requestId, `Loading required local packages: ${missing.join(", ")}…`);
  await pyodide.loadPackage(missing);
  for (const name of missing) loadedPackages.add(name);
}

async function run(requestId, rawRequest) {
  const request = validate(rawRequest);
  const pyodide = await getRuntime(requestId);
  await ensurePackages(pyodide, requestId, ["autopsy", "training-errors", "training-playground", "algorithm-race", "benchmark-suite", "hyperparameter-comparison", "dataset-generator-preview", "recommendations", "uploaded-autopsy", "permutation", "uploaded-permutation", "calibration", "uploaded-calibration", "fairness", "uploaded-fairness", "robustness", "uploaded-robustness", "pipeline", "uploaded-classification", "dim-reduction", "pca-explore", "clustering", "clustering-elbow", "decision-path", "prediction-explanation", "classification-metrics", "classification-learning-curve", "classification-cross-validation", "classification-coefficients"].includes(request.operation) ? (["uploaded-autopsy", "classification-metrics", "classification-learning-curve", "classification-coefficients"].includes(request.operation) ? "autopsy" : request.operation === "uploaded-permutation" ? "permutation" : request.operation === "uploaded-calibration" ? "calibration" : request.operation === "uploaded-fairness" ? "fairness" : request.operation === "uploaded-robustness" ? "robustness" : request.operation) : ["regression", "regression-metrics", "regression-learning-curve", "regression-cross-validation"].includes(request.operation) ? "regression" : request.algorithm);
  if (request.operation === "dataset-generator-preview") {
    sendProgress(requestId, `Generating ${request.n_samples} seeded ${request.generator} samples in the local worker…`);
    pyodide.globals.set("confluence_request_json", JSON.stringify(request));
    const resultJson = await pyodide.runPythonAsync(`
import json
import numpy as np
import sklearn
from confluence_ml.datasets.visualization import make_interactive_dataset

request = json.loads(confluence_request_json)
X, y = make_interactive_dataset(request["generator"], request["n_samples"], request["noise"], request["n_classes"])
json.dumps({
    "result": {"X": X.tolist(), "y": y.astype(int).tolist(), "generator": request["generator"], "n_samples": len(X), "n_classes": int(len(np.unique(y)))},
    "provenance": {
        "engine": "Pyodide Web Worker", "pyodide_version": "${PYODIDE_VERSION}",
        "python_version": __import__("sys").version.split()[0], "scikit_learn_version": sklearn.__version__,
        "numpy_version": np.__version__, "scikit_image_version": None, "seed": 42,
        "ml_core_sha256": "${CORE_WHEEL_SHA256}"
    }
})
`);
    pyodide.globals.delete("confluence_request_json");
    if (canceledRequests.has(requestId)) return;
    sendEvent(requestId, "result", JSON.parse(resultJson));
    return;
  }
  if (request.operation === "recommendations") {
    sendProgress(requestId, "Measuring the seeded dataset shape and applying transparent local baseline rules…");
    pyodide.globals.set("confluence_request_json", JSON.stringify(request));
    const resultJson = await pyodide.runPythonAsync(`
import json
import numpy as np
import sklearn
from confluence_ml.datasets.visualization import generate_builtin_dataset
from confluence_ml.algorithms.recommendations import recommend_algorithms

request = json.loads(confluence_request_json)
X, y = generate_builtin_dataset(request["dataset_name"], n_samples=request["n_samples"], noise=request["noise"])
class_counts = np.bincount(y.astype(int)).astype(int).tolist()
json.dumps({
    "result": {"recommendations": recommend_algorithms(request["dataset_name"], len(X), X.shape[1], class_counts)},
    "provenance": {
        "engine": "Pyodide Web Worker", "pyodide_version": "${PYODIDE_VERSION}",
        "python_version": __import__("sys").version.split()[0], "scikit_learn_version": sklearn.__version__,
        "numpy_version": np.__version__, "scikit_image_version": None, "seed": 42,
        "ml_core_sha256": "${CORE_WHEEL_SHA256}"
    }
})
`);
    pyodide.globals.delete("confluence_request_json");
    if (canceledRequests.has(requestId)) return;
    sendEvent(requestId, "result", JSON.parse(resultJson));
    return;
  }
  if (request.operation === "training-errors") {
    sendProgress(requestId, "Generating the seeded dataset and inspecting in-sample training mistakes locally…");
    pyodide.globals.set("confluence_request_json", JSON.stringify(request));
    const resultJson = await pyodide.runPythonAsync(`
import json
import numpy as np
import sklearn
from confluence_ml.datasets.visualization import generate_builtin_dataset
from confluence_ml.algorithms.training_errors import build_training_error_autopsy

request = json.loads(confluence_request_json)
X, y = generate_builtin_dataset(request["dataset_name"], n_samples=request["n_samples"], noise=request["noise"])
result = build_training_error_autopsy(
    request["algorithm"], X, y, ["Feature 1", "Feature 2"], request["hyperparameters"],
    max_cases=20, neighbor_count=3,
)
json.dumps({
    "result": result,
    "provenance": {
        "engine": "Pyodide Web Worker", "pyodide_version": "${PYODIDE_VERSION}",
        "python_version": __import__("sys").version.split()[0],
        "scikit_learn_version": sklearn.__version__, "numpy_version": np.__version__,
        "seed": 42, "ml_core_sha256": "${CORE_WHEEL_SHA256}"
    }
})
`);
    pyodide.globals.delete("confluence_request_json");
    if (canceledRequests.has(requestId)) return;
    sendEvent(requestId, "result", JSON.parse(resultJson));
    return;
  }
  if (request.operation === "training-playground") {
    sendProgress(requestId, `Generating the selected seeded dataset and computing ${request.algorithm} model states locally…`);
    pyodide.globals.set("confluence_request_json", JSON.stringify(request));
    const resultJson = await pyodide.runPythonAsync(`
import json
import numpy as np
import sklearn
from confluence_ml.datasets.visualization import generate_builtin_dataset
from confluence_ml.algorithms.training_playground import build_training_playground_frames

request = json.loads(confluence_request_json)
X, y = generate_builtin_dataset(request["dataset_name"], n_samples=request["n_samples"], noise=request["noise"])
frames = build_training_playground_frames(request["algorithm"], X, y, request["hyperparameters"], request["resolution"])
json.dumps({
    "result": {"frames": frames, "resolution": request["resolution"], "seed": 42},
    "provenance": {
        "engine": "Pyodide Web Worker", "pyodide_version": "${PYODIDE_VERSION}",
        "python_version": __import__("sys").version.split()[0], "scikit_learn_version": sklearn.__version__,
        "numpy_version": np.__version__, "scikit_image_version": None, "seed": 42,
        "ml_core_sha256": "${CORE_WHEEL_SHA256}"
    }
})
`);
    pyodide.globals.delete("confluence_request_json");
    if (canceledRequests.has(requestId)) return;
    sendEvent(requestId, "result", JSON.parse(resultJson));
    return;
  }
  if (request.operation === "hyperparameter-comparison") {
    sendProgress(requestId, `Fitting four ${request.algorithm} presets against one seeded stratified holdout locally…`);
    pyodide.globals.set("confluence_request_json", JSON.stringify(request));
    const resultJson = await pyodide.runPythonAsync(`
import json
import numpy as np
import sklearn
from confluence_ml.datasets.visualization import generate_builtin_dataset
from confluence_ml.algorithms.classification import run_hyperparameter_comparison

request = json.loads(confluence_request_json)
X, y = generate_builtin_dataset(request["dataset_name"], n_samples=request["n_samples"], noise=request["noise"])
result = run_hyperparameter_comparison(X, y, request["algorithm"], request["configs"], request["resolution"])
result.update({"dataset_name": request["dataset_name"], "n_samples": len(X), "resolution": request["resolution"], "seed": 42})
json.dumps({
    "result": result,
    "provenance": {
        "engine": "Pyodide Web Worker", "pyodide_version": "${PYODIDE_VERSION}",
        "python_version": __import__("sys").version.split()[0], "scikit_learn_version": sklearn.__version__,
        "numpy_version": np.__version__, "scikit_image_version": None, "seed": 42,
        "ml_core_sha256": "${CORE_WHEEL_SHA256}"
    }
})
`);
    pyodide.globals.delete("confluence_request_json");
    if (canceledRequests.has(requestId)) return;
    sendEvent(requestId, "result", JSON.parse(resultJson));
    return;
  }
  if (request.operation === "algorithm-race") {
    sendProgress(requestId, `Splitting seeded ${request.dataset_name} data and fitting the selected holdout models locally…`);
    pyodide.globals.set("confluence_request_json", JSON.stringify(request));
    const resultJson = await pyodide.runPythonAsync(`
import json
import numpy as np
import sklearn
from confluence_ml.datasets.visualization import generate_builtin_dataset
from confluence_ml.algorithms.classification import iter_classification_race_from_data

request = json.loads(confluence_request_json)
X, y = generate_builtin_dataset(request["dataset_name"], n_samples=request["n_samples"], noise=request["noise"])
results = list(iter_classification_race_from_data(X, y, request["algorithms"], request["resolution"]))
json.dumps({
    "result": {"results": results, "dataset_name": request["dataset_name"], "n_samples": request["n_samples"], "resolution": request["resolution"], "seed": 42},
    "provenance": {
        "engine": "Pyodide Web Worker", "pyodide_version": "${PYODIDE_VERSION}",
        "python_version": __import__("sys").version.split()[0], "scikit_learn_version": sklearn.__version__,
        "numpy_version": np.__version__, "scikit_image_version": None, "seed": 42,
        "ml_core_sha256": "${CORE_WHEEL_SHA256}"
    }
})
`);
    pyodide.globals.delete("confluence_request_json");
    if (canceledRequests.has(requestId)) return;
    sendEvent(requestId, "result", JSON.parse(resultJson));
    return;
  }
  if (request.operation === "benchmark-suite") {
    sendProgress(requestId, `Running ${request.algorithms.length} bounded classifiers across ${request.datasets.length} bundled datasets in the local worker…`);
    pyodide.globals.set("confluence_request_json", JSON.stringify(request));
    const resultJson = await pyodide.runPythonAsync(`
import json
import numpy as np
import sklearn
from confluence_ml.datasets.visualization import generate_builtin_dataset
from confluence_ml.algorithms.classification import run_classification_benchmark

request = json.loads(confluence_request_json)
results = []
for dataset_name in request["datasets"]:
    X, y = generate_builtin_dataset(dataset_name, n_samples=request["n_samples"], noise=request["noise"])
    for result in run_classification_benchmark(X, y, request["algorithms"]):
        result["dataset"] = dataset_name
        results.append(result)
json.dumps({
    "result": {"results": results, "datasets": request["datasets"], "n_samples": request["n_samples"], "seed": 42},
    "provenance": {
        "engine": "Pyodide Web Worker", "pyodide_version": "${PYODIDE_VERSION}",
        "python_version": __import__("sys").version.split()[0], "scikit_learn_version": sklearn.__version__,
        "numpy_version": np.__version__, "scikit_image_version": None, "seed": 42,
        "ml_core_sha256": "${CORE_WHEEL_SHA256}"
    }
})
`);
    pyodide.globals.delete("confluence_request_json");
    if (canceledRequests.has(requestId)) return;
    sendEvent(requestId, "result", JSON.parse(resultJson));
    return;
  }
  if (request.operation === "clustering") {
    sendProgress(requestId, `Generating ${request.dataset_name} and fitting ${request.algorithm} in the same standardized feature space as the retained API…`);
    pyodide.globals.set("confluence_request_json", JSON.stringify(request));
    const resultJson = await pyodide.runPythonAsync(`
import json
import numpy as np
import sklearn
from confluence_ml.datasets.visualization import generate_builtin_dataset
from confluence_ml.grid import compute_grid_bounds, generate_meshgrid
from confluence_ml.algorithms.clustering import fit_and_predict_clustering, prepare_clustering_visualization_features

request = json.loads(confluence_request_json)
X, y = generate_builtin_dataset(request["dataset_name"], n_samples=request["n_samples"], noise=request["noise"])
X, metadata = prepare_clustering_visualization_features(X)
bounds = compute_grid_bounds(X)
xx, yy = generate_meshgrid((bounds[0], bounds[1]), (bounds[2], bounds[3]), request["resolution"])
label_grid, metrics = fit_and_predict_clustering(request["algorithm"], request["hyperparameters"], X, xx, yy)
json.dumps({
    "result": {
        "label_grid": label_grid.tolist(), "points": {"X": X.tolist(), "y": y.astype(int).tolist()},
        "algorithm": request["algorithm"], "metrics": metrics, "cache_hit": False,
        "grid_bounds": {"x_min": float(bounds[0]), "x_max": float(bounds[1]), "y_min": float(bounds[2]), "y_max": float(bounds[3])},
        "viz_metadata": metadata
    },
    "provenance": {"engine": "Pyodide Web Worker", "pyodide_version": "${PYODIDE_VERSION}",
        "python_version": __import__("sys").version.split()[0], "scikit_learn_version": sklearn.__version__,
        "numpy_version": np.__version__, "scikit_image_version": None, "seed": 42,
        "ml_core_sha256": "${CORE_WHEEL_SHA256}"}
})
`);
    pyodide.globals.delete("confluence_request_json");
    const output = JSON.parse(resultJson);
    if (canceledRequests.has(requestId)) return;
    sendEvent(requestId, "result", output);
    return;
  }
  if (request.operation === "clustering-elbow") {
    sendProgress(requestId, "Generating the selected dataset and computing the bounded K-Means elbow and silhouette series locally…");
    pyodide.globals.set("confluence_request_json", JSON.stringify(request));
    const resultJson = await pyodide.runPythonAsync(`
import json
import numpy as np
import sklearn
from confluence_ml.datasets.visualization import generate_builtin_dataset
from confluence_ml.algorithms.clustering import compute_clustering_elbow

request = json.loads(confluence_request_json)
X, _ = generate_builtin_dataset(request["dataset_name"], n_samples=request["n_samples"], noise=request["noise"])
result = compute_clustering_elbow(X, request["k_min"], request["k_max"])
json.dumps({
    "result": result,
    "provenance": {"engine": "Pyodide Web Worker", "pyodide_version": "${PYODIDE_VERSION}",
        "python_version": __import__("sys").version.split()[0], "scikit_learn_version": sklearn.__version__,
        "numpy_version": np.__version__, "scikit_image_version": None, "seed": 42,
        "ml_core_sha256": "${CORE_WHEEL_SHA256}"}
})
`);
    pyodide.globals.delete("confluence_request_json");
    const output = JSON.parse(resultJson);
    if (canceledRequests.has(requestId)) return;
    sendEvent(requestId, "result", output);
    return;
  }
  if (request.operation === "decision-path") {
    sendProgress(requestId, `Fitting ${request.algorithm} on the selected seeded dataset and tracing the query point locally…`);
    pyodide.globals.set("confluence_request_json", JSON.stringify(request));
    const resultJson = await pyodide.runPythonAsync(`
import json
import numpy as np
import sklearn
from confluence_ml.datasets.visualization import generate_builtin_dataset
from confluence_ml.algorithms.metrics import compute_decision_path_from_data

request = json.loads(confluence_request_json)
X, y = generate_builtin_dataset(request["dataset_name"], n_samples=request["n_samples"], noise=request["noise"])
result = compute_decision_path_from_data(request["algorithm"], request["hyperparameters"], X, y, request["point"])
json.dumps({
    "result": result,
    "provenance": {"engine": "Pyodide Web Worker", "pyodide_version": "${PYODIDE_VERSION}",
        "python_version": __import__("sys").version.split()[0], "scikit_learn_version": sklearn.__version__,
        "numpy_version": np.__version__, "scikit_image_version": None, "seed": 42,
        "ml_core_sha256": "${CORE_WHEEL_SHA256}"}
})
`);
    pyodide.globals.delete("confluence_request_json");
    const output = JSON.parse(resultJson);
    if (canceledRequests.has(requestId)) return;
    sendEvent(requestId, "result", output);
    return;
  }
  if (request.operation === "prediction-explanation") {
    sendProgress(requestId, `Fitting ${request.algorithm} to the current seeded rows and explaining this exact point locally…`);
    pyodide.globals.set("confluence_request_json", JSON.stringify(request));
    const resultJson = await pyodide.runPythonAsync(`
import json
import sklearn
from confluence_ml.datasets.visualization import generate_builtin_dataset, builtin_feature_names
from confluence_ml.algorithms.prediction_explanation import compute_classification_prediction_explanation_from_data

request = json.loads(confluence_request_json)
X, y = generate_builtin_dataset(request["dataset_name"], n_samples=request["n_samples"], noise=request["noise"])
result = compute_classification_prediction_explanation_from_data(
    request["algorithm"], request["hyperparameters"], X, y, request["point"], builtin_feature_names(request["dataset_name"], X.shape[1])
)
json.dumps({
    "result": result,
    "provenance": {"engine": "Pyodide Web Worker", "pyodide_version": "${PYODIDE_VERSION}",
        "python_version": __import__("sys").version.split()[0], "scikit_learn_version": sklearn.__version__,
        "numpy_version": __import__("numpy").__version__, "scikit_image_version": None, "seed": 42,
        "ml_core_sha256": "${CORE_WHEEL_SHA256}"}
})
`);
    pyodide.globals.delete("confluence_request_json");
    const output = JSON.parse(resultJson);
    if (canceledRequests.has(requestId)) return;
    sendEvent(requestId, "result", output);
    return;
  }
  if (request.operation === "pca-explore") {
    sendProgress(requestId, "Generating the selected seeded dataset and fitting the shared unscaled PCA analysis locally…");
    pyodide.globals.set("confluence_request_json", JSON.stringify(request));
    const resultJson = await pyodide.runPythonAsync(`
import json
import sklearn
import numpy as np
from confluence_ml.datasets.visualization import generate_builtin_dataset, builtin_feature_names
from confluence_ml.algorithms.pca_explorer import explore_pca

request = json.loads(confluence_request_json)
X, y = generate_builtin_dataset(request["dataset_name"], n_samples=request["n_samples"], noise=request["noise"])
result = explore_pca(X, y, builtin_feature_names(request["dataset_name"], X.shape[1]), request["n_components"])
result["cache_hit"] = False
json.dumps({"result": result, "provenance": {
    "engine": "Pyodide Web Worker", "pyodide_version": "${PYODIDE_VERSION}",
    "python_version": __import__("sys").version.split()[0], "scikit_learn_version": sklearn.__version__,
    "numpy_version": np.__version__, "scikit_image_version": None, "seed": 42,
    "ml_core_sha256": "${CORE_WHEEL_SHA256}"
}})
`);
    pyodide.globals.delete("confluence_request_json");
    if (canceledRequests.has(requestId)) return;
    sendEvent(requestId, "result", JSON.parse(resultJson));
    return;
  }
  if (request.operation === "dim-reduction") {
    sendProgress(requestId, `Generating ${request.dataset_name} and fitting ${request.algorithm} locally…`);
    pyodide.globals.set("confluence_request_json", JSON.stringify(request));
    const resultJson = await pyodide.runPythonAsync(`
import json
from confluence_ml.datasets.visualization import generate_builtin_dataset
from confluence_ml.algorithms.dim_reduction import fit_and_reduce

request = json.loads(confluence_request_json)
X, y = generate_builtin_dataset(request["dataset_name"], n_samples=request["n_samples"], noise=request["noise"])
embedding, info = fit_and_reduce(request["algorithm"], request["hyperparameters"], X, request["n_components"], y)
json.dumps({
    "embedding": embedding.tolist(),
    "points": {"X": X.tolist(), "y": y.tolist()},
    "algorithm": request["algorithm"],
    "info": info,
    "cache_hit": False,
})
`);
    pyodide.globals.delete("confluence_request_json");
    const result = JSON.parse(resultJson);
    if (canceledRequests.has(requestId)) return;
    sendEvent(requestId, "result", {
      result,
      provenance: {
        engine: "Pyodide Web Worker",
        pyodide_version: PYODIDE_VERSION,
        python_version: pyodide.runPython("import sys; sys.version.split()[0]"),
        scikit_learn_version: pyodide.runPython("import sklearn; sklearn.__version__"),
        numpy_version: pyodide.runPython("import numpy; numpy.__version__"),
        scikit_image_version: null,
        seed: 42,
        ml_core_sha256: CORE_WHEEL_SHA256,
      },
    });
    return;
  }
  if (request.operation === "classification-learning-curve") {
    sendProgress(requestId, `Generating seeded ${request.dataset_name} observations and evaluating ten stratified training sizes locally…`);
    pyodide.globals.set("confluence_request_json", JSON.stringify(request));
    const resultJson = await pyodide.runPythonAsync(`
import json
import numpy as np
import sklearn
from confluence_ml.algorithms.metrics import compute_classification_learning_curve_from_data
from confluence_ml.datasets.visualization import generate_builtin_dataset

request = json.loads(confluence_request_json)
X, y = generate_builtin_dataset(request["dataset_name"], n_samples=request["n_samples"], noise=request["noise"])
result = compute_classification_learning_curve_from_data(request["algorithm"], request["hyperparameters"], X, y)
json.dumps({
    "result": result,
    "provenance": {
        "engine": "Pyodide Web Worker", "pyodide_version": "${PYODIDE_VERSION}",
        "python_version": __import__("sys").version.split()[0],
        "scikit_learn_version": sklearn.__version__, "numpy_version": np.__version__,
        "scikit_image_version": None, "seed": 42,
        "ml_core_sha256": "${CORE_WHEEL_SHA256}",
    },
})
`);
    pyodide.globals.delete("confluence_request_json");
    const output = JSON.parse(resultJson);
    if (canceledRequests.has(requestId)) return;
    sendEvent(requestId, "result", output);
    return;
  }
  if (request.operation === "classification-cross-validation") {
    sendProgress(requestId, `Fitting ${request.n_folds} stratified folds and their measured 50×50 decision surfaces locally…`);
    pyodide.globals.set("confluence_request_json", JSON.stringify(request));
    const resultJson = await pyodide.runPythonAsync(`
import json
import numpy as np
import sklearn
from skimage.measure import find_contours
from confluence_ml.algorithms.metrics import compute_classification_cross_validation_from_data
from confluence_ml.datasets.visualization import generate_builtin_dataset

request = json.loads(confluence_request_json)
X, y = generate_builtin_dataset(request["dataset_name"], n_samples=request["n_samples"], noise=request["noise"])
result = compute_classification_cross_validation_from_data(
    request["algorithm"], request["hyperparameters"], X, y,
    n_folds=request["n_folds"],
    contour_extractor=lambda grid: [contour.tolist() for contour in find_contours(grid, level=0.5)],
)
json.dumps({
    "result": result,
    "provenance": {
        "engine": "Pyodide Web Worker", "pyodide_version": "${PYODIDE_VERSION}",
        "python_version": __import__("sys").version.split()[0],
        "scikit_learn_version": sklearn.__version__, "numpy_version": np.__version__,
        "scikit_image_version": __import__("skimage").__version__, "seed": 42,
        "ml_core_sha256": "${CORE_WHEEL_SHA256}",
    },
})
`);
    pyodide.globals.delete("confluence_request_json");
    const result = JSON.parse(resultJson);
    if (canceledRequests.has(requestId)) return;
    sendEvent(requestId, "result", result);
    return;
  }
  if (request.operation === "classification-coefficients") {
    sendProgress(requestId, `Fitting ${request.algorithm} to ${request.n_samples} seeded rows and extracting its measured coefficient or importance values locally…`);
    pyodide.globals.set("confluence_request_json", JSON.stringify(request));
    const resultJson = await pyodide.runPythonAsync(`
import json
import numpy as np
import sklearn
from confluence_ml.algorithms.metrics import compute_classification_coefficients_from_data
from confluence_ml.datasets.visualization import generate_builtin_dataset

request = json.loads(confluence_request_json)
X, y = generate_builtin_dataset(request["dataset_name"], n_samples=request["n_samples"], noise=request["noise"])
result = compute_classification_coefficients_from_data(request["algorithm"], request["hyperparameters"], X, y)
json.dumps({
    "result": result,
    "provenance": {
        "engine": "Pyodide Web Worker", "pyodide_version": "${PYODIDE_VERSION}",
        "python_version": __import__("sys").version.split()[0],
        "scikit_learn_version": sklearn.__version__, "numpy_version": np.__version__,
        "scikit_image_version": None, "seed": 42,
        "ml_core_sha256": "${CORE_WHEEL_SHA256}",
    },
})
`);
    pyodide.globals.delete("confluence_request_json");
    const result = JSON.parse(resultJson);
    if (canceledRequests.has(requestId)) return;
    sendEvent(requestId, "result", result);
    return;
  }
  if (request.operation === "classification-metrics") {
    sendProgress(requestId, `Generating seeded ${request.dataset_name} observations and computing stratified out-of-fold classification metrics locally…`);
    pyodide.globals.set("confluence_request_json", JSON.stringify(request));
    const resultJson = await pyodide.runPythonAsync(`
import json
import numpy as np
import sklearn
from confluence_ml.algorithms.metrics import compute_classification_metrics
from confluence_ml.datasets.visualization import generate_builtin_dataset

request = json.loads(confluence_request_json)
X, y = generate_builtin_dataset(request["dataset_name"], n_samples=request["n_samples"], noise=request["noise"])
result = compute_classification_metrics(request["algorithm"], request["hyperparameters"], X, y)
json.dumps({
    "result": result,
    "provenance": {
        "engine": "Pyodide Web Worker", "pyodide_version": "${PYODIDE_VERSION}",
        "python_version": __import__("sys").version.split()[0],
        "scikit_learn_version": sklearn.__version__, "numpy_version": np.__version__,
        "scikit_image_version": None, "seed": 42,
        "ml_core_sha256": "${CORE_WHEEL_SHA256}",
    },
})
`);
    pyodide.globals.delete("confluence_request_json");
    const output = JSON.parse(resultJson);
    if (canceledRequests.has(requestId)) return;
    sendEvent(requestId, "result", output);
    return;
  }
  if (request.operation === "synthetic-classification" || request.operation === "builtin-classification") {
    const isBuiltin = request.operation === "builtin-classification";
    sendProgress(requestId, isBuiltin
      ? `Loading the bundled scikit-learn ${request.dataset_name} rows and fitting ${request.algorithm} locally…`
      : `Generating seeded ${request.dataset_name} data and fitting ${request.algorithm} locally…`);
    pyodide.globals.set("confluence_request_json", JSON.stringify(request));
    const resultJson = await pyodide.runPythonAsync(`
import json
import numpy as np
import sklearn
import skimage
from skimage.measure import find_contours
from confluence_ml.algorithms.classification import run_uploaded_classification_visualization, SYNTHETIC_SCALE_SENSITIVE_CLASSIFIERS
from confluence_ml.datasets.visualization import generate_builtin_dataset, builtin_feature_names

request = json.loads(confluence_request_json)
X, y = generate_builtin_dataset(request["dataset_name"], n_samples=request["n_samples"], noise=request["noise"])
if request["operation"] == "builtin-classification":
    from sklearn.datasets import load_breast_cancer, load_iris, load_wine
    loaders = {"iris": load_iris, "wine": load_wine, "breast-cancer": load_breast_cancer}
    loader = loaders[request["dataset_name"]]
    registered_data = loader()
    source_labels = np.unique(y)
    y = np.searchsorted(source_labels, y).astype(int)
    class_names = [str(registered_data.target_names[int(label)]) for label in source_labels]
    feature_names = [builtin_feature_names(request["dataset_name"], X.shape[1])[index] for index in range(X.shape[1])]
else:
    class_names = [f"Class {index}" for index in range(int(len(np.unique(y))))]
    feature_names = builtin_feature_names(request["dataset_name"], X.shape[1])
output = run_uploaded_classification_visualization(
    X, y, request["algorithm"], request["hyperparameters"], request["resolution"],
    minimum_resolution=10,
    apply_algorithm_scaling=request["algorithm"] in SYNTHETIC_SCALE_SENSITIVE_CLASSIFIERS,
)
grid = np.asarray(output["grid"], dtype=float)
class_count = int(len(np.unique(y)))
output["viz_metadata"]["class_names"] = class_names
output["viz_metadata"]["feature_names"] = feature_names
json.dumps({
    "result": {
        "grid": output["grid"],
        "contour_lines": [contour.tolist() for contour in find_contours(grid, level=0.5)] if class_count == 2 else [],
        "points": {"X": output["points_x"], "y": output["points_y"]},
        "algorithm": request["algorithm"], "cache_hit": False,
        "grid_bounds": output["grid_bounds"], "viz_metadata": output["viz_metadata"],
    },
    "provenance": {
        "engine": "Pyodide Web Worker", "pyodide_version": "${PYODIDE_VERSION}",
        "python_version": __import__("sys").version.split()[0],
        "scikit_learn_version": sklearn.__version__, "numpy_version": np.__version__,
        "scikit_image_version": skimage.__version__, "seed": 42,
        "ml_core_sha256": "${CORE_WHEEL_SHA256}",
    },
})
`);
    pyodide.globals.delete("confluence_request_json");
    const output = JSON.parse(resultJson);
    if (canceledRequests.has(requestId)) return;
    sendEvent(requestId, "result", output);
    return;
  }
  if (request.operation === "uploaded-classification") {
    sendProgress(requestId, "Running the selected classifier locally on the mapped CSV rows…");
    pyodide.globals.set("confluence_request_json", JSON.stringify(request));
    const resultJson = await pyodide.runPythonAsync(`
import json
import numpy as np
from skimage.measure import find_contours
from confluence_ml.algorithms.classification import run_uploaded_classification_visualization
request = json.loads(confluence_request_json)
output = run_uploaded_classification_visualization(
    np.asarray(request["X"], dtype=float), np.asarray(request["y"], dtype=int),
    request["algorithm"], request["hyperparameters"], request["resolution"])
grid = np.asarray(output["grid"], dtype=float)
result = {
    "grid": output["grid"],
    "contour_lines": [] if len(request["class_names"]) > 2 else [contour.tolist() for contour in find_contours(grid, level=0.5)],
    "points": {"X": output["points_x"], "y": output["points_y"]},
    "algorithm": request["algorithm"], "cache_hit": False,
    "grid_bounds": output["grid_bounds"],
    "viz_metadata": {**output["viz_metadata"], "feature_names": request["feature_names"], "class_names": request["class_names"]}}
json.dumps(result)
`);
    pyodide.globals.delete("confluence_request_json");
    const result = JSON.parse(resultJson);
    if (canceledRequests.has(requestId)) return;
    sendEvent(requestId, "result", { result, provenance: {
      engine: "Pyodide Web Worker", pyodide_version: PYODIDE_VERSION,
      python_version: pyodide.runPython("import sys; sys.version.split()[0]"),
      scikit_learn_version: pyodide.runPython("import sklearn; sklearn.__version__"),
      numpy_version: pyodide.runPython("import numpy; numpy.__version__"),
      scikit_image_version: pyodide.runPython("import skimage; skimage.__version__"),
      seed: 42, ml_core_sha256: CORE_WHEEL_SHA256,
    }});
    return;
  }
  if (request.operation === "autopsy") {
    sendProgress(requestId, Object.hasOwn(LOCAL_BUILTIN_CLASSIFICATION_DATASETS, request.dataset_name)
      ? `Loading bundled scikit-learn ${request.dataset_name} rows and fitting on the training split locally…`
      : "Generating the seeded dataset and fitting on the training split locally…");
    pyodide.globals.set("confluence_request_json", JSON.stringify(request));
    const resultJson = await pyodide.runPythonAsync(`
import json
import numpy as np
import sklearn
from confluence_ml.datasets.visualization import generate_builtin_dataset
from confluence_ml.algorithms.autopsy import build_failure_autopsy
from confluence_ml.algorithms.classification import build_autopsy_classifier

request = json.loads(confluence_request_json)
is_registered = request["dataset_name"] in {"iris", "wine", "breast-cancer"}
noise = 0.0 if is_registered else request["noise"]
X, y = generate_builtin_dataset(
    request["dataset_name"], n_samples=request["n_samples"], noise=noise,
    stratified=is_registered, random_state=request["random_state"],
)
if is_registered:
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler
    from confluence_ml.algorithms.classification import SYNTHETIC_SCALE_SENSITIVE_CLASSIFIERS
    from confluence_ml.datasets.visualization import builtin_feature_names
    feature_names = builtin_feature_names(request["dataset_name"], X.shape[1])
    classifier = build_autopsy_classifier(request["algorithm"], request["hyperparameters"])
    estimator = Pipeline([("scale", StandardScaler()), ("classifier", classifier)]) if request["algorithm"] in SYNTHETIC_SCALE_SENSITIVE_CLASSIFIERS else classifier
else:
    feature_names = ["Feature 1", "Feature 2"]
    estimator = build_autopsy_classifier(request["algorithm"], request["hyperparameters"])
result = build_failure_autopsy(
    estimator, X, y, feature_names,
    algorithm=request["algorithm"], hyperparameters=request["hyperparameters"],
    dataset_name=request["dataset_name"], noise=noise, n_samples=len(X),
    requested_n_samples=request["n_samples"], test_fraction=request["test_fraction"],
    random_state=request["random_state"], max_cases=request["max_cases"],
    neighbor_count=request["neighbor_count"], engine="Pyodide Web Worker",
)
json.dumps(result)
`);
    pyodide.globals.delete("confluence_request_json");
    const result = JSON.parse(resultJson);
    if (canceledRequests.has(requestId)) return;
    sendEvent(requestId, "result", {
      result,
      provenance: {
        engine: "Pyodide Web Worker",
        pyodide_version: PYODIDE_VERSION,
        python_version: result.provenance.python_version,
        scikit_learn_version: result.provenance.scikit_learn_version,
        numpy_version: result.provenance.numpy_version,
        scikit_image_version: null,
        seed: request.random_state,
        ml_core_sha256: CORE_WHEEL_SHA256,
      },
    });
    return;
  }
  if (request.operation === "uploaded-autopsy") {
    sendProgress(requestId, "Splitting the mapped rows, fitting preprocessing on training rows and inspecting the untouched holdout locally…");
    pyodide.globals.set("confluence_request_json", JSON.stringify(request));
    const resultJson = await pyodide.runPythonAsync(`
import json
import numpy as np
import sklearn
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from confluence_ml.algorithms.autopsy import build_failure_autopsy
from confluence_ml.algorithms.classification import build_autopsy_classifier
request = json.loads(confluence_request_json)
X = np.asarray(request["X"], dtype=float)
y = np.asarray(request["y"], dtype=int)
estimator = Pipeline([("scale", StandardScaler()), ("classifier", build_autopsy_classifier(request["algorithm"], request["hyperparameters"]))])
result = build_failure_autopsy(
    estimator, X, y, request["feature_names"],
    algorithm=request["algorithm"], hyperparameters=request["hyperparameters"],
    dataset_name="uploaded-csv", noise=0.0, n_samples=len(X),
    requested_n_samples=len(X), test_fraction=request["test_fraction"],
    random_state=request["random_state"], max_cases=request["max_cases"],
    neighbor_count=request["neighbor_count"], engine="Pyodide Web Worker",
)
for failure in result["failures"]:
    failure["source_row_id"] = request["row_ids"][failure["sample_id"]]
result["provenance"]["scikit_learn_version"] = sklearn.__version__
json.dumps(result)
`);
    pyodide.globals.delete("confluence_request_json");
    const result = JSON.parse(resultJson);
    if (canceledRequests.has(requestId)) return;
    sendEvent(requestId, "result", { result, provenance: {
      engine: "Pyodide Web Worker", pyodide_version: PYODIDE_VERSION,
      python_version: result.provenance.python_version,
      scikit_learn_version: result.provenance.scikit_learn_version,
      numpy_version: result.provenance.numpy_version, scikit_image_version: null,
      seed: request.random_state, ml_core_sha256: CORE_WHEEL_SHA256,
    }});
    return;
  }
  if (request.operation === "uploaded-permutation") {
    sendProgress(requestId, `Fitting ${request.algorithm} with training-only scaling, then permuting mapped features on the untouched holdout…`);
    pyodide.globals.set("confluence_request_json", JSON.stringify(request));
    const resultJson = await pyodide.runPythonAsync(`
import json
import numpy as np
import sklearn
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from confluence_ml.algorithms.classification import build_autopsy_classifier
from confluence_ml.algorithms.permutation import held_out_permutation_importance

request = json.loads(confluence_request_json)
X = np.asarray(request["X"], dtype=float)
y = np.asarray(request["y"], dtype=int)
estimator = Pipeline([("scale", StandardScaler()), ("classifier", build_autopsy_classifier(request["algorithm"], request["hyperparameters"]))])
result = held_out_permutation_importance(
    estimator, X, y, request["feature_names"], scoring=request["scoring"],
    n_repeats=request["n_repeats"], random_state=request["random_state"],
)
json.dumps({"result": result, "scikit_learn_version": sklearn.__version__})
`);
    pyodide.globals.delete("confluence_request_json");
    const output = JSON.parse(resultJson);
    if (canceledRequests.has(requestId)) return;
    sendEvent(requestId, "result", { result: output.result, provenance: {
      engine: "Pyodide Web Worker", pyodide_version: PYODIDE_VERSION,
      python_version: pyodide.runPython("import sys; sys.version.split()[0]"),
      scikit_learn_version: output.scikit_learn_version,
      numpy_version: pyodide.runPython("import numpy; numpy.__version__"), scikit_image_version: null,
      seed: request.random_state, ml_core_sha256: CORE_WHEEL_SHA256,
    }});
    return;
  }
  if (request.operation === "permutation") {
    sendProgress(requestId, `Fitting ${request.algorithm} on the stratified training rows and shuffling held-out features locally…`);
    pyodide.globals.set("confluence_request_json", JSON.stringify(request));
    const resultJson = await pyodide.runPythonAsync(`
import json
from confluence_ml.datasets.visualization import generate_builtin_dataset
from confluence_ml.algorithms.classification import build_autopsy_classifier
from confluence_ml.algorithms.permutation import held_out_permutation_importance

request = json.loads(confluence_request_json)
X, y = generate_builtin_dataset(request["dataset_name"], n_samples=request["n_samples"], noise=request["noise"])
estimator = build_autopsy_classifier(request["algorithm"], request["hyperparameters"])
result = held_out_permutation_importance(
    estimator, X, y, ["Feature 1", "Feature 2"], scoring=request["scoring"],
    n_repeats=request["n_repeats"], random_state=request["random_state"],
)
json.dumps(result)
`);
    pyodide.globals.delete("confluence_request_json");
    const result = JSON.parse(resultJson);
    if (canceledRequests.has(requestId)) return;
    sendEvent(requestId, "result", {
      result,
      provenance: {
        engine: "Pyodide Web Worker",
        pyodide_version: PYODIDE_VERSION,
        python_version: pyodide.runPython("import sys; sys.version.split()[0]"),
        scikit_learn_version: pyodide.runPython("import sklearn; sklearn.__version__"),
        numpy_version: pyodide.runPython("import numpy; numpy.__version__"),
        scikit_image_version: null,
        seed: request.random_state,
        ml_core_sha256: CORE_WHEEL_SHA256,
      },
    });
    return;
  }
  if (request.operation === "uploaded-calibration") {
    sendProgress(requestId, `Fitting ${request.algorithm} with training-only scaling, then measuring raw probabilities for mapped class ${request.class_names[1]} on the untouched holdout…`);
    pyodide.globals.set("confluence_request_json", JSON.stringify(request));
    const resultJson = await pyodide.runPythonAsync(`
import json
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from confluence_ml.algorithms.classification import build_autopsy_classifier
from confluence_ml.algorithms.calibration import held_out_calibration_diagnostics

request = json.loads(confluence_request_json)
estimator = Pipeline([("scale", StandardScaler()), ("classifier", build_autopsy_classifier(request["algorithm"], request["hyperparameters"]))])
result = held_out_calibration_diagnostics(
    estimator, request["X"], request["y"], n_bins=request["n_bins"],
    random_state=request["random_state"],
)
json.dumps(result)
`);
    pyodide.globals.delete("confluence_request_json");
    const result = JSON.parse(resultJson);
    if (canceledRequests.has(requestId)) return;
    sendEvent(requestId, "result", {
      result,
      provenance: {
        engine: "Pyodide Web Worker",
        pyodide_version: PYODIDE_VERSION,
        python_version: pyodide.runPython("import sys; sys.version.split()[0]"),
        scikit_learn_version: pyodide.runPython("import sklearn; sklearn.__version__"),
        numpy_version: pyodide.runPython("import numpy; numpy.__version__"),
        scikit_image_version: null,
        seed: request.random_state,
        ml_core_sha256: CORE_WHEEL_SHA256,
      },
    });
    return;
  }
  if (request.operation === "calibration") {
    sendProgress(requestId, `Fitting ${request.algorithm} on training rows and measuring raw probabilities on the untouched holdout…`);
    pyodide.globals.set("confluence_request_json", JSON.stringify(request));
    const resultJson = await pyodide.runPythonAsync(`
import json
from confluence_ml.datasets.visualization import generate_builtin_dataset
from confluence_ml.algorithms.classification import build_autopsy_classifier
from confluence_ml.algorithms.calibration import held_out_calibration_diagnostics

request = json.loads(confluence_request_json)
X, y = generate_builtin_dataset(request["dataset_name"], n_samples=request["n_samples"], noise=request["noise"])
estimator = build_autopsy_classifier(request["algorithm"], request["hyperparameters"])
result = held_out_calibration_diagnostics(
    estimator, X, y, n_bins=request["n_bins"], random_state=request["random_state"]
)
json.dumps(result)
`);
    pyodide.globals.delete("confluence_request_json");
    const result = JSON.parse(resultJson);
    if (canceledRequests.has(requestId)) return;
    sendEvent(requestId, "result", {
      result,
      provenance: {
        engine: "Pyodide Web Worker",
        pyodide_version: PYODIDE_VERSION,
        python_version: pyodide.runPython("import sys; sys.version.split()[0]"),
        scikit_learn_version: pyodide.runPython("import sklearn; sklearn.__version__"),
        numpy_version: pyodide.runPython("import numpy; numpy.__version__"),
        scikit_image_version: null,
        seed: request.random_state,
        ml_core_sha256: CORE_WHEEL_SHA256,
      },
    });
    return;
  }
  if (request.operation === "uploaded-fairness") {
    sendProgress(requestId, `Fitting ${request.algorithm} with training-only scaling, then measuring the selected mapped feature slices on the untouched holdout…`);
    pyodide.globals.set("confluence_request_json", JSON.stringify(request));
    const resultJson = await pyodide.runPythonAsync(`
import json
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from confluence_ml.algorithms.classification import build_autopsy_classifier
from confluence_ml.algorithms.fairness import held_out_group_diagnostics

request = json.loads(confluence_request_json)
estimator = Pipeline([("scale", StandardScaler()), ("classifier", build_autopsy_classifier(request["algorithm"], request["hyperparameters"]))])
result = held_out_group_diagnostics(
    estimator, request["X"], request["y"], request["feature_names"],
    group_feature_index=request["group_feature_index"],
    group_quantile=request["group_quantile"], random_state=request["random_state"],
)
json.dumps(result)
`);
    pyodide.globals.delete("confluence_request_json");
    const result = JSON.parse(resultJson);
    if (canceledRequests.has(requestId)) return;
    sendEvent(requestId, "result", { result, provenance: {
      engine: "Pyodide Web Worker", pyodide_version: PYODIDE_VERSION,
      python_version: pyodide.runPython("import sys; sys.version.split()[0]"),
      scikit_learn_version: pyodide.runPython("import sklearn; sklearn.__version__"),
      numpy_version: pyodide.runPython("import numpy; numpy.__version__"), scikit_image_version: null,
      seed: request.random_state, ml_core_sha256: CORE_WHEEL_SHA256,
    }});
    return;
  }
  if (request.operation === "fairness") {
    sendProgress(requestId, `Fitting ${request.algorithm} on a stratified training split and measuring user-selected feature slices on the holdout…`);
    pyodide.globals.set("confluence_request_json", JSON.stringify(request));
    const resultJson = await pyodide.runPythonAsync(`
import json
from confluence_ml.datasets.visualization import generate_builtin_dataset
from confluence_ml.algorithms.classification import build_autopsy_classifier
from confluence_ml.algorithms.fairness import held_out_group_diagnostics

request = json.loads(confluence_request_json)
X, y = generate_builtin_dataset(request["dataset_name"], n_samples=request["n_samples"], noise=request["noise"])
estimator = build_autopsy_classifier(request["algorithm"], request["hyperparameters"])
result = held_out_group_diagnostics(
    estimator, X, y, ["Feature 1", "Feature 2"],
    group_feature_index=0 if request["group_feature"] == "feature-1" else 1,
    group_quantile=request["group_quantile"], random_state=request["random_state"],
)
json.dumps(result)
`);
    pyodide.globals.delete("confluence_request_json");
    const result = JSON.parse(resultJson);
    if (canceledRequests.has(requestId)) return;
    sendEvent(requestId, "result", {
      result,
      provenance: {
        engine: "Pyodide Web Worker",
        pyodide_version: PYODIDE_VERSION,
        python_version: pyodide.runPython("import sys; sys.version.split()[0]"),
        scikit_learn_version: pyodide.runPython("import sklearn; sklearn.__version__"),
        numpy_version: pyodide.runPython("import numpy; numpy.__version__"),
        scikit_image_version: null,
        seed: request.random_state,
        ml_core_sha256: CORE_WHEEL_SHA256,
      },
    });
    return;
  }
  if (request.operation === "robustness") {
    sendProgress(requestId, `Fitting ${request.algorithm} on training rows, then measuring the controlled ${request.shift_kind} shift on a separate holdout…`);
    pyodide.globals.set("confluence_request_json", JSON.stringify(request));
    const resultJson = await pyodide.runPythonAsync(`
import json
from confluence_ml.datasets.visualization import generate_builtin_dataset
from confluence_ml.algorithms.classification import build_autopsy_classifier
from confluence_ml.algorithms.robustness import held_out_shift_diagnostics

request = json.loads(confluence_request_json)
X, y = generate_builtin_dataset(request["dataset_name"], n_samples=request["n_samples"], noise=request["noise"])
estimator = build_autopsy_classifier(request["algorithm"], request["hyperparameters"])
result = held_out_shift_diagnostics(
    estimator, X, y, ["Feature 1", "Feature 2"],
    shift_kind=request["shift_kind"],
    shift_feature_index=0 if request["shift_feature"] == "feature-1" else 1,
    shift_value=request["shift_value"],
    positive_prevalence=request["positive_prevalence"],
    random_state=request["random_state"],
)
json.dumps(result)
`);
    pyodide.globals.delete("confluence_request_json");
    const result = JSON.parse(resultJson);
    if (canceledRequests.has(requestId)) return;
    sendEvent(requestId, "result", {
      result,
      provenance: {
        engine: "Pyodide Web Worker",
        pyodide_version: PYODIDE_VERSION,
        python_version: pyodide.runPython("import sys; sys.version.split()[0]"),
        scikit_learn_version: pyodide.runPython("import sklearn; sklearn.__version__"),
        numpy_version: pyodide.runPython("import numpy; numpy.__version__"),
        scikit_image_version: null,
        seed: request.random_state,
        ml_core_sha256: CORE_WHEEL_SHA256,
      },
    });
    return;
  }
  if (request.operation === "uploaded-robustness") {
    sendProgress(requestId, `Fitting ${request.algorithm} on the mapped CSV training rows and measuring the controlled ${request.shift_kind} shift on its untouched holdout locally…`);
    pyodide.globals.set("confluence_request_json", JSON.stringify(request));
    const resultJson = await pyodide.runPythonAsync(`
import json
import sklearn
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from confluence_ml.algorithms.classification import build_autopsy_classifier
from confluence_ml.algorithms.robustness import held_out_shift_diagnostics

request = json.loads(confluence_request_json)
estimator = Pipeline([("scale", StandardScaler()), ("classifier", build_autopsy_classifier(request["algorithm"], request["hyperparameters"]))])
result = held_out_shift_diagnostics(
    estimator, request["X"], request["y"], request["feature_names"],
    row_ids=request["row_ids"],
    shift_kind=request["shift_kind"],
    shift_feature_index=request["shift_feature_index"],
    shift_value=request["shift_value"],
    standardized_shift=True,
    positive_prevalence=request["positive_prevalence"],
    random_state=request["random_state"],
)
result["provenance"] = {"python_version": __import__("sys").version.split()[0], "scikit_learn_version": sklearn.__version__}
json.dumps(result)
`);
    pyodide.globals.delete("confluence_request_json");
    const result = JSON.parse(resultJson);
    if (canceledRequests.has(requestId)) return;
    sendEvent(requestId, "result", { result, provenance: {
      engine: "Pyodide Web Worker", pyodide_version: PYODIDE_VERSION,
      python_version: result.provenance.python_version, scikit_learn_version: result.provenance.scikit_learn_version,
      numpy_version: pyodide.runPython("import numpy; numpy.__version__"), scikit_image_version: null,
      seed: request.random_state, ml_core_sha256: CORE_WHEEL_SHA256,
    }});
    return;
  }
  if (request.operation === "pipeline") {
    sendProgress(requestId, request.leakage
      ? "Running the explicitly labeled teaching example: transforms and feature selection see all rows before the split…"
      : "Splitting the mixed table first, then fitting imputation, encoding, scaling, selection, PCA and model on training rows…");
    pyodide.globals.set("confluence_request_json", JSON.stringify(request));
    const resultJson = await pyodide.runPythonAsync(`
import json
from confluence_ml.algorithms.pipeline import run_pipeline_experiment

request = json.loads(confluence_request_json)
result = run_pipeline_experiment(
    dataset_kind=request["dataset_kind"], n_samples=request["n_samples"],
    n_features=request["n_features"], scaler=request["scaler"],
    select_features=request["select_features"], pca_components=request["pca_components"],
    classifier=request["classifier"], hyperparameters=request["hyperparameters"],
    leakage=request["leakage"], random_state=request["random_state"],
)
json.dumps(result)
`);
    pyodide.globals.delete("confluence_request_json");
    const result = JSON.parse(resultJson);
    if (canceledRequests.has(requestId)) return;
    sendEvent(requestId, "result", {
      result,
      provenance: {
        engine: "Pyodide Web Worker",
        pyodide_version: PYODIDE_VERSION,
        python_version: pyodide.runPython("import sys; sys.version.split()[0]"),
        scikit_learn_version: pyodide.runPython("import sklearn; sklearn.__version__"),
        numpy_version: pyodide.runPython("import numpy; numpy.__version__"),
        scikit_image_version: null,
        seed: request.random_state,
        ml_core_sha256: CORE_WHEEL_SHA256,
      },
    });
    return;
  }
  if (request.operation === "regression") {
    sendProgress(requestId, `Loading ${request.dataset_name === "sine" ? "seeded sine" : "bundled sklearn Diabetes"} regression data, preparing its displayed feature space and fitting ${request.algorithm} locally${request.algorithm === "gaussian-process-regressor" ? " with posterior standard deviation" : ""}…`);
    pyodide.globals.set("confluence_request_json", JSON.stringify(request));
    const resultJson = await pyodide.runPythonAsync(`
import json
from confluence_ml.datasets.regression import make_regression_dataset
from confluence_ml.algorithms.regression import fit_regression_grid, prepare_regression_visualization_features
from confluence_ml.grid import compute_grid_bounds, generate_meshgrid

request = json.loads(confluence_request_json)
X, y = make_regression_dataset(dataset_name=request["dataset_name"], n_samples=request["n_samples"], noise=request["noise"])
X_2d, metadata = prepare_regression_visualization_features(X, request["algorithm"], request["dataset_name"])
bounds = compute_grid_bounds(X_2d)
xx, yy = generate_meshgrid((bounds[0], bounds[1]), (bounds[2], bounds[3]), request["resolution"])
grid, uncertainty_grid = fit_regression_grid(request["algorithm"], request["hyperparameters"], X_2d, y, xx, yy, return_uncertainty=True)
json.dumps({
    "grid": grid.tolist(),
    "uncertainty_grid": uncertainty_grid.tolist() if uncertainty_grid is not None else None,
    "points": {"X": X_2d.tolist(), "y": y.tolist()},
    "algorithm": request["algorithm"],
    "cache_hit": False,
    "grid_bounds": {"x_min": float(bounds[0]), "x_max": float(bounds[1]), "y_min": float(bounds[2]), "y_max": float(bounds[3])},
    "viz_metadata": metadata,
})
`);
    pyodide.globals.delete("confluence_request_json");
    const result = JSON.parse(resultJson);
    if (canceledRequests.has(requestId)) return;
    sendEvent(requestId, "result", {
      result,
      provenance: {
        engine: "Pyodide Web Worker",
        pyodide_version: PYODIDE_VERSION,
        python_version: pyodide.runPython("import sys; sys.version.split()[0]"),
        scikit_learn_version: pyodide.runPython("import sklearn; sklearn.__version__"),
        numpy_version: pyodide.runPython("import numpy; numpy.__version__"),
        scikit_image_version: null,
        seed: 42,
        ml_core_sha256: CORE_WHEEL_SHA256,
      },
    });
    return;
  }
  if (request.operation === "regression-metrics") {
    sendProgress(requestId, `Loading ${request.dataset_name === "sine" ? "seeded sine" : "bundled sklearn Diabetes"} observations and computing shuffled five-fold out-of-fold regression metrics locally…`);
    pyodide.globals.set("confluence_request_json", JSON.stringify(request));
    const resultJson = await pyodide.runPythonAsync(`
import json
from confluence_ml.algorithms.regression import compute_regression_metrics

request = json.loads(confluence_request_json)
result = compute_regression_metrics(
    request["algorithm"], request["hyperparameters"], request["dataset_name"],
    noise=request["noise"], n_samples=request["n_samples"],
)
json.dumps(result)
`);
    pyodide.globals.delete("confluence_request_json");
    const result = JSON.parse(resultJson);
    if (canceledRequests.has(requestId)) return;
    sendEvent(requestId, "result", {
      result,
      provenance: {
        engine: "Pyodide Web Worker",
        pyodide_version: PYODIDE_VERSION,
        python_version: pyodide.runPython("import sys; sys.version.split()[0]"),
        scikit_learn_version: pyodide.runPython("import sklearn; sklearn.__version__"),
        numpy_version: pyodide.runPython("import numpy; numpy.__version__"),
        scikit_image_version: null,
        seed: 42,
        ml_core_sha256: CORE_WHEEL_SHA256,
      },
    });
    return;
  }
  if (request.operation === "regression-learning-curve" || request.operation === "regression-cross-validation") {
    const operation = request.operation;
    const datasetLabel = request.dataset_name === "sine" ? "seeded sine" : "bundled sklearn Diabetes";
    sendProgress(requestId, operation === "regression-learning-curve"
      ? `Evaluating ten shuffled training sizes over ${datasetLabel} observations in the local worker…`
      : `Evaluating ${request.n_folds} shuffled folds over ${datasetLabel} observations in the local worker…`);
    pyodide.globals.set("confluence_request_json", JSON.stringify(request));
    const resultJson = await pyodide.runPythonAsync(`
import json
from confluence_ml.datasets.regression import make_regression_dataset
from confluence_ml.algorithms.regression import compute_regression_learning_curve_from_data, compute_regression_cross_validation_from_data

request = json.loads(confluence_request_json)
X, y = make_regression_dataset(request["dataset_name"], n_samples=request["n_samples"], noise=request["noise"])
if request["operation"] == "regression-learning-curve":
    result = compute_regression_learning_curve_from_data(request["algorithm"], request["hyperparameters"], X, y)
else:
    result = compute_regression_cross_validation_from_data(request["algorithm"], request["hyperparameters"], X, y, n_folds=request["n_folds"])
json.dumps(result)
`);
    pyodide.globals.delete("confluence_request_json");
    const result = JSON.parse(resultJson);
    if (canceledRequests.has(requestId)) return;
    sendEvent(requestId, "result", {
      result,
      provenance: {
        engine: "Pyodide Web Worker",
        pyodide_version: PYODIDE_VERSION,
        python_version: pyodide.runPython("import sys; sys.version.split()[0]"),
        scikit_learn_version: pyodide.runPython("import sklearn; sklearn.__version__"),
        numpy_version: pyodide.runPython("import numpy; numpy.__version__"),
        scikit_image_version: null,
        seed: 42,
        ml_core_sha256: CORE_WHEEL_SHA256,
      },
    });
    return;
  }
  const progress = request.algorithm === "kmeans"
    ? "Standardizing blobs, fitting K-Means and predicting the label grid…"
    : request.algorithm === "gaussian-nb"
      ? "Standardizing blobs and fitting Gaussian Naive Bayes probabilities locally…"
      : request.algorithm === "decision-tree"
        ? "Standardizing blobs and fitting the seeded decision tree locally…"
        : request.algorithm === "random-forest"
          ? "Standardizing blobs and fitting the seeded Random Forest locally…"
      : "Fitting logistic regression and evaluating the probability grid…";
  sendProgress(requestId, progress);
  pyodide.globals.set("confluence_request_json", JSON.stringify(request));

  const resultJson = await pyodide.runPythonAsync(`
import json
import numpy as np
import sklearn
from confluence_ml.datasets.synthetic import make_blobs_dataset
from confluence_ml.grid import compute_grid_bounds, generate_meshgrid

request = json.loads(confluence_request_json)
X, y = make_blobs_dataset(
    n_samples=request["n_samples"], noise=request["noise"], n_classes=2
)
if request["algorithm"] == "logistic-regression":
    import skimage
    from skimage.measure import find_contours
    from confluence_ml.algorithms.classification import fit_logistic_probability_grid
    from confluence_ml.algorithms.classification import prepare_logistic_visualization_features
    X = prepare_logistic_visualization_features(X)
    scikit_image_version = skimage.__version__
    metadata = {
        "original_features": 2,
        "displayed_dimensions": 2,
        "scaled": True,
        "pca_applied": False,
        "explained_variance_ratio": None,
        "total_variance_explained": None,
        "class_names": ["Class 0", "Class 1"]
    }
elif request["algorithm"] == "gaussian-nb":
    import skimage
    from skimage.measure import find_contours
    from sklearn.preprocessing import StandardScaler
    from confluence_ml.algorithms.classification import fit_gaussian_nb_probability_grid
    X = StandardScaler().fit_transform(X)
    scikit_image_version = skimage.__version__
    metadata = {
        "original_features": 2,
        "displayed_dimensions": 2,
        "scaled": True,
        "pca_applied": False,
        "explained_variance_ratio": None,
        "total_variance_explained": None,
        "class_names": ["Class 0", "Class 1"]
    }
elif request["algorithm"] == "decision-tree":
    import skimage
    from skimage.measure import find_contours
    from sklearn.preprocessing import StandardScaler
    from confluence_ml.algorithms.classification import fit_decision_tree_probability_grid
    X = StandardScaler().fit_transform(X)
    scikit_image_version = skimage.__version__
    metadata = {
        "original_features": 2,
        "displayed_dimensions": 2,
        "scaled": True,
        "pca_applied": False,
        "explained_variance_ratio": None,
        "total_variance_explained": None,
        "class_names": ["Class 0", "Class 1"]
    }
elif request["algorithm"] == "random-forest":
    import skimage
    from skimage.measure import find_contours
    from sklearn.preprocessing import StandardScaler
    from confluence_ml.algorithms.classification import fit_random_forest_probability_grid
    X = StandardScaler().fit_transform(X)
    scikit_image_version = skimage.__version__
    metadata = {
        "original_features": 2,
        "displayed_dimensions": 2,
        "scaled": True,
        "pca_applied": False,
        "explained_variance_ratio": None,
        "total_variance_explained": None,
        "class_names": ["Class 0", "Class 1"]
    }
elif request["algorithm"] == "knn":
    import skimage
    from skimage.measure import find_contours
    from sklearn.preprocessing import StandardScaler
    from confluence_ml.algorithms.classification import fit_knn_probability_grid
    X = StandardScaler().fit_transform(X)
    scikit_image_version = skimage.__version__
    metadata = {
        "original_features": 2, "displayed_dimensions": 2, "scaled": True,
        "pca_applied": False, "explained_variance_ratio": None,
        "total_variance_explained": None, "class_names": ["Class 0", "Class 1"]
    }
elif request["algorithm"] == "kmeans":
    from sklearn.preprocessing import StandardScaler
    from confluence_ml.algorithms.kmeans import fit_kmeans_visualization
    # VisualizationPipeline always standardizes before its 2D branch. K-Means
    # has no second algorithm-specific scale step in this API path.
    X = StandardScaler().fit_transform(X)
    scikit_image_version = None
    metadata = {
        "original_features": 2,
        "displayed_dimensions": 2,
        "scaled": True,
        "pca_applied": False,
        "explained_variance_ratio": None,
        "total_variance_explained": None,
        "class_names": ["Class 0", "Class 1"]
    }
x_min, x_max, y_min, y_max = compute_grid_bounds(X)
xx, yy = generate_meshgrid(
    (x_min, x_max), (y_min, y_max), request["resolution"]
)
if request["algorithm"] == "logistic-regression":
    grid, model = fit_logistic_probability_grid(
        request["hyperparameters"], X, y, xx, yy
    )
    contours = find_contours(grid, level=0.5)
    result = {
        "grid": grid.tolist(),
        "contour_lines": [contour.tolist() for contour in contours],
        "points": {"X": X.tolist(), "y": y.astype(float).tolist()},
        "algorithm": request["algorithm"],
        "cache_hit": False,
        "grid_bounds": {
            "x_min": float(x_min), "x_max": float(x_max),
            "y_min": float(y_min), "y_max": float(y_max)
        },
        "viz_metadata": metadata
    }
elif request["algorithm"] == "gaussian-nb":
    grid, model = fit_gaussian_nb_probability_grid(
        request["hyperparameters"], X, y, xx, yy
    )
    contours = find_contours(grid, level=0.5)
    result = {
        "grid": grid.tolist(),
        "contour_lines": [contour.tolist() for contour in contours],
        "points": {"X": X.tolist(), "y": y.astype(float).tolist()},
        "algorithm": request["algorithm"],
        "cache_hit": False,
        "grid_bounds": {
            "x_min": float(x_min), "x_max": float(x_max),
            "y_min": float(y_min), "y_max": float(y_max)
        },
        "viz_metadata": metadata
    }
elif request["algorithm"] == "decision-tree":
    grid, model = fit_decision_tree_probability_grid(
        request["hyperparameters"], X, y, xx, yy
    )
    contours = find_contours(grid, level=0.5)
    result = {
        "grid": grid.tolist(),
        "contour_lines": [contour.tolist() for contour in contours],
        "points": {"X": X.tolist(), "y": y.astype(float).tolist()},
        "algorithm": request["algorithm"],
        "cache_hit": False,
        "grid_bounds": {
            "x_min": float(x_min), "x_max": float(x_max),
            "y_min": float(y_min), "y_max": float(y_max)
        },
        "viz_metadata": metadata
    }
elif request["algorithm"] == "knn":
    grid, model = fit_knn_probability_grid(
        request["hyperparameters"], X, y, xx, yy
    )
    contours = find_contours(grid, level=0.5)
    result = {
        "grid": grid.tolist(),
        "contour_lines": [contour.tolist() for contour in contours],
        "points": {"X": X.tolist(), "y": y.astype(float).tolist()},
        "algorithm": request["algorithm"], "cache_hit": False,
        "grid_bounds": {"x_min": float(x_min), "x_max": float(x_max), "y_min": float(y_min), "y_max": float(y_max)},
        "viz_metadata": metadata
    }
elif request["algorithm"] == "random-forest":
    grid, model = fit_random_forest_probability_grid(
        request["hyperparameters"], X, y, xx, yy
    )
    contours = find_contours(grid, level=0.5)
    result = {
        "grid": grid.tolist(),
        "contour_lines": [contour.tolist() for contour in contours],
        "points": {"X": X.tolist(), "y": y.astype(float).tolist()},
        "algorithm": request["algorithm"], "cache_hit": False,
        "grid_bounds": {"x_min": float(x_min), "x_max": float(x_max), "y_min": float(y_min), "y_max": float(y_max)},
        "viz_metadata": metadata
    }
else:
    label_grid, metrics = fit_kmeans_visualization(
        X, xx, yy, request["hyperparameters"]["n_clusters"]
    )
    result = {
        "label_grid": label_grid.tolist(),
        "points": {"X": X.tolist(), "y": y.astype(float).tolist()},
        "algorithm": request["algorithm"],
        "metrics": metrics,
        "cache_hit": False,
        "grid_bounds": {
            "x_min": float(x_min), "x_max": float(x_max),
            "y_min": float(y_min), "y_max": float(y_max)
        },
        "viz_metadata": metadata
    }
json.dumps({
    "result": result,
    "provenance": {
        "engine": "Pyodide Web Worker",
        "pyodide_version": "${PYODIDE_VERSION}",
        "python_version": __import__("sys").version.split()[0],
        "scikit_learn_version": sklearn.__version__,
        "numpy_version": np.__version__,
        "scikit_image_version": scikit_image_version,
        "seed": 42,
        "ml_core_sha256": "${CORE_WHEEL_SHA256}"
    }
})
`);
  pyodide.globals.delete("confluence_request_json");
  const output = JSON.parse(resultJson);
  if (canceledRequests.has(requestId)) return;
  sendEvent(requestId, "result", {
    result: output.result,
    provenance: output.provenance,
  });
    return;
  }

self.onmessage = async (event) => {
  const message = event.data || {};
  if (message.type === "capability-probe") {
    if (typeof message.probe_id !== "string" || !/^[a-f0-9-]{16,64}$/.test(message.probe_id)) return;
    const startedAt = performance.now();
    let value = 0x12345678;
    for (let index = 0; index < 20_000; index += 1) value = (Math.imul(value, 1664525) + 1013904223) >>> 0;
    let webassemblyReady = false;
    try {
      webassemblyReady = WebAssembly.validate(new Uint8Array([0, 97, 115, 109, 1, 0, 0, 0]));
    } catch {
      webassemblyReady = false;
    }
    self.postMessage({
      type: "capability-probe-result",
      probe_id: message.probe_id,
      workerReady: true,
      webassemblyReady,
      checksum: value,
      elapsedMs: Math.max(0, Math.round(performance.now() - startedAt)),
    });
    return;
  }

  const { protocol_version: protocolVersion, type, request_id: requestId, sequence, request } = message;
  if (!Number.isInteger(requestId) || requestId < 1) return;
  const validIdentity = (value) => typeof value === "string" && /^[A-Za-z0-9._:-]{1,96}$/.test(value);
  if (!requestContexts.has(requestId)) {
    requestContexts.set(requestId, {
      run_id: validIdentity(message.run_id) ? message.run_id : `worker-run-${requestId}`,
      attempt_id: validIdentity(message.attempt_id) ? message.attempt_id : `worker-attempt-${requestId}`,
    });
  }
  if (protocolVersion !== PROTOCOL_VERSION) {
    sendEvent(requestId, "error", { message: `Unsupported local worker protocol version: ${String(protocolVersion)}.` });
    return;
  }
  if (!Number.isInteger(sequence) || sequence !== 0) {
    sendEvent(requestId, "error", { message: "The local worker request sequence must start at 0." });
    return;
  }
  if (type === "cancel") {
    if (terminalRequests.has(requestId)) return;
    const context = requestContexts.get(requestId);
    if (!context || context.run_id !== message.run_id || context.attempt_id !== message.attempt_id) return;
    sendEvent(requestId, "cancel_requested");
    canceledRequests.add(requestId);
    sendEvent(requestId, "canceled");
    return;
  }
  if (type !== "run" || terminalRequests.has(requestId) || queuedRequests.has(requestId) || requestSequences.has(requestId)) return;
  if (queuedRequests.size >= MAX_IN_FLIGHT_REQUESTS) {
    sendEvent(requestId, "error", { message: "The local worker is at its bounded in-flight request limit." });
    return;
  }

  requestStartedAt.set(requestId, performance.now());
  // Pyodide exposes one mutable Python global namespace and isn't safe to run
  // independent experiments concurrently. Keep a small FIFO so each request
  // owns its globals until the corresponding result has been serialized.
  queuedRequests.add(requestId);
  sendEvent(requestId, "queued", { message: "Experiment accepted in the local worker queue." });
  const currentRun = runQueue.then(async () => {
    try {
      if (terminalRequests.has(requestId)) return;
      sendEvent(requestId, "started");
      await run(requestId, request);
    } catch (error) {
      sendEvent(requestId, "error", {
        message: error instanceof Error ? error.message : String(error),
      });
    } finally {
      queuedRequests.delete(requestId);
    }
  });
  runQueue = currentRun.catch(() => {});
  await currentRun;
};
