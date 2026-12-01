/* A narrow, fixed-command worker. It never accepts or evaluates user Python. */
const PYODIDE_VERSION = "0.27.7";
const INDEX_URL = `https://cdn.jsdelivr.net/pyodide/v${PYODIDE_VERSION}/full/`;
const CORE_WHEEL_URL = "/ml-core/v0.1.18/confluence_ml_core-0.1.18-py3-none-any.whl";
const CORE_WHEEL_SHA256 = "a818ec2e5b9555480c69ca9717366f4dc6b5895545f78f02354e7788e2ad9101";
const MAX_SAMPLES = 1000;
const MAX_RESOLUTION = 120;
const MAX_KNN_DISTANCE_FEATURE_OPS = 15_000_000;
const MAX_SVR_PREDICTION_FEATURE_OPS = 15_000_000;
const PROTOCOL_VERSION = 1;
let runtimePromise;
const loadedPackages = new Set();
const requestSequences = new Map();
const terminalRequests = new Set();
const canceledRequests = new Set();
const queuedRequests = new Set();
const MAX_IN_FLIGHT_REQUESTS = 2;
let runQueue = Promise.resolve();
const TERMINAL_REQUEST_HISTORY = 256;

function sendEvent(requestId, type, payload = {}) {
  if (terminalRequests.has(requestId)) return;
  const sequence = (requestSequences.get(requestId) ?? 0) + 1;
  requestSequences.set(requestId, sequence);
  self.postMessage({ protocol_version: PROTOCOL_VERSION, type, request_id: requestId, sequence, ...payload });
  if (["result", "error", "canceled"].includes(type)) {
    terminalRequests.add(requestId);
    requestSequences.delete(requestId);
    canceledRequests.delete(requestId);
    if (terminalRequests.size > TERMINAL_REQUEST_HISTORY) {
      const oldest = terminalRequests.values().next().value;
      terminalRequests.delete(oldest);
    }
  }
}

function sendProgress(requestId, message) {
  if (!canceledRequests.has(requestId)) sendEvent(requestId, "progress", { message });
}

function validate(request) {
  if (!request || Object.getPrototypeOf(request) !== Object.prototype) {
    throw new Error("The local preview request must be a plain object.");
  }
  const requestKeys = Object.keys(request);
  const operation = request.operation ?? "visualization";
  const allowedKeys = operation === "uploaded-classification"
    ? ["operation", "algorithm", "hyperparameters", "X", "y", "class_names", "resolution"]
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
    : operation === "regression"
      ? ["operation", "algorithm", "dataset_name", "hyperparameters", "noise", "n_samples", "resolution"]
      : ["algorithm", "dataset_name", "hyperparameters", "noise", "n_samples", "resolution"];
  if (requestKeys.some((key) => !allowedKeys.includes(key))) {
    throw new Error("The local preview request contains unsupported fields.");
  }
  if (operation === "uploaded-classification") {
    if (!["logistic-regression", "gaussian-nb", "decision-tree", "knn", "random-forest"].includes(request.algorithm)) throw new Error("Choose one of the five reviewed local classifiers.");
    if (!Array.isArray(request.X) || request.X.length < 10 || request.X.length > MAX_SAMPLES
      || request.X.some((row) => !Array.isArray(row) || row.length !== 2 || row.some((value) => !Number.isFinite(value)))) {
      throw new Error("Mapped local input must contain 10 to 1,000 complete rows and exactly two finite numeric features.");
    }
    if (!Array.isArray(request.y) || request.y.length !== request.X.length
      || request.y.some((value) => !Number.isInteger(value) || value < 0 || value > 9)
      || new Set(request.y).size < 2 || new Set(request.y).size > 10) throw new Error("The mapped target must contain 2 to 10 integer-coded classes.");
    if (!Array.isArray(request.class_names) || request.class_names.length !== new Set(request.y).size
      || request.class_names.some((name) => typeof name !== "string" || name.length < 1 || name.length > 128)) throw new Error("Provide a bounded label for each encoded target class.");
    if (!Number.isInteger(request.resolution) || request.resolution < 20 || request.resolution > MAX_RESOLUTION) throw new Error("Choose a local grid resolution between 20 and 120.");
    if (!request.hyperparameters || Object.getPrototypeOf(request.hyperparameters) !== Object.prototype) throw new Error("Classifier parameters must be a plain object.");
    const keys = request.algorithm === "logistic-regression" ? ["C"] : request.algorithm === "gaussian-nb" ? ["var_smoothing"]
      : request.algorithm === "decision-tree" ? ["max_depth"] : request.algorithm === "knn" ? ["n_neighbors"] : ["n_estimators"];
    if (Object.keys(request.hyperparameters).some((key) => !keys.includes(key))) throw new Error("The classifier received an unsupported parameter.");
    if (request.algorithm === "knn" && (!Number.isInteger(request.hyperparameters.n_neighbors ?? 5) || (request.hyperparameters.n_neighbors ?? 5) < 1 || (request.hyperparameters.n_neighbors ?? 5) >= request.X.length)) throw new Error("KNN neighbors must be positive and lower than the uploaded row count.");
    if (request.algorithm === "decision-tree" && (!Number.isInteger(request.hyperparameters.max_depth ?? 5) || (request.hyperparameters.max_depth ?? 5) < 1 || (request.hyperparameters.max_depth ?? 5) > 20)) throw new Error("Tree depth must be from 1 to 20.");
    if (request.algorithm === "random-forest" && (!Number.isInteger(request.hyperparameters.n_estimators ?? 100) || (request.hyperparameters.n_estimators ?? 100) < 1 || (request.hyperparameters.n_estimators ?? 100) > 100)) throw new Error("Forest size must be from 1 to 100.");
    if (request.algorithm === "logistic-regression" && (!Number.isFinite(request.hyperparameters.C ?? 1) || (request.hyperparameters.C ?? 1) <= 0 || (request.hyperparameters.C ?? 1) > 10000)) throw new Error("Logistic-regression C must be finite and between 0 and 10,000.");
    if (request.algorithm === "gaussian-nb" && (!Number.isFinite(request.hyperparameters.var_smoothing ?? 1e-9) || (request.hyperparameters.var_smoothing ?? 1e-9) < 0 || (request.hyperparameters.var_smoothing ?? 1e-9) > 1)) throw new Error("Gaussian Naive Bayes var_smoothing must be between 0 and 1.");
    return { ...request, operation, X: request.X.map((row) => [...row]), y: [...request.y], class_names: [...request.class_names], hyperparameters: { ...request.hyperparameters } };
  }
  if (operation === "autopsy") {
    if (request.dataset_name !== "blobs" || !["logistic-regression", "gaussian-nb", "decision-tree", "knn", "random-forest"].includes(request.algorithm)) {
      throw new Error("Local Model Autopsy supports the built-in blobs dataset with Logistic Regression, Gaussian Naive Bayes, Decision Tree, KNN or Random Forest.");
    }
    if (!request.hyperparameters || Object.getPrototypeOf(request.hyperparameters) !== Object.prototype) {
      throw new Error("Model Autopsy hyperparameters must be a plain object.");
    }
    const keys = request.algorithm === "logistic-regression" ? ["C"]
      : request.algorithm === "gaussian-nb" ? ["var_smoothing"]
        : request.algorithm === "decision-tree" ? ["max_depth"]
          : request.algorithm === "knn" ? ["n_neighbors"] : ["n_estimators"];
    if (Object.keys(request.hyperparameters).some((key) => !keys.includes(key))) {
      throw new Error("Model Autopsy received an unsupported hyperparameter.");
    }
    if (!Number.isInteger(request.n_samples) || request.n_samples < 10 || request.n_samples > MAX_SAMPLES) {
      throw new Error(`Choose between 10 and ${MAX_SAMPLES} samples for local Model Autopsy.`);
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
    return { ...request, operation, dataset_name: "blobs" };
  }
  if (operation === "permutation") {
    const supported = ["logistic-regression", "gaussian-nb", "decision-tree", "knn", "random-forest"];
    if (request.dataset_name !== "blobs" || !supported.includes(request.algorithm)) {
      throw new Error("Local permutation importance supports the built-in blobs dataset with Logistic Regression, Gaussian Naive Bayes, Decision Tree, KNN or Random Forest.");
    }
    const keys = request.algorithm === "logistic-regression" ? ["C"]
      : request.algorithm === "gaussian-nb" ? ["var_smoothing"]
        : request.algorithm === "decision-tree" ? ["max_depth"]
          : request.algorithm === "knn" ? ["n_neighbors"] : ["n_estimators"];
    if (!request.hyperparameters || Object.getPrototypeOf(request.hyperparameters) !== Object.prototype
      || Object.keys(request.hyperparameters).some((key) => !keys.includes(key))) {
      throw new Error("Local permutation importance received unsupported hyperparameters.");
    }
    if (!Number.isInteger(request.n_samples) || request.n_samples < 12 || request.n_samples > MAX_SAMPLES) {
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
    return { ...request, operation, dataset_name: "blobs" };
  }
  if (operation === "calibration") {
    const supported = ["logistic-regression", "gaussian-nb", "decision-tree", "knn", "random-forest"];
    if (request.dataset_name !== "blobs" || !supported.includes(request.algorithm)) {
      throw new Error("Local calibration diagnostics support the built-in binary blobs dataset with Logistic Regression, Gaussian Naive Bayes, Decision Tree, KNN or Random Forest.");
    }
    const keys = request.algorithm === "logistic-regression" ? ["C"]
      : request.algorithm === "gaussian-nb" ? ["var_smoothing"]
        : request.algorithm === "decision-tree" ? ["max_depth"]
          : request.algorithm === "knn" ? ["n_neighbors"] : ["n_estimators"];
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
    return { ...request, operation, dataset_name: "blobs" };
  }
  if (operation === "fairness") {
    const supported = ["logistic-regression", "gaussian-nb", "decision-tree", "knn", "random-forest"];
    if (request.dataset_name !== "blobs" || !supported.includes(request.algorithm)) {
      throw new Error("Local subgroup diagnostics support the built-in blobs dataset with Logistic Regression, Gaussian Naive Bayes, Decision Tree, KNN or Random Forest.");
    }
    const keys = request.algorithm === "logistic-regression" ? ["C"]
      : request.algorithm === "gaussian-nb" ? ["var_smoothing"]
        : request.algorithm === "decision-tree" ? ["max_depth"]
          : request.algorithm === "knn" ? ["n_neighbors"] : ["n_estimators"];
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
    return { ...request, operation, dataset_name: "blobs" };
  }
  if (operation === "robustness") {
    const supported = ["logistic-regression", "gaussian-nb", "decision-tree", "knn", "random-forest"];
    if (request.dataset_name !== "blobs" || !supported.includes(request.algorithm)) {
      throw new Error("Local robustness diagnostics support the built-in blobs dataset with Logistic Regression, Gaussian Naive Bayes, Decision Tree, KNN or Random Forest.");
    }
    const keys = request.algorithm === "logistic-regression" ? ["C"]
      : request.algorithm === "gaussian-nb" ? ["var_smoothing"]
        : request.algorithm === "decision-tree" ? ["max_depth"]
          : request.algorithm === "knn" ? ["n_neighbors"] : ["n_estimators"];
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
    return { ...request, operation, dataset_name: "blobs" };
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
  if (operation === "regression") {
    if (request.dataset_name !== "sine" || !["linear-regression", "ridge", "lasso", "elastic-net", "svr-linear", "svr-rbf", "svr-poly", "decision-tree-regressor"].includes(request.algorithm)) {
      throw new Error("The local regression preview supports Linear Regression, Ridge, Lasso, ElasticNet, linear/RBF/polynomial SVR or Decision Tree Regressor with the built-in sine dataset only.");
    }
    const allowedHyperparameters = ["ridge", "lasso"].includes(request.algorithm) ? ["alpha"] : request.algorithm === "elastic-net" ? ["alpha", "l1_ratio"] : request.algorithm === "svr-poly" ? ["C", "degree"] : ["svr-linear", "svr-rbf"].includes(request.algorithm) ? ["C"] : request.algorithm === "decision-tree-regressor" ? ["max_depth"] : [];
    if (!request.hyperparameters || Object.getPrototypeOf(request.hyperparameters) !== Object.prototype || Object.keys(request.hyperparameters).some((key) => !allowedHyperparameters.includes(key))) {
      throw new Error(request.algorithm === "ridge" ? "The local Ridge preview accepts only alpha." : request.algorithm === "lasso" ? "The local Lasso preview accepts only alpha." : request.algorithm === "elastic-net" ? "The local ElasticNet preview accepts only alpha and l1_ratio." : request.algorithm === "svr-poly" ? "The local polynomial SVR preview accepts only C and degree." : ["svr-linear", "svr-rbf"].includes(request.algorithm) ? "The local SVR preview accepts only C." : request.algorithm === "decision-tree-regressor" ? "The local Decision Tree Regressor preview accepts only max_depth." : "The local linear-regression preview does not accept hyperparameters.");
    }
    const alpha = request.hyperparameters.alpha ?? 1;
    if (request.algorithm === "ridge" && (!Number.isFinite(alpha) || alpha <= 0 || alpha > 100)) throw new Error("Ridge alpha must be finite and greater than 0 and at most 100.");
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
    if (!Number.isInteger(request.resolution) || request.resolution < 10 || request.resolution > MAX_RESOLUTION) {
      throw new Error(`Choose a grid resolution between 10 and ${MAX_RESOLUTION}.`);
    }
    if (!Number.isFinite(request.noise) || request.noise < 0 || request.noise > 5) {
      throw new Error("Noise must be between 0 and 5.");
    }
    if (["svr-linear", "svr-rbf", "svr-poly"].includes(request.algorithm) && request.n_samples * request.resolution * request.resolution * 2 > MAX_SVR_PREDICTION_FEATURE_OPS) {
      throw new Error("SVR preview exceeds the local prediction-work budget; reduce samples or grid resolution.");
    }
    const hyperparameters = ["ridge", "lasso"].includes(request.algorithm) ? { alpha } : request.algorithm === "elastic-net" ? { alpha, l1_ratio: l1Ratio } : request.algorithm === "svr-linear" || request.algorithm === "svr-rbf" ? { C: c } : request.algorithm === "svr-poly" ? { C: c, degree } : request.algorithm === "decision-tree-regressor" ? { max_depth: maxDepth } : {};
    return { ...request, operation, dataset_name: "sine", hyperparameters };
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
      sendProgress(requestId, "Loading pinned Pyodide runtime assets from jsDelivr…");
      importScripts(`${INDEX_URL}pyodide.js`);
      const pyodide = await self.loadPyodide({ indexURL: INDEX_URL });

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
  const required = ["kmeans", "autopsy", "permutation", "calibration", "fairness", "robustness", "pipeline", "regression"].includes(algorithm) ? ["scikit-learn"] : ["scikit-learn", "scikit-image"];
  const missing = required.filter((name) => !loadedPackages.has(name));
  if (!missing.length) return;
  sendProgress(requestId, `Loading required local packages: ${missing.join(", ")}…`);
  await pyodide.loadPackage(missing);
  for (const name of missing) loadedPackages.add(name);
}

async function run(requestId, rawRequest) {
  const request = validate(rawRequest);
  const pyodide = await getRuntime(requestId);
  await ensurePackages(pyodide, requestId, ["autopsy", "permutation", "calibration", "fairness", "robustness", "pipeline", "uploaded-classification"].includes(request.operation) ? request.operation : request.operation === "regression" ? "regression" : request.algorithm);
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
    "contour_lines": [contour.tolist() for contour in find_contours(grid, level=0.5)],
    "points": {"X": output["points_x"], "y": output["points_y"]},
    "algorithm": request["algorithm"], "cache_hit": False,
    "grid_bounds": output["grid_bounds"],
    "viz_metadata": {**output["viz_metadata"], "class_names": request["class_names"]}}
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
    sendProgress(requestId, "Generating the seeded dataset and fitting on the training split locally…");
    pyodide.globals.set("confluence_request_json", JSON.stringify(request));
    const resultJson = await pyodide.runPythonAsync(`
import json
import numpy as np
import sklearn
from confluence_ml.datasets.synthetic import make_blobs_dataset
from confluence_ml.algorithms.autopsy import build_failure_autopsy
from confluence_ml.algorithms.classification import build_autopsy_classifier

request = json.loads(confluence_request_json)
X, y = make_blobs_dataset(n_samples=request["n_samples"], noise=request["noise"], n_classes=2)
estimator = build_autopsy_classifier(request["algorithm"], request["hyperparameters"])
result = build_failure_autopsy(
    estimator, X, y, ["Feature 1", "Feature 2"],
    algorithm=request["algorithm"], hyperparameters=request["hyperparameters"],
    dataset_name=request["dataset_name"], noise=request["noise"], n_samples=len(X),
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
  if (request.operation === "permutation") {
    sendProgress(requestId, `Fitting ${request.algorithm} on the stratified training rows and shuffling held-out features locally…`);
    pyodide.globals.set("confluence_request_json", JSON.stringify(request));
    const resultJson = await pyodide.runPythonAsync(`
import json
from confluence_ml.datasets.synthetic import make_blobs_dataset
from confluence_ml.algorithms.classification import build_autopsy_classifier
from confluence_ml.algorithms.permutation import held_out_permutation_importance

request = json.loads(confluence_request_json)
X, y = make_blobs_dataset(n_samples=request["n_samples"], noise=request["noise"], n_classes=2)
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
  if (request.operation === "calibration") {
    sendProgress(requestId, `Fitting ${request.algorithm} on training rows and measuring raw probabilities on the untouched holdout…`);
    pyodide.globals.set("confluence_request_json", JSON.stringify(request));
    const resultJson = await pyodide.runPythonAsync(`
import json
from confluence_ml.datasets.synthetic import make_blobs_dataset
from confluence_ml.algorithms.classification import build_autopsy_classifier
from confluence_ml.algorithms.calibration import held_out_calibration_diagnostics

request = json.loads(confluence_request_json)
X, y = make_blobs_dataset(n_samples=request["n_samples"], noise=request["noise"], n_classes=2)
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
  if (request.operation === "fairness") {
    sendProgress(requestId, `Fitting ${request.algorithm} on a stratified training split and measuring user-selected feature slices on the holdout…`);
    pyodide.globals.set("confluence_request_json", JSON.stringify(request));
    const resultJson = await pyodide.runPythonAsync(`
import json
from confluence_ml.datasets.synthetic import make_blobs_dataset
from confluence_ml.algorithms.classification import build_autopsy_classifier
from confluence_ml.algorithms.fairness import held_out_group_diagnostics

request = json.loads(confluence_request_json)
X, y = make_blobs_dataset(n_samples=request["n_samples"], noise=request["noise"], n_classes=2)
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
from confluence_ml.datasets.synthetic import make_blobs_dataset
from confluence_ml.algorithms.classification import build_autopsy_classifier
from confluence_ml.algorithms.robustness import held_out_shift_diagnostics

request = json.loads(confluence_request_json)
X, y = make_blobs_dataset(n_samples=request["n_samples"], noise=request["noise"], n_classes=2)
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
    sendProgress(requestId, "Generating seeded sine data, standardizing the two input features and fitting linear regression locally…");
    pyodide.globals.set("confluence_request_json", JSON.stringify(request));
    const resultJson = await pyodide.runPythonAsync(`
import json
from confluence_ml.datasets.regression import make_sine_regression_dataset
from confluence_ml.algorithms.regression import fit_regression_grid, prepare_regression_visualization_features
from confluence_ml.grid import compute_grid_bounds, generate_meshgrid

request = json.loads(confluence_request_json)
X, y = make_sine_regression_dataset(n_samples=request["n_samples"], noise=request["noise"])
X_2d, metadata = prepare_regression_visualization_features(X)
bounds = compute_grid_bounds(X_2d)
xx, yy = generate_meshgrid((bounds[0], bounds[1]), (bounds[2], bounds[3]), request["resolution"])
grid = fit_regression_grid(request["algorithm"], request["hyperparameters"], X_2d, y, xx, yy)
json.dumps({
    "grid": grid.tolist(),
    "uncertainty_grid": None,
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
}

self.onmessage = async (event) => {
  const { protocol_version: protocolVersion, type, request_id: requestId, sequence, request } = event.data || {};
  if (!Number.isInteger(requestId) || requestId < 1) return;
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
    canceledRequests.add(requestId);
    sendEvent(requestId, "canceled");
    return;
  }
  if (type !== "run" || terminalRequests.has(requestId) || queuedRequests.has(requestId) || requestSequences.has(requestId)) return;
  if (queuedRequests.size >= MAX_IN_FLIGHT_REQUESTS) {
    sendEvent(requestId, "error", { message: "The local worker is at its bounded in-flight request limit." });
    return;
  }

  // Pyodide exposes one mutable Python global namespace and isn't safe to run
  // independent experiments concurrently. Keep a small FIFO so each request
  // owns its globals until the corresponding result has been serialized.
  queuedRequests.add(requestId);
  const currentRun = runQueue.then(async () => {
    try {
      if (terminalRequests.has(requestId)) return;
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
