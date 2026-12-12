const CLASSIFIERS = new Set([
  "logistic-regression", "knn", "decision-tree", "rbf-svm", "linear-svm", "poly-svm",
  "random-forest", "extra-trees", "adaboost", "gradient-boosting", "gaussian-nb",
  "qda", "gp-classifier", "perceptron", "mlp",
]);
const REGRESSORS = new Set([
  "linear-regression", "ridge", "lasso", "elastic-net", "decision-tree-regressor",
  "random-forest-regressor", "gradient-boosting-regressor", "svr-linear", "svr-rbf",
  "svr-poly", "knn-regressor", "gaussian-process-regressor", "mlp-regressor",
]);
const BUILTIN_CLASSIFICATION_DATASETS = new Set([
  "blobs", "blobs-3class", "blobs-4class", "moons", "circles", "spirals", "xor",
  "linearly-separable", "checkerboard", "iris", "wine", "breast-cancer",
]);
const REGRESSION_DATASETS = new Set(["sine", "diabetes", "diabetes-full"]);
const CLASSIFIER_PARAMETERS = {
  "logistic-regression": ["C"], knn: ["n_neighbors"], "decision-tree": ["max_depth"],
  "rbf-svm": ["C"], "linear-svm": ["C"], "poly-svm": ["C", "degree"],
  "random-forest": ["n_estimators"], "extra-trees": ["n_estimators"],
  adaboost: ["n_estimators"], "gradient-boosting": ["n_estimators"],
  "gaussian-nb": ["var_smoothing"], qda: ["reg_param"],
  "gp-classifier": ["length_scale"], perceptron: ["alpha"], mlp: ["hidden_layer_sizes"],
};
const REGRESSOR_PARAMETERS = {
  "linear-regression": [], ridge: ["alpha"], lasso: ["alpha"], "elastic-net": ["alpha", "l1_ratio"],
  "decision-tree-regressor": ["max_depth"], "random-forest-regressor": ["n_estimators"],
  "gradient-boosting-regressor": ["n_estimators"], "svr-linear": ["C"], "svr-rbf": ["C"],
  "svr-poly": ["C", "degree"], "knn-regressor": ["n_neighbors"],
  "gaussian-process-regressor": ["alpha"], "mlp-regressor": ["hidden_layer_sizes"],
};

function pythonNumber(value) {
  if (typeof value !== "number" || !Number.isFinite(value)) throw new TypeError("Python export parameters must be finite numbers.");
  return Object.is(value, -0) ? "0" : String(value);
}

function pythonParams(values, allowed) {
  const params = Object.fromEntries(allowed.filter((key) => values[key] !== undefined).map((key) => [key, pythonNumber(values[key])]));
  if (Object.keys(params).length === 0) return "{}";
  return `{${Object.entries(params).map(([key, value]) => `${JSON.stringify(key)}: ${value}`).join(", ")}}`;
}

export function generateLocalPythonCode({ algorithm, datasetName, hyperparameters, noise, nSamples, resolution }) {
  if (typeof algorithm !== "string" || typeof datasetName !== "string"
    || !hyperparameters || typeof hyperparameters !== "object" || Array.isArray(hyperparameters)
    || !Number.isInteger(nSamples) || nSamples < 10 || nSamples > 1000
    || !Number.isInteger(resolution) || resolution < 10 || resolution > 120
    || typeof noise !== "number" || !Number.isFinite(noise) || noise < 0 || noise > 5) {
    return { supported: false, reason: "The current code configuration is outside the local export limits." };
  }

  if (CLASSIFIERS.has(algorithm) && BUILTIN_CLASSIFICATION_DATASETS.has(datasetName)) {
    const params = pythonParams(hyperparameters, CLASSIFIER_PARAMETERS[algorithm]);
    return {
      supported: true,
      language: "python",
      code: `# Recreate the seeded classification visualization with Confluence's shared Python core.
# From the repository root, install it with: python -m pip install -e packages/ml-core
from confluence_ml.datasets.visualization import generate_builtin_dataset
from confluence_ml.algorithms.classification import run_uploaded_classification_visualization, SYNTHETIC_SCALE_SENSITIVE_CLASSIFIERS

dataset_name = ${JSON.stringify(datasetName)}
n_samples = ${nSamples}
noise = ${pythonNumber(noise)}
resolution = ${resolution}
algorithm = ${JSON.stringify(algorithm)}
hyperparameters = ${params}

X, y = generate_builtin_dataset(dataset_name, n_samples=n_samples, noise=noise)
result = run_uploaded_classification_visualization(
    X, y, algorithm, hyperparameters, resolution,
    apply_algorithm_scaling=algorithm in SYNTHETIC_SCALE_SENSITIVE_CLASSIFIERS,
)
print(f"Generated {len(result['grid'])} × {len(result['grid'][0])} classification surface for {algorithm}.")

# This reproduces the local training and display pipeline. It is not held-out performance.
`,
    };
  }

  if (REGRESSORS.has(algorithm) && REGRESSION_DATASETS.has(datasetName)) {
    const params = pythonParams(hyperparameters, REGRESSOR_PARAMETERS[algorithm]);
    const effectiveSamples = datasetName === "sine" ? nSamples : Math.min(442, nSamples);
    const effectiveNoise = datasetName === "sine" ? noise : 0;
    return {
      supported: true,
      language: "python",
      code: `# Recreate the seeded regression visualization with Confluence's shared Python core.
# From the repository root, install it with: python -m pip install -e packages/ml-core
from confluence_ml.datasets.regression import make_regression_dataset
from confluence_ml.algorithms.regression import fit_regression_grid, prepare_regression_visualization_features
from confluence_ml.grid import compute_grid_bounds, generate_meshgrid

dataset_name = ${JSON.stringify(datasetName)}
n_samples = ${effectiveSamples}
noise = ${pythonNumber(effectiveNoise)}
resolution = ${resolution}
algorithm = ${JSON.stringify(algorithm)}
hyperparameters = ${params}

X, y = make_regression_dataset(dataset_name, n_samples=n_samples, noise=noise)
X_2d, metadata = prepare_regression_visualization_features(X, algorithm, dataset_name)
bounds = compute_grid_bounds(X_2d)
xx, yy = generate_meshgrid((bounds[0], bounds[1]), (bounds[2], bounds[3]), resolution)
grid, uncertainty_grid = fit_regression_grid(algorithm, hyperparameters, X_2d, y, xx, yy, return_uncertainty=True)
print(f"Generated {grid.shape[0]} × {grid.shape[1]} regression surface for {algorithm}.")
if uncertainty_grid is not None:
    print("The uncertainty grid contains the estimator's posterior standard deviation; it is not a calibrated coverage guarantee.")

# This reproduces the local training and display pipeline. It is not held-out performance.
`,
    };
  }

  return { supported: false, reason: "Local Python export supports the shared seeded classification and regression datasets. Choose the server generator explicitly for other algorithms or datasets." };
}
