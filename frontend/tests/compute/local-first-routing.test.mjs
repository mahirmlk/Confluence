import assert from "node:assert/strict";
import test from "node:test";
import { isLocalFirstCandidate, localFirstRunLimitReason, localRegressionEvaluationLimitReason, localClassificationCoefficientsLimitReason, localClassificationCrossValidationLimitReason, localClassificationLearningCurveLimitReason, localCustomPointsLimitReason, localAutopsyLimitReason, localSyntheticAutopsyLimitReason, supportsLocalFirstRun, supportsLocalHeldoutMetrics, supportsLocalUploadedClassification, localUploadedClassificationLimitReason, supportsLocalUploadedHoldout, supportsLocalUploadedCalibration, supportsLocalUploadedFairness, supportsLocalUploadedRobustness, supportsLocalUploadedPermutationImportance, supportsLocalPermutationImportance, supportsLocalCalibration, supportsLocalFairness, supportsLocalRobustness } from "../../src/lib/compute/local-first-routing.ts";
import { LOCAL_AUTOPSY_CLASSIFIERS, LOCAL_AUTOPSY_STANDARDIZED_CLASSIFIERS, LOCAL_CLASSIFIER_ALGORITHMS, localAutopsyUsesStandardScaling, localClassifierBudget, localClassifierParameterError, localClassifierParameterKeys } from "../../src/lib/compute/local-classifier-capabilities.ts";
import { LOCAL_BUILTIN_CLASSIFICATION_CAPABILITIES, LOCAL_DIM_REDUCTION_DATASET_CAPABILITIES, LOCAL_DIM_REDUCTION_DATASETS, LOCAL_LDA_DATASETS, isLocalBuiltinClassificationDataset, isLocalDimReductionDataset, localBuiltin2dDatasetCapability, supportsLocalLdaDataset } from "../../src/lib/compute/local-dataset-capabilities.ts";

test("classifier capability registry covers worker and diagnostic contracts with bounded dataset budgets", () => {
  assert.equal(LOCAL_CLASSIFIER_ALGORITHMS.length, 15);
  assert.equal(new Set(LOCAL_CLASSIFIER_ALGORITHMS).size, 15);
  assert.equal(LOCAL_AUTOPSY_CLASSIFIERS.length, 13);
  assert.equal(LOCAL_AUTOPSY_CLASSIFIERS.includes("gp-classifier"), false);
  assert.equal(LOCAL_AUTOPSY_CLASSIFIERS.includes("mlp"), false);
  assert.deepEqual(localClassifierParameterKeys("poly-svm"), ["C", "degree"]);
  assert.deepEqual(LOCAL_AUTOPSY_STANDARDIZED_CLASSIFIERS, ["logistic-regression", "knn", "linear-svm", "rbf-svm", "poly-svm", "perceptron"]);
  assert.equal(localAutopsyUsesStandardScaling("logistic-regression"), true);
  assert.equal(localAutopsyUsesStandardScaling("decision-tree"), false);
  assert.equal(localClassifierParameterError("logistic-regression", { C: 0.01 }), null);
  assert.notEqual(localClassifierParameterError("logistic-regression", { C: 0 }), null);
  assert.notEqual(localClassifierParameterError("poly-svm", { C: 1, degree: 5.5 }), null);
  assert.notEqual(localClassifierParameterError("knn", { n_neighbors: 10 }, { rowCount: 10 }), null);
  assert.notEqual(localClassifierParameterError("random-forest", {}, { requireExplicit: true }), null);
  assert.equal(localClassifierParameterKeys("unregistered-model"), null);
  assert.deepEqual(localClassifierBudget("random-forest", "uploaded-csv"), { rows: 400, grid: 60, classes: 10 });
  assert.deepEqual(localClassifierBudget("random-forest", "blobs"), { rows: 1000, grid: 120, classes: 10 });
  assert.deepEqual(localClassifierBudget("logistic-regression", "uploaded-csv"), { rows: 1000, grid: 120, classes: 10 });
  assert.equal(localClassifierBudget("unsupported", "blobs"), null);
});

test("local embedding routes and snapshots share the bounded built-in dataset catalog", () => {
  assert.equal(LOCAL_DIM_REDUCTION_DATASETS.length, 12);
  assert.equal(new Set(LOCAL_DIM_REDUCTION_DATASETS).size, 12);
  assert.ok(LOCAL_LDA_DATASETS.every((dataset) => isLocalDimReductionDataset(dataset)));
  assert.equal(LOCAL_LDA_DATASETS.length, 4);
  assert.equal(LOCAL_DIM_REDUCTION_DATASET_CAPABILITIES.xor.classCount, 2);
  assert.match(LOCAL_DIM_REDUCTION_DATASET_CAPABILITIES.xor.generatorParameter, /variance, not its standard deviation/u);
  assert.match(LOCAL_DIM_REDUCTION_DATASET_CAPABILITIES["linearly-separable"].generatorParameter, /without changing labels/u);
  assert.equal(localBuiltin2dDatasetCapability("missing"), null);
  assert.equal(supportsLocalLdaDataset("iris"), true);
  assert.equal(supportsLocalLdaDataset("moons"), false);
  assert.equal(isLocalDimReductionDataset("unverified-upload"), false);
});

const selection = (overrides = {}) => ({
  family: "classification",
  algorithm: "logistic-regression",
  datasetName: "blobs",
  dataSource: "synthetic",
  hasUploadedDataset: false,
  hasCustomDataset: false,
  nSamples: 200,
  resolution: 80,
  noise: 0.2,
  hyperparameters: { C: 1 },
  ...overrides,
});

test("bounds local classification learning curves to seeded data and affordable reviewed classifiers", () => {
  assert.equal(localClassificationLearningCurveLimitReason(selection()), null);
  assert.equal(localClassificationLearningCurveLimitReason(selection({ datasetName: "blobs-4class", nSamples: 20 })), null);
  assert.match(localClassificationLearningCurveLimitReason(selection({ datasetName: "blobs-4class", nSamples: 19 })), /five rows per class/u);
  assert.match(localClassificationLearningCurveLimitReason(selection({ algorithm: "mlp", hyperparameters: { hidden_layer_sizes: 32 } })), /13 reviewed classifiers/u);
  assert.match(localClassificationLearningCurveLimitReason(selection({ algorithm: "rbf-svm", nSamples: 121 })), /120 rows/u);
  assert.match(localClassificationLearningCurveLimitReason(selection({ algorithm: "random-forest", hyperparameters: { n_estimators: 20 }, nSamples: 251 })), /250 rows/u);
  assert.match(localClassificationLearningCurveLimitReason(selection({ algorithm: "extra-trees", hyperparameters: { n_estimators: 20 }, nSamples: 101 })), /100 rows/u);
  assert.match(localClassificationLearningCurveLimitReason(selection({ datasetName: "iris" })), /no local worker route/u);
});

test("bounds hand-drawn local classifier runs by sample balance and uploaded-worker budgets", () => {
  const input = { algorithm: "logistic-regression", hyperparameters: { C: 1 }, rowCount: 10, resolution: 40, classCounts: [5, 5] };
  assert.equal(localCustomPointsLimitReason(input), null);
  assert.match(localCustomPointsLimitReason({ ...input, rowCount: 9, classCounts: [5, 4] }), /at least 10 points/u);
  assert.match(localCustomPointsLimitReason({ ...input, classCounts: [8, 2, 0] }), /both classes/u);
  assert.match(localCustomPointsLimitReason({ ...input, classCounts: [9, 1] }), /at least two/u);
  assert.match(localCustomPointsLimitReason({ ...input, algorithm: "random-forest", hyperparameters: { n_estimators: 100 }, rowCount: 401 }), /at most 400 complete rows/u);
});

test("bounds local classification fold surfaces and repeat fits", () => {
  assert.equal(localClassificationCrossValidationLimitReason(selection()), null);
  assert.equal(localClassificationCrossValidationLimitReason(selection({ datasetName: "blobs-4class", nSamples: 20 })), null);
  assert.match(localClassificationCrossValidationLimitReason(selection({ datasetName: "blobs-4class", nSamples: 19 })), /at least 5 rows per class/u);
  assert.match(localClassificationCrossValidationLimitReason(selection(), 11), /3 to 10 folds/u);
  assert.match(localClassificationCrossValidationLimitReason(selection({ algorithm: "mlp", hyperparameters: { hidden_layer_sizes: 32 } })), /13 reviewed classifiers/u);
  assert.match(localClassificationCrossValidationLimitReason(selection({ algorithm: "rbf-svm", nSamples: 121 })), /120 rows/u);
  assert.match(localClassificationCrossValidationLimitReason(selection({ algorithm: "random-forest", hyperparameters: { n_estimators: 26 } })), /25 estimators/u);
  assert.match(localClassificationCrossValidationLimitReason(selection({ algorithm: "knn", nSamples: 20, hyperparameters: { n_neighbors: 17 } })), /smallest local cross-validation training fold/u);
});

test("routes coefficient summaries only for bounded local synthetic classifier inputs", () => {
  assert.equal(localClassificationCoefficientsLimitReason(selection()), null);
  assert.equal(localClassificationCoefficientsLimitReason(selection({ algorithm: "gp-classifier", nSamples: 30, hyperparameters: { length_scale: 1 } })), null);
  assert.match(localClassificationCoefficientsLimitReason(selection({ algorithm: "gp-classifier", nSamples: 31, hyperparameters: { length_scale: 1 } })), /30 complete rows/u);
  assert.match(localClassificationCoefficientsLimitReason(selection({ algorithm: "mlp", nSamples: 251, hyperparameters: { hidden_layer_sizes: 100 } })), /250 complete rows/u);
  assert.match(localClassificationCoefficientsLimitReason(selection({ algorithm: "qda", nSamples: 10, hyperparameters: { reg_param: 0.01 } })), /five rows per class/u);
  assert.match(localClassificationCoefficientsLimitReason(selection({ datasetName: "iris" })), /no local route/u);
});

test("routes supported bounded classification, regression and clustering presets locally", () => {
  assert.equal(supportsLocalFirstRun(selection()), true);
  assert.equal(supportsLocalFirstRun(selection({ algorithm: "random-forest", hyperparameters: { n_estimators: 100 }, resolution: 120 })), true);
  assert.equal(supportsLocalFirstRun(selection({ algorithm: "linear-regression", family: "regression", datasetName: "sine", hyperparameters: {} })), true);
  for (const datasetName of ["diabetes", "diabetes-full"]) {
    assert.equal(supportsLocalFirstRun(selection({ algorithm: "linear-regression", family: "regression", datasetName, nSamples: 442, noise: 0, hyperparameters: {} })), true);
    assert.equal(supportsLocalFirstRun(selection({ algorithm: "linear-regression", family: "regression", datasetName, nSamples: 443, noise: 0, hyperparameters: {} })), false);
  }
  assert.equal(supportsLocalFirstRun(selection({ algorithm: "svr-rbf", family: "regression", datasetName: "sine", nSamples: 500, resolution: 100, hyperparameters: { C: 1 } })), true);
  assert.equal(supportsLocalFirstRun(selection({ algorithm: "knn-regressor", family: "regression", datasetName: "sine", nSamples: 500, resolution: 100, hyperparameters: { n_neighbors: 7 } })), true);
  assert.equal(supportsLocalFirstRun(selection({ algorithm: "gaussian-process-regressor", family: "regression", datasetName: "sine", nSamples: 100, resolution: 32, hyperparameters: { alpha: 0.02 } })), true);
  assert.match(localFirstRunLimitReason(selection({ algorithm: "gaussian-process-regressor", family: "regression", datasetName: "sine", nSamples: 200, resolution: 60, hyperparameters: { alpha: 0.02 } })), /cubic-fit and posterior-grid budget/u);
  assert.equal(supportsLocalFirstRun(selection({ algorithm: "mlp-regressor", family: "regression", datasetName: "sine", nSamples: 100, resolution: 40, hyperparameters: { hidden_layer_sizes: 32 } })), true);
  assert.match(localFirstRunLimitReason(selection({ algorithm: "mlp-regressor", family: "regression", datasetName: "sine", nSamples: 251, resolution: 40, hyperparameters: { hidden_layer_sizes: 32 } })), /training and prediction-work budget/u);
  assert.match(localFirstRunLimitReason(selection({ algorithm: "mlp-regressor", family: "regression", datasetName: "sine", nSamples: 250, resolution: 60, hyperparameters: { hidden_layer_sizes: 100 } })), /training and prediction-work budget/u);
  assert.match(localFirstRunLimitReason(selection({ algorithm: "knn-regressor", family: "regression", datasetName: "sine", nSamples: 10, hyperparameters: { n_neighbors: 11 } })), /KNN Regressor n_neighbors/u);
  for (const algorithm of ["random-forest-regressor", "gradient-boosting-regressor"]) {
    assert.equal(supportsLocalFirstRun(selection({ algorithm, family: "regression", datasetName: "sine", nSamples: 100, resolution: 32, hyperparameters: { n_estimators: 12 } })), true);
    assert.match(localFirstRunLimitReason(selection({ algorithm, family: "regression", datasetName: "sine", hyperparameters: { n_estimators: 0 } })), /n_estimators/u);
    assert.match(localFirstRunLimitReason(selection({ algorithm, family: "regression", datasetName: "sine", nSamples: 1000, resolution: 120, hyperparameters: { n_estimators: 100 } })), /prediction work/u);
  }
  assert.equal(supportsLocalFirstRun(selection({ algorithm: "kmeans", family: "clustering", hyperparameters: { n_clusters: 3 } })), true);
  for (const algorithm of ["agglomerative", "gmm", "spectral"]) {
    assert.equal(supportsLocalFirstRun(selection({ algorithm, family: "clustering", nSamples: 100, resolution: 40, hyperparameters: { n_clusters: 3 } })), true, `${algorithm} uses the shared bounded clustering worker`);
  }
  assert.equal(supportsLocalFirstRun(selection({ algorithm: "dbscan", family: "clustering", nSamples: 100, resolution: 40, hyperparameters: { eps: 0.5, min_samples: 5 } })), true);
  for (const datasetName of LOCAL_DIM_REDUCTION_DATASETS) {
    assert.equal(supportsLocalFirstRun(selection({ algorithm: "kmeans", family: "clustering", datasetName, nSamples: 100, resolution: 40, hyperparameters: { n_clusters: 3 } })), true, `${datasetName} shares the bounded local built-in data generator`);
  }
  assert.equal(supportsLocalFirstRun(selection({ algorithm: "kmeans", family: "clustering", datasetName: "mall-customers", nSamples: 100, resolution: 40, hyperparameters: { n_clusters: 3 } })), false, "non-built-in registry datasets remain on their compatibility path");
  assert.equal(supportsLocalFirstRun(selection({ algorithm: "spectral", family: "clustering", nSamples: 251, hyperparameters: { n_clusters: 3 } })), false);
  assert.equal(supportsLocalFirstRun(selection({ algorithm: "dbscan", family: "clustering", nSamples: 500, resolution: 120, hyperparameters: { eps: 0.5, min_samples: 5 } })), false);
  for (const algorithm of ["rbf-svm", "linear-svm", "poly-svm", "extra-trees", "adaboost", "gradient-boosting", "qda", "gp-classifier", "perceptron", "mlp"]) {
    const hyperparameters = algorithm === "poly-svm" ? { C: 1, degree: 3 }
      : ["rbf-svm", "linear-svm"].includes(algorithm) ? { C: 1 }
        : ["extra-trees", "adaboost", "gradient-boosting"].includes(algorithm) ? { n_estimators: 20 }
          : algorithm === "qda" ? { reg_param: 0.01 }
            : algorithm === "gp-classifier" ? { length_scale: 1 }
              : algorithm === "perceptron" ? { alpha: 0.0001 }
                : algorithm === "mlp" ? { hidden_layer_sizes: 32 } : {};
    const resolution = algorithm === "gp-classifier" ? 20 : algorithm === "mlp" ? 40
      : ["rbf-svm", "linear-svm", "poly-svm", "extra-trees", "adaboost", "gradient-boosting"].includes(algorithm) ? 60 : 80;
    const nSamples = algorithm === "gp-classifier" ? 30 : 200;
    assert.equal(supportsLocalFirstRun(selection({ algorithm, hyperparameters, resolution, nSamples })), true, `${algorithm} routes to the shared synthetic classifier worker`);
  }
  assert.equal(supportsLocalFirstRun(selection({ algorithm: "gp-classifier", nSamples: 31, resolution: 20, hyperparameters: { length_scale: 1 } })), false);
  assert.equal(supportsLocalFirstRun(selection({ algorithm: "mlp", nSamples: 200, resolution: 41, hyperparameters: { hidden_layer_sizes: 32 } })), false);
  assert.equal(supportsLocalFirstRun(selection({ datasetName: "blobs-3class", nSamples: 12 })), true);
  assert.equal(supportsLocalFirstRun(selection({ datasetName: "blobs-4class", nSamples: 16 })), true);
  assert.equal(supportsLocalFirstRun(selection({ datasetName: "blobs-4class", nSamples: 15 })), false);
  for (const datasetName of ["moons", "circles", "spirals", "xor", "linearly-separable", "checkerboard"]) {
    assert.equal(supportsLocalFirstRun(selection({ datasetName })), true, `${datasetName} routes to the local synthetic classifier`);
  }
  assert.equal(supportsLocalFirstRun(selection({ datasetName: "moons", nSamples: 9 })), false);
  assert.match(localFirstRunLimitReason(selection({ datasetName: "blobs-4class", nSamples: 15 })), /at least 16 samples/u);
});

test("routes registered scikit-learn classification datasets with exact row bounds", () => {
  for (const [datasetName, capability] of Object.entries(LOCAL_BUILTIN_CLASSIFICATION_CAPABILITIES)) {
    assert.equal(isLocalBuiltinClassificationDataset(datasetName), true);
    assert.equal(supportsLocalFirstRun(selection({ datasetName, nSamples: capability.rows, noise: 0 })), true);
    assert.equal(supportsLocalFirstRun(selection({ datasetName, nSamples: capability.rows + 1, noise: 0 })), false);
    assert.match(localFirstRunLimitReason(selection({ datasetName, nSamples: capability.rows + 1, noise: 0 })), /bundled scikit-learn.*rows/u);
  }
  assert.equal(isLocalBuiltinClassificationDataset("not-registered"), false);
});

test("bounds repeated-fit regression evaluations by data, model and fold budget", () => {
  const ridge = selection({ family: "regression", algorithm: "ridge", datasetName: "sine", nSamples: 200, hyperparameters: { alpha: 1 } });
  assert.equal(localRegressionEvaluationLimitReason(ridge, "learning-curve"), null);
  assert.equal(localRegressionEvaluationLimitReason(ridge, "cross-validation", 10), null);
  assert.match(localRegressionEvaluationLimitReason({ ...ridge, nSamples: 301 }, "learning-curve"), /limited to 300 rows/u);
  assert.match(localRegressionEvaluationLimitReason({ ...ridge, nSamples: 20 }, "cross-validation", 11), /3 to 10 folds/u);
  assert.match(localRegressionEvaluationLimitReason({ ...ridge, algorithm: "svr-rbf", nSamples: 201, hyperparameters: { C: 1 } }, "learning-curve"), /SVR evaluation is limited/u);
  assert.match(localRegressionEvaluationLimitReason({ ...ridge, algorithm: "gaussian-process-regressor", nSamples: 80, hyperparameters: { alpha: 0.01 } }, "learning-curve"), /Gaussian Process supports only cross-validation/u);
  assert.equal(localRegressionEvaluationLimitReason({ ...ridge, algorithm: "gaussian-process-regressor", nSamples: 80, hyperparameters: { alpha: 0.01 } }, "cross-validation", 5), null);
  assert.equal(localRegressionEvaluationLimitReason({ ...ridge, algorithm: "gaussian-process-regressor", nSamples: 80, resolution: 120, hyperparameters: { alpha: 0.01 } }, "cross-validation", 5), null, "fold evaluation does not depend on the visualization grid");
  assert.match(localRegressionEvaluationLimitReason({ ...ridge, algorithm: "mlp-regressor", nSamples: 80, hyperparameters: { hidden_layer_sizes: 32 } }, "learning-curve"), /MLP Regressor supports only bounded cross-validation/u);
  assert.match(localRegressionEvaluationLimitReason({ ...ridge, dataSource: "upload", hasUploadedDataset: true }, "cross-validation"), /no local worker route/u);
});

test("routes bounded built-in dimensionality reduction through the shared local worker", () => {
  const base = selection({ family: "dim-reduction", algorithm: "pca", datasetName: "iris", hyperparameters: {} });
  assert.equal(supportsLocalFirstRun(base), true);
  assert.equal(supportsLocalFirstRun(selection({ family: "dim-reduction", algorithm: "lda", datasetName: "blobs-3class", hyperparameters: {} })), true);
  assert.equal(supportsLocalFirstRun(selection({ family: "dim-reduction", algorithm: "tsne", datasetName: "moons", hyperparameters: { perplexity: 30 } })), true);
  assert.equal(supportsLocalFirstRun(selection({ family: "dim-reduction", algorithm: "isomap", datasetName: "wine", nSamples: 401, hyperparameters: { n_neighbors: 5 } })), false);
  assert.match(localFirstRunLimitReason(selection({ family: "dim-reduction", algorithm: "tsne", datasetName: "moons", nSamples: 20, hyperparameters: { perplexity: 30 } })), /perplexity/u);
  assert.equal(supportsLocalFirstRun(selection({ family: "dim-reduction", algorithm: "lda", datasetName: "moons", hyperparameters: {} })), false);
  assert.equal(supportsLocalFirstRun(selection({ family: "dim-reduction", algorithm: "not-a-reducer", datasetName: "iris", hyperparameters: {} })), false);
  assert.equal(supportsLocalFirstRun(selection({ ...base, resolution: 0 })), true, "embedding runs do not use a prediction-grid resolution");
  assert.equal(isLocalFirstCandidate(selection({ ...base, datasetName: "unverified-upload" })), false);
});

test("does not route uploaded, custom, unrelated or over-budget experiments to the local pilot", () => {
  assert.equal(supportsLocalFirstRun(selection({ dataSource: "upload", hasUploadedDataset: true })), false);
  assert.equal(supportsLocalFirstRun(selection({ dataSource: "custom", hasCustomDataset: true })), false);
  const overBudgetSvr = selection({ algorithm: "svr-rbf", family: "regression", datasetName: "sine", nSamples: 1000, resolution: 120 });
  const overBudgetKnn = selection({ algorithm: "knn", nSamples: 1000, resolution: 120, hyperparameters: { n_neighbors: 5 } });
  assert.equal(isLocalFirstCandidate(overBudgetSvr), true);
  assert.equal(supportsLocalFirstRun(overBudgetSvr), false);
  assert.equal(isLocalFirstCandidate(overBudgetKnn), true);
  assert.equal(supportsLocalFirstRun(overBudgetKnn), false);
  assert.equal(supportsLocalFirstRun(selection({ algorithm: "random-forest", hyperparameters: { n_estimators: 120 } })), false);
  assert.equal(supportsLocalFirstRun(selection({ datasetName: "iris" })), false);
  assert.equal(supportsLocalFirstRun(selection({ resolution: 121 })), false);
  assert.match(localFirstRunLimitReason(overBudgetKnn), /KNN local limits|KNN distance work/u);
  assert.match(localFirstRunLimitReason(overBudgetSvr), /SVR prediction work/u);
  assert.match(localFirstRunLimitReason(selection({ algorithm: "random-forest", hyperparameters: { n_estimators: 120 } })), /1 and 100 trees/u);
  assert.equal(localFirstRunLimitReason(selection()), null);
  assert.match(localFirstRunLimitReason(selection({ datasetName: "iris" })), /bundled scikit-learn iris dataset has 150 rows/u);
});

test("allows local held-out metrics only when the stratified training split can fit the selected classifier", () => {
  assert.equal(supportsLocalHeldoutMetrics(selection()), true);
  assert.equal(supportsLocalHeldoutMetrics(selection({ datasetName: "blobs-3class", nSamples: 12 })), true);
  assert.equal(supportsLocalHeldoutMetrics(selection({ datasetName: "blobs-4class", nSamples: 15 })), false);
  assert.equal(supportsLocalHeldoutMetrics(selection({ algorithm: "random-forest", hyperparameters: { n_estimators: 100 } })), true);
  assert.equal(supportsLocalHeldoutMetrics(selection({ algorithm: "random-forest", nSamples: 1000, resolution: 120, hyperparameters: { n_estimators: 100 } })), true, "existing synthetic Random Forest Autopsy retains its 1,000-row cap");
  assert.equal(supportsLocalHeldoutMetrics(selection({ algorithm: "linear-svm", hyperparameters: { C: 1 } })), true);
  assert.equal(supportsLocalHeldoutMetrics(selection({ algorithm: "linear-svm", nSamples: 401, hyperparameters: { C: 1 } })), false);
  assert.equal(supportsLocalHeldoutMetrics(selection({ algorithm: "gp-classifier", nSamples: 20, resolution: 20, hyperparameters: { length_scale: 1 } })), false);
  assert.equal(supportsLocalHeldoutMetrics(selection({ algorithm: "perceptron", nSamples: 11, hyperparameters: { alpha: 0.0001 } })), false);
  assert.equal(supportsLocalHeldoutMetrics(selection({ algorithm: "knn", nSamples: 40, hyperparameters: { n_neighbors: 29 } })), true);
  assert.equal(supportsLocalHeldoutMetrics(selection({ algorithm: "knn", nSamples: 40, hyperparameters: { n_neighbors: 30 } })), false);
  assert.equal(supportsLocalHeldoutMetrics(selection({ algorithm: "knn", nSamples: 10, hyperparameters: { n_neighbors: 8 } })), false);
  assert.equal(supportsLocalHeldoutMetrics(selection({ algorithm: "linear-regression", family: "regression", datasetName: "sine", hyperparameters: {} })), false);
  const autopsyParameters = {
    "logistic-regression": { C: 1 }, "gaussian-nb": { var_smoothing: 1e-9 }, "decision-tree": { max_depth: 5 },
    knn: { n_neighbors: 5 }, "random-forest": { n_estimators: 100 }, "rbf-svm": { C: 1 },
    "linear-svm": { C: 1 }, "poly-svm": { C: 1, degree: 3 }, "extra-trees": { n_estimators: 100 },
    adaboost: { n_estimators: 50 }, "gradient-boosting": { n_estimators: 100 }, qda: { reg_param: 0.01 },
    perceptron: { alpha: 0.0001 },
  };
  for (const algorithm of LOCAL_AUTOPSY_CLASSIFIERS) {
    assert.equal(localSyntheticAutopsyLimitReason(selection({ algorithm, datasetName: "blobs-3class", nSamples: 120, hyperparameters: autopsyParameters[algorithm] })), null, `${algorithm} is available within the reviewed local Autopsy bounds`);
  }
  assert.match(localSyntheticAutopsyLimitReason(selection({ algorithm: "rbf-svm", nSamples: 401, hyperparameters: { C: 1 } })), /400 rows/u);
  assert.match(localSyntheticAutopsyLimitReason(selection({ algorithm: "mlp", nSamples: 120 })), /13 bounded classifiers/u);
});

test("routes registered scikit-learn held-out Autopsy through bounded unchanged source rows", () => {
  const limits = { iris: 150, wine: 178, "breast-cancer": 569 };
  const parameters = {
    "logistic-regression": { C: 1 }, "gaussian-nb": { var_smoothing: 1e-9 }, "decision-tree": { max_depth: 5 },
    knn: { n_neighbors: 5 }, "random-forest": { n_estimators: 100 }, "rbf-svm": { C: 1 },
    "linear-svm": { C: 1 }, "poly-svm": { C: 1, degree: 3 }, "extra-trees": { n_estimators: 100 },
    adaboost: { n_estimators: 50 }, "gradient-boosting": { n_estimators: 100 }, qda: { reg_param: 0.01 },
    perceptron: { alpha: 0.0001 },
  };
  for (const [datasetName, rows] of Object.entries(limits)) {
    for (const algorithm of LOCAL_AUTOPSY_CLASSIFIERS) {
      assert.equal(localAutopsyLimitReason(selection({ datasetName, algorithm, nSamples: 120, noise: 0, hyperparameters: parameters[algorithm] })), null,
        `${datasetName} supports bounded ${algorithm} Autopsy on the registered source rows`);
    }
    assert.equal(supportsLocalHeldoutMetrics(selection({ datasetName, nSamples: rows, noise: 0 })), true);
    assert.match(localAutopsyLimitReason(selection({ datasetName, nSamples: rows + 1, noise: 0 })), /available row count/u);
    assert.match(localAutopsyLimitReason(selection({ datasetName, nSamples: 120, noise: 0.1 })), /noise fixed at zero/u);
  }
  assert.match(localAutopsyLimitReason(selection({ datasetName: "breast-cancer", nSamples: 401, noise: 0, algorithm: "rbf-svm", hyperparameters: { C: 1 } })), /400 bundled rows/u);
  assert.match(localAutopsyLimitReason(selection({ datasetName: "iris", nSamples: 120, noise: 0, dataSource: "uploaded-csv", hasUploadedDataset: true })), /registered scikit-learn datasets/u);
  assert.match(localAutopsyLimitReason(selection({ datasetName: "iris", nSamples: 120, noise: 0, hasCustomDataset: true })), /registered scikit-learn datasets/u);
  assert.match(localAutopsyLimitReason(selection({ datasetName: "iris", nSamples: 120, noise: 0, algorithm: "gp-classifier", hyperparameters: { length_scale: 1 } })), /13 bounded classifiers/u);
  assert.match(localAutopsyLimitReason(selection({ datasetName: "wine", nSamples: 120, noise: 0, algorithm: "mlp", hyperparameters: { hidden_layer_sizes: 32 } })), /13 bounded classifiers/u);
  assert.match(localAutopsyLimitReason(selection({ datasetName: "wine", nSamples: 11, noise: 0 })), /at least 12/u);
});

test("allows uploaded held-out metrics only for complete mapped rows with stratifiable classes", () => {
  const X = Array.from({ length: 40 }, (_, index) => [index, index * 10, index / 10]);
  const y = Array.from({ length: 40 }, (_, index) => index % 2);
  const input = { algorithm: "logistic-regression", hyperparameters: { C: 1 }, X, y };
  assert.equal(supportsLocalUploadedHoldout(input), true);
  assert.equal(supportsLocalUploadedHoldout({ ...input, algorithm: "knn", hyperparameters: { n_neighbors: 30 } }), false);
  assert.equal(supportsLocalUploadedHoldout({ ...input, y: [...y.slice(0, 39), 2] }), false);
  assert.equal(supportsLocalUploadedHoldout({ ...input, y: [...y.slice(0, 39), -1] }), false);
  assert.equal(supportsLocalUploadedHoldout({ ...input, X: X.map((row) => row.slice(0, 1)) }), false);
  assert.equal(supportsLocalUploadedHoldout({ ...input, X: X.map((row) => [...row, Number.NaN]) }), false);
  assert.equal(supportsLocalUploadedHoldout({ ...input, algorithm: "linear-svm" }), true);
});

test("routes the shared uploaded classifier registry within per-model local budgets", () => {
  const examples = [
    ["logistic-regression", { C: 1 }], ["knn", { n_neighbors: 5 }], ["decision-tree", { max_depth: 5 }],
    ["rbf-svm", { C: 1 }], ["linear-svm", { C: 1 }], ["poly-svm", { C: 1, degree: 3 }],
    ["random-forest", { n_estimators: 100 }], ["extra-trees", { n_estimators: 100 }],
    ["adaboost", { n_estimators: 50 }], ["gradient-boosting", { n_estimators: 100 }],
    ["gaussian-nb", { var_smoothing: 1e-9 }], ["qda", { reg_param: 0.01 }],
    ["gp-classifier", { length_scale: 1 }], ["perceptron", { alpha: 0.0001 }],
    ["mlp", { hidden_layer_sizes: 100 }],
  ];
  for (const [algorithm, hyperparameters] of examples) {
    assert.equal(supportsLocalUploadedClassification(algorithm), true);
    assert.equal(localUploadedClassificationLimitReason({ algorithm, hyperparameters, rowCount: 20, resolution: 20, classCount: 2 }), null);
  }
  assert.equal(localUploadedClassificationLimitReason({ algorithm: "gp-classifier", hyperparameters: { length_scale: 1 }, rowCount: 20, resolution: 20, classCount: 3 }) !== null, true);
  assert.equal(localUploadedClassificationLimitReason({ algorithm: "linear-svm", hyperparameters: { C: 1 }, rowCount: 401, resolution: 20, classCount: 2 }) !== null, true);
  assert.equal(localUploadedClassificationLimitReason({ algorithm: "random-forest", hyperparameters: { n_estimators: 200 }, rowCount: 20, resolution: 20, classCount: 2 }) !== null, true);
  assert.equal(localUploadedClassificationLimitReason({ algorithm: "rbf-svm", hyperparameters: { C: 1 }, rowCount: 100, resolution: 61, classCount: 2 }) !== null, true);
  assert.equal(localUploadedClassificationLimitReason({ algorithm: "not-registered", hyperparameters: {}, rowCount: 20, resolution: 20, classCount: 2 }) !== null, true);
});

test("allows the 13 API-supported local uploaded Autopsy classifiers with fit-aware bounds", () => {
  const X = Array.from({ length: 120 }, (_, index) => [index / 10, (index % 7) / 3]);
  const y = Array.from({ length: 120 }, (_, index) => index % 2);
  for (const algorithm of ["logistic-regression", "gaussian-nb", "decision-tree", "knn", "random-forest", "extra-trees", "adaboost", "gradient-boosting", "rbf-svm", "linear-svm", "poly-svm", "qda", "perceptron"]) {
    assert.equal(supportsLocalUploadedHoldout({ algorithm, hyperparameters: {}, X, y }), true, algorithm);
  }
  assert.equal(supportsLocalUploadedHoldout({ algorithm: "mlp", hyperparameters: {}, X, y }), false);
  assert.equal(supportsLocalUploadedHoldout({ algorithm: "gp-classifier", hyperparameters: {}, X, y }), false);
  assert.equal(supportsLocalUploadedHoldout({ algorithm: "poly-svm", hyperparameters: { degree: 6 }, X, y }), false);
  const over400X = Array.from({ length: 401 }, (_, index) => [index / 10, (index % 7) / 3]);
  const over400Y = Array.from({ length: 401 }, (_, index) => index % 2);
  assert.equal(supportsLocalUploadedHoldout({ algorithm: "random-forest", hyperparameters: {}, X: over400X, y: over400Y }), false);
  assert.equal(supportsLocalUploadedHoldout({ algorithm: "perceptron", hyperparameters: {}, X: X.slice(0, 10), y: Array.from({ length: 10 }, (_, index) => index % 2) }), false);
  const wideX = Array.from({ length: 10 }, (_, index) => Array.from({ length: 10 }, (_value, feature) => index + feature / 10));
  assert.equal(supportsLocalUploadedHoldout({ algorithm: "qda", hyperparameters: {}, X: wideX, y: Array.from({ length: 10 }, (_, index) => index % 2) }), false, "QDA needs sufficient per-class rows for covariance estimates");
});

test("allows bounded held-out permutation importance over exact mapped CSV rows", () => {
  const X = Array.from({ length: 120 }, (_, index) => [index / 10, (index % 7) / 3]);
  const y = Array.from({ length: 120 }, (_, index) => index % 2);
  for (const algorithm of LOCAL_AUTOPSY_CLASSIFIERS) {
    assert.equal(supportsLocalUploadedPermutationImportance({ algorithm, hyperparameters: {}, X, y, repeats: 3 }), true, algorithm);
  }
  assert.equal(supportsLocalUploadedPermutationImportance({ algorithm: "mlp", hyperparameters: {}, X, y, repeats: 3 }), false);
  assert.equal(supportsLocalUploadedPermutationImportance({ algorithm: "logistic-regression", hyperparameters: {}, X, y, repeats: 6 }), false);
  const over400X = Array.from({ length: 401 }, (_, index) => [index / 10, (index % 7) / 3]);
  const over400Y = Array.from({ length: 401 }, (_, index) => index % 2);
  assert.equal(supportsLocalUploadedPermutationImportance({ algorithm: "random-forest", hyperparameters: {}, X: over400X, y: over400Y, repeats: 3 }), false);
  assert.equal(supportsLocalUploadedPermutationImportance({ algorithm: "logistic-regression", hyperparameters: {}, X, y: y.map(() => 0), repeats: 3 }), false);
  const wideX = Array.from({ length: 12 }, (_, index) => Array.from({ length: 10 }, (_value, feature) => index + feature / 10));
  assert.equal(supportsLocalUploadedPermutationImportance({ algorithm: "qda", hyperparameters: {}, X: wideX, y: Array.from({ length: 12 }, (_, index) => index % 2), repeats: 3 }), false);
});

test("allows bounded local permutation importance only for supported held-out classification runs", () => {
  assert.equal(supportsLocalPermutationImportance(selection()), true);
  assert.equal(supportsLocalPermutationImportance(selection({ datasetName: "blobs-3class", nSamples: 12 })), true);
  assert.equal(supportsLocalPermutationImportance(selection({ datasetName: "blobs-4class", nSamples: 15 })), false);
  assert.equal(supportsLocalPermutationImportance(selection({ algorithm: "knn", nSamples: 40, hyperparameters: { n_neighbors: 29 } })), true);
  assert.equal(supportsLocalPermutationImportance(selection({ algorithm: "knn", nSamples: 40, hyperparameters: { n_neighbors: 30 } })), false);
  assert.equal(supportsLocalPermutationImportance(selection({ algorithm: "linear-svm", hyperparameters: { C: 1 }, resolution: 60 })), true);
  assert.equal(supportsLocalPermutationImportance(selection({ nSamples: 11 })), false);
  assert.equal(supportsLocalPermutationImportance(selection({ datasetName: "moons" })), true);
  assert.equal(supportsLocalPermutationImportance(selection({ dataSource: "upload", hasUploadedDataset: true })), false);
});

test("allows bounded local calibration diagnostics only for supported held-out classification runs", () => {
  assert.equal(supportsLocalCalibration(selection()), true);
  assert.equal(supportsLocalCalibration(selection({ algorithm: "random-forest", hyperparameters: { n_estimators: 100 } })), true);
  assert.equal(supportsLocalCalibration(selection({ algorithm: "knn", nSamples: 40, hyperparameters: { n_neighbors: 29 } })), true);
  assert.equal(supportsLocalCalibration(selection({ algorithm: "knn", nSamples: 40, hyperparameters: { n_neighbors: 30 } })), false);
  assert.equal(supportsLocalCalibration(selection({ algorithm: "linear-svm", hyperparameters: { C: 1 }, resolution: 60 })), true);
  for (const datasetName of ["blobs", "moons", "circles", "spirals", "xor", "linearly-separable", "checkerboard"]) {
    assert.equal(supportsLocalCalibration(selection({ datasetName })), true, datasetName);
  }
  assert.equal(supportsLocalCalibration(selection({ nSamples: 11 })), false);
  assert.equal(supportsLocalCalibration(selection({ datasetName: "blobs-3class" })), false);
  assert.equal(supportsLocalCalibration(selection({ dataSource: "upload", hasUploadedDataset: true })), false);
  assert.equal(supportsLocalCalibration(selection({ family: "regression", datasetName: "sine", algorithm: "ridge" })), false);
});

test("allows bounded local calibration over exact mapped binary CSV rows", () => {
  const X = Array.from({ length: 120 }, (_, index) => [index / 10, (index % 7) / 3]);
  const y = Array.from({ length: 120 }, (_, index) => index % 2);
  for (const algorithm of LOCAL_AUTOPSY_CLASSIFIERS) {
    assert.equal(supportsLocalUploadedCalibration({ algorithm, hyperparameters: {}, X, y, bins: 10 }), true, algorithm);
  }
  assert.equal(supportsLocalUploadedCalibration({ algorithm: "mlp", hyperparameters: {}, X, y, bins: 10 }), false);
  assert.equal(supportsLocalUploadedCalibration({ algorithm: "logistic-regression", hyperparameters: {}, X, y, bins: 21 }), false);
  assert.equal(supportsLocalUploadedCalibration({ algorithm: "logistic-regression", hyperparameters: {}, X, y: y.map(() => 0), bins: 10 }), false);
  const over400X = Array.from({ length: 401 }, (_, index) => [index / 10, (index % 7) / 3]);
  const over400Y = Array.from({ length: 401 }, (_, index) => index % 2);
  assert.equal(supportsLocalUploadedCalibration({ algorithm: "random-forest", hyperparameters: {}, X: over400X, y: over400Y, bins: 10 }), false);
  const qdaX = Array.from({ length: 12 }, (_, index) => Array.from({ length: 10 }, (_value, feature) => index + feature / 10));
  assert.equal(supportsLocalUploadedCalibration({ algorithm: "qda", hyperparameters: {}, X: qdaX, y: Array.from({ length: 12 }, (_, index) => index % 2), bins: 10 }), false);
});

test("allows bounded local feature-group diagnostics only for supported classification runs with enough samples", () => {
  assert.equal(supportsLocalFairness(selection()), true);
  assert.equal(supportsLocalFairness(selection({ algorithm: "knn", nSamples: 40, hyperparameters: { n_neighbors: 29 } })), true);
  assert.equal(supportsLocalFairness(selection({ algorithm: "knn", nSamples: 40, hyperparameters: { n_neighbors: 30 } })), false);
  assert.equal(supportsLocalFairness(selection({ algorithm: "linear-svm", hyperparameters: { C: 1 }, resolution: 60 })), true);
  assert.equal(supportsLocalFairness(selection({ nSamples: 39 })), false);
  assert.equal(supportsLocalFairness(selection({ dataSource: "upload", hasUploadedDataset: true })), false);
  for (const datasetName of ["blobs", "moons", "circles", "spirals", "xor", "linearly-separable", "checkerboard"]) {
    assert.equal(supportsLocalFairness(selection({ datasetName })), true, datasetName);
  }
  assert.equal(supportsLocalFairness(selection({ datasetName: "blobs-3class" })), false);
  assert.equal(supportsLocalFairness(selection({ family: "regression", datasetName: "sine", algorithm: "ridge" })), false);
});

test("allows bounded exploratory groups over exact mapped binary CSV rows", () => {
  const X = Array.from({ length: 120 }, (_, index) => [index / 10, (index % 7) / 3, (index % 11) / 5]);
  const y = Array.from({ length: 120 }, (_, index) => index % 2);
  for (const algorithm of LOCAL_AUTOPSY_CLASSIFIERS) {
    assert.equal(supportsLocalUploadedFairness({ algorithm, hyperparameters: {}, X, y, groupFeatureIndex: 2, groupQuantile: 0.5 }), true, algorithm);
  }
  assert.equal(supportsLocalUploadedFairness({ algorithm: "mlp", hyperparameters: {}, X, y, groupFeatureIndex: 0, groupQuantile: 0.5 }), false);
  assert.equal(supportsLocalUploadedFairness({ algorithm: "logistic-regression", hyperparameters: {}, X, y: y.map(() => 0), groupFeatureIndex: 0, groupQuantile: 0.5 }), false);
  assert.equal(supportsLocalUploadedFairness({ algorithm: "logistic-regression", hyperparameters: {}, X, y, groupFeatureIndex: 3, groupQuantile: 0.5 }), false);
  assert.equal(supportsLocalUploadedFairness({ algorithm: "logistic-regression", hyperparameters: {}, X, y, groupFeatureIndex: 0, groupQuantile: 0.9 }), false);
  assert.equal(supportsLocalUploadedFairness({ algorithm: "logistic-regression", hyperparameters: {}, X: X.slice(0, 39), y: y.slice(0, 39), groupFeatureIndex: 0, groupQuantile: 0.5 }), false);
  const over400X = Array.from({ length: 401 }, (_, index) => [index / 10, (index % 7) / 3, (index % 11) / 5]);
  const over400Y = Array.from({ length: 401 }, (_, index) => index % 2);
  assert.equal(supportsLocalUploadedFairness({ algorithm: "random-forest", hyperparameters: {}, X: over400X, y: over400Y, groupFeatureIndex: 0, groupQuantile: 0.5 }), false);
});

test("allows bounded local shift diagnostics only for supported classification runs with enough samples", () => {
  assert.equal(supportsLocalRobustness(selection()), true);
  assert.equal(supportsLocalRobustness(selection({ algorithm: "random-forest", hyperparameters: { n_estimators: 100 } })), true);
  assert.equal(supportsLocalRobustness(selection({ algorithm: "knn", nSamples: 40, hyperparameters: { n_neighbors: 29 } })), true);
  assert.equal(supportsLocalRobustness(selection({ algorithm: "knn", nSamples: 40, hyperparameters: { n_neighbors: 30 } })), false);
  assert.equal(supportsLocalRobustness(selection({ algorithm: "linear-svm", hyperparameters: { C: 1 }, resolution: 60 })), true);
  assert.equal(supportsLocalRobustness(selection({ nSamples: 39 })), false);
  assert.equal(supportsLocalRobustness(selection({ dataSource: "upload", hasUploadedDataset: true })), false);
  for (const datasetName of ["blobs", "moons", "circles", "spirals", "xor", "linearly-separable", "checkerboard"]) {
    assert.equal(supportsLocalRobustness(selection({ datasetName })), true, datasetName);
  }
  assert.equal(supportsLocalRobustness(selection({ datasetName: "blobs-3class" })), false);
  assert.equal(supportsLocalRobustness(selection({ family: "regression", datasetName: "sine", algorithm: "ridge" })), false);
});

test("allows bounded local shift diagnostics over exact mapped binary CSV rows", () => {
  const X = Array.from({ length: 120 }, (_, index) => [index / 10, (index % 7) / 3, (index % 11) / 5]);
  const y = Array.from({ length: 120 }, (_, index) => index % 2);
  for (const algorithm of LOCAL_AUTOPSY_CLASSIFIERS) {
    assert.equal(supportsLocalUploadedRobustness({ algorithm, hyperparameters: {}, X, y }), true, algorithm);
  }
  assert.equal(supportsLocalUploadedRobustness({ algorithm: "logistic-regression", hyperparameters: {}, X, y: y.map(() => 0) }), false);
  assert.equal(supportsLocalUploadedRobustness({ algorithm: "logistic-regression", hyperparameters: {}, X: X.slice(0, 39), y: y.slice(0, 39) }), false);
  const over400X = Array.from({ length: 401 }, (_, index) => [index / 10, (index % 7) / 3, (index % 11) / 5]);
  const over400Y = Array.from({ length: 401 }, (_, index) => index % 2);
  assert.equal(supportsLocalUploadedRobustness({ algorithm: "random-forest", hyperparameters: {}, X: over400X, y: over400Y }), false);
  assert.equal(supportsLocalUploadedRobustness({ algorithm: "logistic-regression", hyperparameters: {}, X: X.map((row) => row.slice(0, 1)), y }), false);
});
