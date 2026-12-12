import { isLocalClassifierAlgorithm, localClassifierBudget, localClassifierParameterError, LOCAL_AUTOPSY_CLASSIFIERS } from "./local-classifier-capabilities.ts";
import { isLocalBinarySyntheticClassificationDataset, isLocalBuiltinClassificationDataset, isLocalDimReductionDataset, isLocalSyntheticClassificationDataset, localBuiltin2dDatasetCapability, localBuiltinClassificationCapability, localBuiltinClassificationRowLimit, localSyntheticClassificationClassCount, localSyntheticClassificationMinimumRows, supportsLocalLdaDataset } from "./local-dataset-capabilities.ts";

export interface LocalFirstSelection {
  family: string;
  algorithm: string;
  datasetName: string;
  dataSource: string;
  hasUploadedDataset: boolean;
  hasCustomDataset: boolean;
  nSamples: number;
  resolution: number;
  noise: number;
  hyperparameters: Record<string, number | undefined>;
}

const LOCAL_DIM_REDUCTION_ALGORITHMS = ["pca", "tsne", "umap", "isomap", "lda"] as const;
/** Whether the mapped CSV worker has an implemented classifier for this selection. */
export function supportsLocalUploadedClassification(algorithm: string): boolean {
  return isLocalClassifierAlgorithm(algorithm);
}

/** Return a user-facing reason when a CSV classifier exceeds a reviewed local budget. */
export function localUploadedClassificationLimitReason(input: {
  algorithm: string;
  hyperparameters: Record<string, number | undefined>;
  rowCount: number;
  resolution: number;
  classCount: number;
}): string | null {
  const { algorithm, hyperparameters: h, rowCount, resolution, classCount } = input;
  if (!supportsLocalUploadedClassification(algorithm)) return "This classifier has no shared local implementation yet.";

  const limits = localClassifierBudget(algorithm, "uploaded-csv");
  if (!limits) return "This classifier has no reviewed local budget.";
  if (rowCount > limits.rows || resolution > limits.grid || classCount > limits.classes) {
    return `${algorithm} local limits: at most ${limits.rows} complete rows, grid ${limits.grid}, and ${limits.classes} classes. Reduce the grid where possible or choose another classifier.`;
  }

  const parameterError = localClassifierParameterError(algorithm, h, { rowCount });
  if (parameterError) return parameterError;
  const number = (key: string, fallback: number) => h[key] ?? fallback;
  if (["random-forest", "extra-trees", "adaboost", "gradient-boosting"].includes(algorithm)) {
    const trees = number("n_estimators", algorithm === "adaboost" ? 50 : 100);
    if (rowCount * resolution * resolution * trees > 150_000_000) return "Local ensemble prediction work exceeds the reviewed budget; reduce rows, grid resolution or estimator count.";
  }
  if (algorithm === "knn") {
    if (rowCount * resolution * resolution * 2 > 15_000_000) return "KNN distance work exceeds the reviewed budget; reduce grid resolution.";
  }
  return null;
}

/** Explain whether hand-drawn two-dimensional points fit the shared local classifier budget. */
export function localCustomPointsLimitReason(input: {
  algorithm: string;
  hyperparameters: Record<string, number | undefined>;
  rowCount: number;
  resolution: number;
  classCounts: number[];
}): string | null {
  if (!Number.isInteger(input.rowCount) || input.rowCount < 10) return "Draw at least 10 points to fit and display a classifier locally.";
  if (input.classCounts.length !== 2 || input.classCounts.some((count) => !Number.isInteger(count) || count < 2)) {
    return "Add at least two plotted points in both classes before running locally.";
  }
  const { classCounts, ...limits } = input;
  return localUploadedClassificationLimitReason({ ...limits, classCount: classCounts.length });
}

/** True when a synthetic selection maps to a fixed worker command, even if over budget. */
export function isLocalFirstCandidate(selection: LocalFirstSelection): boolean {
  const { family, algorithm, datasetName, dataSource, hasUploadedDataset, hasCustomDataset } = selection;
  if (dataSource !== "synthetic" || hasUploadedDataset || hasCustomDataset) return false;
  if (family === "classification" && (isLocalSyntheticClassificationDataset(datasetName) || isLocalBuiltinClassificationDataset(datasetName))) {
    return isLocalClassifierAlgorithm(algorithm);
  }
  if (family === "regression" && ["sine", "diabetes", "diabetes-full"].includes(datasetName)) {
    return ["linear-regression", "ridge", "lasso", "elastic-net", "svr-linear", "svr-rbf", "svr-poly", "decision-tree-regressor", "knn-regressor", "random-forest-regressor", "gradient-boosting-regressor", "gaussian-process-regressor", "mlp-regressor"].includes(algorithm);
  }

  if (family === "dim-reduction" && (LOCAL_DIM_REDUCTION_ALGORITHMS as readonly string[]).includes(algorithm)
    && isLocalDimReductionDataset(datasetName)) {
    return true;
  }
  return family === "clustering" && isLocalDimReductionDataset(datasetName)
    && ["kmeans", "dbscan", "agglomerative", "gmm", "spectral"].includes(algorithm);
}

/** Explain which fixed-worker bound prevents an otherwise supported run. */
export function localFirstRunLimitReason(selection: LocalFirstSelection): string | null {
  const { family, algorithm, datasetName, dataSource, hasUploadedDataset, hasCustomDataset, nSamples, resolution, noise, hyperparameters } = selection;
  if (!isLocalFirstCandidate(selection)) return "This experiment does not have a local worker route yet.";
  if (dataSource !== "synthetic" || hasUploadedDataset || hasCustomDataset) return "The local pilot currently uses its built-in synthetic data only.";
  if (!Number.isInteger(nSamples) || nSamples < 10 || nSamples > 1000) return "Local runs require between 10 and 1,000 samples.";
  if (family !== "dim-reduction" && (!Number.isInteger(resolution) || resolution < 10 || resolution > 120)) return "Local grid resolution must be between 10 and 120.";
  if (!Number.isFinite(noise) || noise < 0 || noise > 5) return "The local regression noise value must be between 0 and 5.";

  if (family === "dim-reduction") {
    const allowed = algorithm === "tsne" ? ["perplexity"]
      : ["umap", "isomap"].includes(algorithm) ? ["n_neighbors"] : [];
    if (Object.keys(hyperparameters).some((key) => !allowed.includes(key))) return "The selected reducer received an unsupported local parameter.";
    if (["tsne", "isomap"].includes(algorithm) && nSamples > 400) return `${algorithm} is limited to 400 rows in the local worker to bound pairwise neighborhood work.`;
    if (algorithm === "tsne") {
      const perplexity = hyperparameters.perplexity ?? 30;
      if (!Number.isInteger(perplexity) || perplexity < 1 || perplexity > Math.min(50, nSamples - 1)) return "t-SNE perplexity must be an integer from 1 to the smaller of 50 or the sample count minus one.";
    }
    if (["umap", "isomap"].includes(algorithm)) {
      const neighbors = hyperparameters.n_neighbors ?? (algorithm === "umap" ? 15 : 5);
      if (!Number.isInteger(neighbors) || neighbors < 2 || neighbors > Math.min(50, nSamples - 1)) return "Neighbor count must be from 2 to the smaller of 50 or the sample count minus one.";
    }
    if (algorithm === "lda" && !supportsLocalLdaDataset(datasetName)) return "LDA needs a dataset with at least three target classes in the local lesson.";
    return null;
  }

  if (family === "classification" && isLocalSyntheticClassificationDataset(datasetName)) {
    const classCount = localBuiltin2dDatasetCapability(datasetName)!.classCount;
    const minimumRows = localSyntheticClassificationMinimumRows(datasetName)!;
    if (nSamples < minimumRows) return `${datasetName} requires at least ${minimumRows} samples so each of its ${classCount} classes has enough examples for the local classifier fit.`;
    if (algorithm === "random-forest") {
      const trees = hyperparameters.n_estimators ?? 100;
      const parameterError = localClassifierParameterError(algorithm, hyperparameters, { rowCount: nSamples });
      if (parameterError) return parameterError;
      if (trees * resolution * resolution > 1_500_000) return "Local Random Forest prediction work exceeds its reviewed cap; reduce tree count or grid resolution.";
      return null;
    }
    return localUploadedClassificationLimitReason({ algorithm, hyperparameters, rowCount: nSamples, resolution, classCount });
  }

  if (family === "classification" && isLocalBuiltinClassificationDataset(datasetName)) {
    const rowLimit = localBuiltinClassificationRowLimit(datasetName)!;
    if (nSamples > rowLimit) return `The bundled scikit-learn ${datasetName} dataset has ${rowLimit} rows; choose between 10 and ${rowLimit} samples.`;
    const classCount = localBuiltin2dDatasetCapability(datasetName)!.classCount;
    return localUploadedClassificationLimitReason({ algorithm, hyperparameters, rowCount: nSamples, resolution, classCount });
  }

  if (family === "regression" && ["sine", "diabetes", "diabetes-full"].includes(datasetName)) {
    if (datasetName !== "sine" && nSamples > 442) return "The bundled sklearn Diabetes datasets contain 442 rows; choose between 10 and 442 samples.";
    if (algorithm === "linear-regression") return Object.keys(hyperparameters).length === 0 ? null : "Linear Regression does not accept local hyperparameters.";
    if (["ridge", "lasso"].includes(algorithm)) {
      const alpha = hyperparameters.alpha ?? 1;
      if (Object.keys(hyperparameters).some((key) => key !== "alpha")) return `${algorithm} accepts only alpha in this local run.`;
      if (!Number.isFinite(alpha) || alpha < (algorithm === "ridge" ? Number.EPSILON : 0.01) || alpha > 100) return `${algorithm} alpha must be between ${algorithm === "ridge" ? "0 (exclusive)" : "0.01"} and 100.`;
      return null;
    }
    if (algorithm === "elastic-net") {
      const alpha = hyperparameters.alpha ?? 1;
      const l1Ratio = hyperparameters.l1_ratio ?? 0.5;
      if (Object.keys(hyperparameters).some((key) => !["alpha", "l1_ratio"].includes(key))) return "ElasticNet accepts only alpha and l1_ratio in this local run.";
      if (!Number.isFinite(alpha) || alpha < 0.01 || alpha > 100) return "ElasticNet alpha must be between 0.01 and 100.";
      if (!Number.isFinite(l1Ratio) || l1Ratio < 0 || l1Ratio > 1) return "ElasticNet l1_ratio must be between 0 and 1.";
      return null;
    }
    if (["svr-linear", "svr-rbf", "svr-poly"].includes(algorithm)) {
      const c = hyperparameters.C ?? 1;
      const degree = hyperparameters.degree ?? 3;
      const validKeys = algorithm === "svr-poly" ? ["C", "degree"] : ["C"];
      if (Object.keys(hyperparameters).some((key) => !validKeys.includes(key))) return `${algorithm} received an unsupported local parameter.`;
      if (!Number.isFinite(c) || c < 0.01 || c > 100) return "SVR C must be between 0.01 and 100.";
      if (algorithm === "svr-poly" && (!Number.isInteger(degree) || degree < 2 || degree > 5)) return "Polynomial SVR degree must be an integer from 2 to 5.";
      if (nSamples * resolution * resolution * 2 > 15_000_000) return "SVR prediction work exceeds its reviewed cap; reduce samples or grid resolution.";
      return null;
    }
    if (algorithm === "decision-tree-regressor") {
      const depth = hyperparameters.max_depth ?? 5;
      if (Object.keys(hyperparameters).some((key) => key !== "max_depth")) return "Decision Tree Regressor accepts only max_depth in this local run.";
      if (!Number.isInteger(depth) || depth < 1 || depth > 20) return "Decision Tree Regressor depth must be an integer from 1 to 20.";
      return null;
    }
    if (algorithm === "knn-regressor") {
      const neighbors = hyperparameters.n_neighbors ?? 5;
      if (Object.keys(hyperparameters).some((key) => key !== "n_neighbors")) return "KNN Regressor accepts only n_neighbors in this local run.";
      if (!Number.isInteger(neighbors) || neighbors < 1 || neighbors > Math.min(30, nSamples)) return `KNN Regressor n_neighbors must be an integer from 1 to the smaller of 30 or ${nSamples} training samples.`;
      if (nSamples * resolution * resolution * 2 > 15_000_000) return "KNN prediction work exceeds its reviewed cap; reduce samples or grid resolution.";
      return null;
    }
    if (["random-forest-regressor", "gradient-boosting-regressor"].includes(algorithm)) {
      const trees = hyperparameters.n_estimators ?? 100;
      if (Object.keys(hyperparameters).some((key) => key !== "n_estimators")) return "Tree ensemble regressors accept only n_estimators in this local run.";
      if (!Number.isInteger(trees) || trees < 1 || trees > 100) return "Tree ensemble n_estimators must be an integer from 1 to 100 in the local pilot.";
      if (nSamples * resolution * resolution * trees > 150_000_000) return "Tree ensemble prediction work exceeds its reviewed cap; reduce sample count, tree count, or grid resolution.";
      return null;
    }
    if (algorithm === "gaussian-process-regressor") {
      const alpha = hyperparameters.alpha ?? 0.01;
      if (Object.keys(hyperparameters).some((key) => key !== "alpha")) return "Gaussian Process Regressor accepts only alpha in this local run.";
      if (!Number.isFinite(alpha) || alpha < 0.0001 || alpha > 1) return "Gaussian Process alpha must be between 0.0001 and 1.";
      if (nSamples > 200 || resolution > 60 || nSamples ** 3 + resolution ** 2 * nSamples ** 2 > 150_000_000) return "Gaussian Process exceeds its local cubic-fit and posterior-grid budget; reduce samples or grid resolution (maximum 200 samples and 60 grid points).";
      return null;
    }
    if (algorithm === "mlp-regressor") {
      const hidden = hyperparameters.hidden_layer_sizes ?? 100;
      if (Object.keys(hyperparameters).some((key) => key !== "hidden_layer_sizes")) return "MLP Regressor accepts only hidden_layer_sizes in this local run.";
      if (!Number.isInteger(hidden) || hidden < 1 || hidden > 100) return "MLP Regressor hidden_layer_sizes must be an integer from 1 to 100 in the local pilot.";
      if (nSamples > 250 || resolution > 60 || 3 * (nSamples * hidden * 500 + resolution ** 2 * hidden) > 30_000_000) return "MLP Regressor exceeds its local training and prediction-work budget; reduce samples, hidden units, or grid resolution.";
      return null;
    }
    return "This regression model is not enabled in the local pilot.";
  }

  if (family === "clustering" && isLocalDimReductionDataset(datasetName)) {
    if (algorithm === "dbscan") {
      const eps = hyperparameters.eps ?? 0.5;
      const minSamples = hyperparameters.min_samples ?? 5;
      if (Object.keys(hyperparameters).some((key) => !["eps", "min_samples"].includes(key))) return "DBSCAN accepts only eps and min_samples in this local run.";
      if (!Number.isFinite(eps) || eps < 0.1 || eps > 5 || !Number.isInteger(minSamples) || minSamples < 1 || minSamples > 20) return "DBSCAN eps must be 0.1–5 and min_samples must be 1–20.";
      if (nSamples > 500 || nSamples * resolution * resolution > 2_000_000) return "DBSCAN is limited to 500 rows and 2 million grid assignment operations locally.";
      return null;
    }
    if (!["kmeans", "agglomerative", "gmm", "spectral"].includes(algorithm)) return "This clustering algorithm has no shared local implementation yet.";
    const clusters = hyperparameters.n_clusters ?? 3;
    if (Object.keys(hyperparameters).some((key) => key !== "n_clusters")) return "This clustering algorithm accepts only n_clusters in this local run.";
    if (!Number.isInteger(clusters) || clusters < 2 || clusters > 10 || clusters >= nSamples) return "Local clustering requires 2–10 clusters, fewer than the number of samples.";
    if (algorithm !== "kmeans" && nSamples > 500) return "This clustering algorithm is limited to 500 rows locally.";
    if (algorithm === "spectral" && nSamples > 250) return "Spectral clustering is limited to 250 rows to bound pairwise affinity work.";
    return null;
  }
  return "This experiment does not have a local worker route yet.";
}

/** Explain the exact reviewed bounds for the synthetic held-out Autopsy worker. */
export function localSyntheticAutopsyLimitReason(selection: LocalFirstSelection): string | null {
  const { family, algorithm, datasetName, dataSource, hasUploadedDataset, hasCustomDataset, nSamples, noise, hyperparameters } = selection;
  if (family !== "classification" || dataSource !== "synthetic" || hasUploadedDataset || hasCustomDataset
    || !isLocalSyntheticClassificationDataset(datasetName)) {
    return "Local held-out Autopsy requires one of the nine seeded synthetic classification datasets.";
  }
  if (!LOCAL_AUTOPSY_CLASSIFIERS.includes(algorithm as typeof LOCAL_AUTOPSY_CLASSIFIERS[number])) {
    return "Local held-out Autopsy supports 13 bounded classifiers; Gaussian Process and MLP remain excluded.";
  }
  if (!Number.isInteger(nSamples) || nSamples > 1000) return "Local held-out Autopsy is limited to 1,000 rows.";
  const classCount = localSyntheticClassificationClassCount(datasetName)!;
  const minimumRows = Math.max(10, classCount * 4);
  if (nSamples < minimumRows) return `${datasetName} held-out Autopsy requires at least ${minimumRows} rows for its stratified split.`;
  if (!Number.isFinite(noise) || noise < 0 || noise > 5) return "Local held-out Autopsy noise must be between 0 and 5.";
  if (["rbf-svm", "linear-svm", "poly-svm", "extra-trees", "adaboost", "gradient-boosting"].includes(algorithm) && nSamples > 400) {
    return "SVM and non-Random-Forest ensemble Autopsy fits are limited to 400 rows.";
  }
  if (["qda", "perceptron"].includes(algorithm) && nSamples < 12) return `${algorithm} Autopsy needs at least 12 rows for its stratified training fit.`;
  const trainRows = nSamples - Math.ceil(nSamples * 0.25);
  const parameterError = localClassifierParameterError(algorithm, hyperparameters, { rowCount: trainRows });
  if (parameterError) return parameterError;
  if (["random-forest", "extra-trees", "adaboost", "gradient-boosting"].includes(algorithm)) {
    const trees = hyperparameters.n_estimators ?? (algorithm === "adaboost" ? 50 : 100);
    if (trees > 100) return "Local Autopsy ensemble fits are limited to 100 estimators.";
  }
  if (algorithm === "knn" && (hyperparameters.n_neighbors ?? 5) >= trainRows) {
    return "KNN neighbors must be lower than the stratified training row count.";
  }
  return null;
}

/** Explain the reviewed limits for held-out Autopsy on bundled sklearn datasets. */
export function localBuiltinAutopsyLimitReason(selection: LocalFirstSelection): string | null {
  const { family, algorithm, datasetName, dataSource, hasUploadedDataset, hasCustomDataset, nSamples, noise, hyperparameters } = selection;
  if (family !== "classification" || dataSource !== "synthetic" || hasUploadedDataset || hasCustomDataset
    || !isLocalBuiltinClassificationDataset(datasetName)) {
    return "Local bundled-data Autopsy requires Iris, Wine, or Breast Cancer from the registered scikit-learn datasets.";
  }
  if (!LOCAL_AUTOPSY_CLASSIFIERS.includes(algorithm as typeof LOCAL_AUTOPSY_CLASSIFIERS[number])) {
    return "Local bundled-data Autopsy supports 13 bounded classifiers; Gaussian Process and MLP remain excluded.";
  }
  const capability = localBuiltinClassificationCapability(datasetName)!;
  const minimumRows = Math.max(10, capability.classCount * 4);
  if (!Number.isInteger(nSamples) || nSamples < minimumRows || nSamples > capability.rows) {
    return `${datasetName} contains ${capability.rows} registered rows; choose at least ${minimumRows} and no more than the available row count.`;
  }
  if (noise !== 0) return "Registered scikit-learn source rows are evaluated unchanged; bundled-data Autopsy requires noise fixed at zero.";
  if (["rbf-svm", "linear-svm", "poly-svm", "extra-trees", "adaboost", "gradient-boosting", "random-forest"].includes(algorithm) && nSamples > 400) {
    return "Local SVM and ensemble Autopsy fits are limited to 400 bundled rows.";
  }
  const trainRows = nSamples - Math.ceil(nSamples * 0.25);
  const parameterError = localClassifierParameterError(algorithm, hyperparameters, { rowCount: trainRows });
  if (parameterError) return parameterError;
  if (["qda", "perceptron"].includes(algorithm) && nSamples < 12) {
    return `${algorithm} Autopsy needs at least 12 bundled rows for its stratified training fit.`;
  }
  if (algorithm === "knn" && (hyperparameters.n_neighbors ?? 5) >= trainRows) {
    return "KNN neighbors must be lower than the stratified training row count.";
  }
  return null;
}

/** Explain whether the selected classification data source fits the local Autopsy path. */
export function localAutopsyLimitReason(selection: LocalFirstSelection): string | null {
  if (isLocalBuiltinClassificationDataset(selection.datasetName)) return localBuiltinAutopsyLimitReason(selection);
  return localSyntheticAutopsyLimitReason(selection);
}

/** Return a reviewed reason when a legacy regression evaluation is too costly locally. */
export function localRegressionEvaluationLimitReason(
  selection: LocalFirstSelection,
  operation: "learning-curve" | "cross-validation",
  folds = 5,
): string | null {
  if (selection.family !== "regression" || !isLocalFirstCandidate(selection)) {
    return "This regression evaluation has no local worker route for the selected dataset.";
  }
  // These operations refit on observations and do not predict a display grid.
  // Reuse the shared algorithm/parameter validation with the smallest legal
  // grid, then apply evaluation-specific fit budgets below.
  const runLimit = localFirstRunLimitReason({ ...selection, resolution: 10 });
  if (runLimit) return runLimit;
  if (!Number.isInteger(folds) || folds < 3 || folds > 10 || folds > selection.nSamples) {
    return "Local regression cross-validation supports 3 to 10 folds, no greater than the row count.";
  }
  const { algorithm, nSamples, hyperparameters } = selection;
  if (operation === "learning-curve" && nSamples > 300) {
    return "Local regression learning curves are limited to 300 rows because they fit up to 50 estimators.";
  }
  if (operation === "cross-validation" && nSamples > 442) {
    return "Local regression cross-validation is limited to 442 rows.";
  }
  if (algorithm.startsWith("svr-") && nSamples > (operation === "learning-curve" ? 200 : 400)) {
    return "Local SVR evaluation is limited to 200 learning-curve rows or 400 cross-validation rows.";
  }
  if (algorithm === "gaussian-process-regressor"
    && (operation !== "cross-validation" || nSamples > 100 || nSamples ** 3 * folds > 12_000_000)) {
    return "Gaussian Process supports only cross-validation up to 100 rows; repeated learning curves exceed the cubic-fit budget.";
  }
  const hidden = hyperparameters.hidden_layer_sizes ?? 100;
  if (algorithm === "mlp-regressor"
    && (operation !== "cross-validation" || nSamples > 150 || folds * 3 * nSamples * hidden * 500 > 30_000_000)) {
    return "MLP Regressor supports only bounded cross-validation up to 150 rows; repeated learning curves exceed the iterative training budget.";
  }
  const trees = hyperparameters.n_estimators ?? 100;
  if (["random-forest-regressor", "gradient-boosting-regressor"].includes(algorithm)
    && nSamples * trees * folds * (operation === "learning-curve" ? 5 : 1) > 5_000_000) {
    return "Tree ensemble evaluation exceeds the local repeated-fit budget; reduce rows or estimator count.";
  }
  if (algorithm === "knn-regressor" && (hyperparameters.n_neighbors ?? 5) >= Math.floor(nSamples * (folds - 1) / folds)) {
    return "KNN Regressor neighbors cannot exceed the smallest local cross-validation training split.";
  }
  return null;
}

/** Return a model-specific reason before fitting a repeated local classification learning curve. */
export function localClassificationLearningCurveLimitReason(selection: LocalFirstSelection): string | null {
  if (selection.family !== "classification" || !isLocalFirstCandidate(selection)
    || !isLocalSyntheticClassificationDataset(selection.datasetName)) {
    return "This classification learning curve has no local worker route for the selected dataset.";
  }
  const runLimit = localFirstRunLimitReason({ ...selection, resolution: 10 });
  if (runLimit) return runLimit;
  if (!LOCAL_AUTOPSY_CLASSIFIERS.includes(selection.algorithm as typeof LOCAL_AUTOPSY_CLASSIFIERS[number])) {
    return "Local learning curves support 13 reviewed classifiers; Gaussian Process and MLP are excluded from repeated fitting.";
  }
  const classCount = localSyntheticClassificationClassCount(selection.datasetName)!;
  if (selection.nSamples < Math.max(20, classCount * 5)) {
    return `Local classification learning curves need at least five rows per class and 20 rows overall (${selection.datasetName} has ${classCount} classes).`;
  }
  if (selection.nSamples > 250) return "Local classification learning curves are limited to 250 rows because they fit up to 50 estimators.";
  const { algorithm, hyperparameters, nSamples } = selection;
  if (["rbf-svm", "linear-svm", "poly-svm"].includes(algorithm) && nSamples > 120) {
    return "Local SVM learning curves are limited to 120 rows because probability fitting repeats inside every fold.";
  }
  if (["extra-trees", "adaboost", "gradient-boosting"].includes(algorithm) && nSamples > 100) {
    return "Local non-Random-Forest ensemble learning curves are limited to 100 rows.";
  }
  if (["random-forest", "extra-trees", "adaboost", "gradient-boosting"].includes(algorithm)) {
    const estimators = hyperparameters.n_estimators ?? (algorithm === "adaboost" ? 50 : 100);
    if (estimators > 25) return "Local repeated ensemble fits are limited to 25 estimators per model.";
    if (nSamples * estimators * 30 > 5_000_000) return "Local ensemble learning-curve work exceeds the repeated-fit budget.";
  }
  if (algorithm === "perceptron" && nSamples > 120) {
    return "Perceptron learning curves are limited to 120 rows because probability calibration fits three internal models per fold.";
  }
  if (algorithm === "knn" && nSamples ** 2 * 30 > 5_000_000) {
    return "KNN learning-curve distance work exceeds the repeated-fit budget; reduce the row count.";
  }
  return null;
}

/** Return a reviewed reason when fold surfaces or repeated classifier fits exceed local budgets. */
export function localClassificationCrossValidationLimitReason(
  selection: LocalFirstSelection,
  folds = 5,
): string | null {
  if (selection.family !== "classification" || !isLocalFirstCandidate(selection)
    || !isLocalSyntheticClassificationDataset(selection.datasetName)) {
    return "This classification cross-validation has no local worker route for the selected dataset.";
  }
  const runLimit = localFirstRunLimitReason({ ...selection, resolution: 10 });
  if (runLimit) return runLimit;
  if (!Number.isInteger(folds) || folds < 3 || folds > 10) {
    return "Local classification cross-validation supports 3 to 10 folds.";
  }
  if (!LOCAL_AUTOPSY_CLASSIFIERS.includes(selection.algorithm as typeof LOCAL_AUTOPSY_CLASSIFIERS[number])) {
    return "Local cross-validation supports 13 reviewed classifiers; Gaussian Process and MLP are excluded from repeated fitting.";
  }
  const classCount = localSyntheticClassificationClassCount(selection.datasetName)!;
  if (selection.nSamples < Math.max(20, classCount * folds)) {
    return `Local classification cross-validation needs at least ${folds} rows per class and 20 rows overall.`;
  }
  if (selection.nSamples > 250) return "Local classification cross-validation is limited to 250 rows.";
  const { algorithm, hyperparameters, nSamples } = selection;
  if (["rbf-svm", "linear-svm", "poly-svm"].includes(algorithm) && nSamples > 120) {
    return "Local SVM cross-validation is limited to 120 rows because probability fitting repeats inside every fold.";
  }
  if (["extra-trees", "adaboost", "gradient-boosting"].includes(algorithm) && nSamples > 100) {
    return "Local non-Random-Forest ensemble cross-validation is limited to 100 rows.";
  }
  if (["random-forest", "extra-trees", "adaboost", "gradient-boosting"].includes(algorithm)) {
    const estimators = hyperparameters.n_estimators ?? (algorithm === "adaboost" ? 50 : 100);
    if (estimators > 25) return "Local cross-validation ensemble fits are limited to 25 estimators per model.";
    if (nSamples * estimators * folds + 2500 * estimators * folds > 5_000_000) {
      return "Local ensemble cross-validation exceeds the fold-fit and decision-surface work budget.";
    }
  }
  if (algorithm === "perceptron" && nSamples > 120) {
    return "Local Perceptron cross-validation is limited to 120 rows because probability calibration repeats inside every fold.";
  }
  if (algorithm === "knn" && (hyperparameters.n_neighbors ?? 5) > Math.floor(nSamples * (folds - 1) / folds)) {
    return "KNN neighbors cannot exceed the smallest local cross-validation training fold.";
  }
  if (algorithm === "knn" && nSamples * 2500 * folds * 2 > 15_000_000) {
    return "Local KNN cross-validation decision-surface work exceeds its distance budget.";
  }
  return null;
}

/** Bound the existing one-fit classifier coefficient/importance summary locally. */
export function localClassificationCoefficientsLimitReason(selection: LocalFirstSelection): string | null {
  if (selection.family !== "classification" || !isLocalFirstCandidate(selection)
    || !isLocalSyntheticClassificationDataset(selection.datasetName)) {
    return "Classifier coefficients have no local route for the selected dataset.";
  }
  const runLimit = localFirstRunLimitReason({ ...selection, resolution: 10 });
  if (runLimit) return runLimit;
  const classCount = localSyntheticClassificationClassCount(selection.datasetName)!;
  if (["qda", "perceptron"].includes(selection.algorithm) && selection.nSamples < Math.max(12, classCount * 5)) {
    return `${selection.algorithm} needs at least five rows per class and 12 rows overall for a stable local fit.`;
  }
  return null;
}

/** True only for fixed worker commands whose current input and parameters fit reviewed limits. */
export function supportsLocalFirstRun(selection: LocalFirstSelection): boolean {
  return isLocalFirstCandidate(selection) && localFirstRunLimitReason(selection) === null;
}

/** True when the existing local Autopsy path can evaluate this bounded split. */
export function supportsLocalHeldoutMetrics(selection: LocalFirstSelection): boolean {
  return selection.family === "classification" && localAutopsyLimitReason(selection) === null;
}

/** Eligibility for a stratified holdout over the mapped numeric CSV rows. */
export function supportsLocalUploadedHoldout(input: {
  algorithm: string;
  hyperparameters: Record<string, number | undefined>;
  X: number[][];
  y: number[];
  testFraction?: number;
}): boolean {
  const { algorithm, hyperparameters, X, y } = input;
  const testFraction = input.testFraction ?? 0.25;
  const budget = localClassifierBudget(algorithm, "uploaded-csv");
  if (!budget || !LOCAL_AUTOPSY_CLASSIFIERS.includes(algorithm as typeof LOCAL_AUTOPSY_CLASSIFIERS[number])
    || X.length < 10 || X.length > budget.rows || y.length !== X.length
    || !Number.isFinite(testFraction) || testFraction < 0.1 || testFraction > 0.5) return false;
  const dimensions = X[0]?.length;
  if (!Number.isInteger(dimensions) || dimensions! < 2 || dimensions! > 10
    || X.some((row) => !Array.isArray(row) || row.length !== dimensions || row.some((value) => !Number.isFinite(value)))) return false;
  if (y.some((value) => !Number.isInteger(value) || value < 0 || value > 9)) return false;
  const labels = [...new Set(y)].sort((left, right) => left - right);
  if (labels.length < 2 || labels.length > budget.classes || labels.some((value, index) => value !== index)) return false;
  const testRows = Math.ceil(X.length * testFraction);
  const trainRows = X.length - testRows;
  if (testRows < labels.length || trainRows < labels.length
    || labels.some((label) => y.filter((value) => value === label).length < 2)) return false;
  const minimumTrainingCounts = labels.map((label) => {
    const count = y.filter((value) => value === label).length;
    return count - Math.ceil(count * testFraction);
  });
  if (algorithm === "perceptron" && (X.length < 12 || minimumTrainingCounts.some((count) => count < 3))) return false;
  if (algorithm === "qda" && minimumTrainingCounts.some((count) => count < dimensions! + 1)) return false;
  return localClassifierParameterError(algorithm, hyperparameters, { rowCount: trainRows }) === null;
}

/** Eligibility for seeded 75/25 permutation repeats over the exact mapped CSV rows. */
export function supportsLocalUploadedPermutationImportance(input: {
  algorithm: string;
  hyperparameters: Record<string, number | undefined>;
  X: number[][];
  y: number[];
  repeats: number;
}): boolean {
  const { algorithm, hyperparameters, X, y, repeats } = input;
  if (!LOCAL_AUTOPSY_CLASSIFIERS.includes(algorithm as typeof LOCAL_AUTOPSY_CLASSIFIERS[number])
    || !Number.isInteger(repeats) || repeats < 2 || repeats > 5
    || X.length < 12 || y.length !== X.length) return false;
  const budget = localClassifierBudget(algorithm, "uploaded-csv");
  const dimensions = X[0]?.length;
  if (!budget || X.length > budget.rows || !Number.isInteger(dimensions) || dimensions! < 2 || dimensions! > 10
    || X.some((row) => !Array.isArray(row) || row.length !== dimensions || row.some((value) => !Number.isFinite(value)))) return false;
  if (y.some((value) => !Number.isInteger(value) || value < 0 || value > 9)) return false;
  const labels = [...new Set(y)].sort((left, right) => left - right);
  if (labels.length < 2 || labels.length > budget.classes || labels.some((value, index) => value !== index)) return false;
  const classCounts = labels.map((label) => y.filter((value) => value === label).length);
  const testRows = Math.ceil(X.length * 0.25);
  const trainRows = X.length - testRows;
  if (classCounts.some((count) => count < 3) || testRows < labels.length || trainRows < labels.length
    || testRows * dimensions! * repeats > 50_000) return false;
  const minimumTrainingCounts = classCounts.map((count) => count - Math.ceil(count * 0.25));
  if (algorithm === "qda" && minimumTrainingCounts.some((count) => count < dimensions! + 1)) return false;
  if (algorithm === "knn" && (hyperparameters.n_neighbors ?? 5) >= trainRows) return false;
  return localClassifierParameterError(algorithm, hyperparameters, { rowCount: trainRows }) === null;
}

/** Eligibility for bounded calibration diagnostics over the exact mapped binary CSV rows. */
export function supportsLocalUploadedCalibration(input: {
  algorithm: string;
  hyperparameters: Record<string, number | undefined>;
  X: number[][];
  y: number[];
  bins: number;
}): boolean {
  const { algorithm, hyperparameters, X, y, bins } = input;
  if (!LOCAL_AUTOPSY_CLASSIFIERS.includes(algorithm as typeof LOCAL_AUTOPSY_CLASSIFIERS[number])
    || !Number.isInteger(bins) || bins < 2 || bins > 20
    || X.length < 12 || y.length !== X.length) return false;
  const budget = localClassifierBudget(algorithm, "uploaded-csv");
  const dimensions = X[0]?.length;
  if (!budget || X.length > budget.rows || !Number.isInteger(dimensions) || dimensions! < 2 || dimensions! > 10
    || X.some((row) => !Array.isArray(row) || row.length !== dimensions || row.some((value) => !Number.isFinite(value)))) return false;
  if (y.some((value) => !Number.isInteger(value) || value < 0 || value > 1)) return false;
  const labels = [...new Set(y)].sort((left, right) => left - right);
  if (labels.length !== 2 || labels[0] !== 0 || labels[1] !== 1) return false;
  const classCounts = labels.map((label) => y.filter((value) => value === label).length);
  const testRows = Math.ceil(X.length * 0.25);
  const trainRows = X.length - testRows;
  if (classCounts.some((count) => count < 3) || testRows < 2 || trainRows < 2) return false;
  const minimumTrainingCounts = classCounts.map((count) => count - Math.ceil(count * 0.25));
  if (algorithm === "perceptron" && minimumTrainingCounts.some((count) => count < 3)) return false;
  if (algorithm === "qda" && minimumTrainingCounts.some((count) => count < dimensions! + 1)) return false;
  if (algorithm === "knn" && (hyperparameters.n_neighbors ?? 5) >= trainRows) return false;
  return localClassifierParameterError(algorithm, hyperparameters, { rowCount: trainRows }) === null;
}

/** Eligibility for exploratory, feature-defined group diagnostics on mapped CSV rows. */
export function supportsLocalUploadedFairness(input: {
  algorithm: string;
  hyperparameters: Record<string, number | undefined>;
  X: number[][];
  y: number[];
  groupFeatureIndex: number;
  groupQuantile: number;
}): boolean {
  const { algorithm, hyperparameters, X, y, groupFeatureIndex, groupQuantile } = input;
  if (!LOCAL_AUTOPSY_CLASSIFIERS.includes(algorithm as typeof LOCAL_AUTOPSY_CLASSIFIERS[number])
    || X.length < 40 || y.length !== X.length
    || !Number.isInteger(groupFeatureIndex) || groupFeatureIndex < 0
    || !Number.isFinite(groupQuantile) || groupQuantile < 0.25 || groupQuantile > 0.75) return false;
  const budget = localClassifierBudget(algorithm, "uploaded-csv");
  const dimensions = X[0]?.length;
  if (!budget || X.length > budget.rows || !Number.isInteger(dimensions) || dimensions! < 2 || dimensions! > 10
    || groupFeatureIndex >= dimensions!
    || X.some((row) => !Array.isArray(row) || row.length !== dimensions || row.some((value) => !Number.isFinite(value)))) return false;
  if (y.some((value) => !Number.isInteger(value) || value < 0 || value > 1)) return false;
  const labels = [...new Set(y)].sort((left, right) => left - right);
  if (labels.length !== 2 || labels[0] !== 0 || labels[1] !== 1) return false;
  const classCounts = labels.map((label) => y.filter((value) => value === label).length);
  const testRows = Math.ceil(X.length * 0.25);
  const trainRows = X.length - testRows;
  if (classCounts.some((count) => count < 4) || testRows < 4 || trainRows < 4) return false;
  const minimumTrainingCounts = classCounts.map((count) => count - Math.ceil(count * 0.25));
  if (algorithm === "perceptron" && minimumTrainingCounts.some((count) => count < 3)) return false;
  if (algorithm === "qda" && minimumTrainingCounts.some((count) => count < dimensions! + 1)) return false;
  if (algorithm === "knn" && (hyperparameters.n_neighbors ?? 5) >= trainRows) return false;
  return localClassifierParameterError(algorithm, hyperparameters, { rowCount: trainRows }) === null;
}

/** True when the mapped binary CSV holdout can fit a bounded shift comparison. */
export function supportsLocalUploadedRobustness(input: {
  algorithm: string;
  hyperparameters: Record<string, number | undefined>;
  X: number[][];
  y: number[];
}): boolean {
  const { algorithm, hyperparameters, X, y } = input;
  if (!LOCAL_AUTOPSY_CLASSIFIERS.includes(algorithm as typeof LOCAL_AUTOPSY_CLASSIFIERS[number])
    || X.length < 40 || y.length !== X.length) return false;
  const budget = localClassifierBudget(algorithm, "uploaded-csv");
  const dimensions = X[0]?.length;
  if (!budget || X.length > budget.rows || !Number.isInteger(dimensions) || dimensions! < 2 || dimensions! > 10
    || X.some((row) => !Array.isArray(row) || row.length !== dimensions || row.some((value) => !Number.isFinite(value)))) return false;
  if (y.some((value) => !Number.isInteger(value) || value < 0 || value > 1)) return false;
  const labels = [...new Set(y)].sort((left, right) => left - right);
  if (labels.length !== 2 || labels[0] !== 0 || labels[1] !== 1) return false;
  const classCounts = labels.map((label) => y.filter((value) => value === label).length);
  const testRows = Math.ceil(X.length * 0.25);
  const trainRows = X.length - testRows;
  if (classCounts.some((count) => count < 4) || testRows < 4 || trainRows < 4) return false;
  const minimumTrainingCounts = classCounts.map((count) => count - Math.ceil(count * 0.25));
  if (algorithm === "perceptron" && minimumTrainingCounts.some((count) => count < 3)) return false;
  if (algorithm === "qda" && minimumTrainingCounts.some((count) => count < dimensions! + 1)) return false;
  if (algorithm === "knn" && (hyperparameters.n_neighbors ?? 5) >= trainRows) return false;
  return localClassifierParameterError(algorithm, hyperparameters, { rowCount: trainRows }) === null;
}

/** True when shared Python can safely compute bounded held-out permutation importance. */
export function supportsLocalPermutationImportance(selection: LocalFirstSelection): boolean {
  if (selection.family !== "classification" || !isLocalSyntheticClassificationDataset(selection.datasetName)
    || selection.nSamples < 12 || !supportsLocalDiagnosticFit(selection)
    || !LOCAL_AUTOPSY_CLASSIFIERS.includes(selection.algorithm as typeof LOCAL_AUTOPSY_CLASSIFIERS[number])) return false;
  if (selection.algorithm !== "knn") return true;
  return (selection.hyperparameters.n_neighbors ?? 5) < Math.floor(selection.nSamples * 0.75);
}

/** True when shared Python can safely fit a bounded calibration diagnostic holdout. */
export function supportsLocalCalibration(selection: LocalFirstSelection): boolean {
  if (selection.family !== "classification" || !isLocalBinarySyntheticClassificationDataset(selection.datasetName)
    || selection.nSamples < 12 || !supportsLocalDiagnosticFit(selection)
    || !LOCAL_AUTOPSY_CLASSIFIERS.includes(selection.algorithm as typeof LOCAL_AUTOPSY_CLASSIFIERS[number])) return false;
  if (selection.algorithm !== "knn") return true;
  return (selection.hyperparameters.n_neighbors ?? 5) < Math.floor(selection.nSamples * 0.75);
}

/** True when shared Python can safely search a counterfactual on the bounded diagnostic holdout. */
export function supportsLocalCounterfactual(selection: LocalFirstSelection): boolean {
  if (selection.family !== "classification" || !isLocalBinarySyntheticClassificationDataset(selection.datasetName)
    || selection.nSamples < 12 || !supportsLocalDiagnosticFit(selection)
    || !LOCAL_AUTOPSY_CLASSIFIERS.includes(selection.algorithm as typeof LOCAL_AUTOPSY_CLASSIFIERS[number])) return false;
  if (selection.algorithm !== "knn") return true;
  return (selection.hyperparameters.n_neighbors ?? 5) < Math.floor(selection.nSamples * 0.75);
}

/** True when shared Python can safely compute bounded partial dependence on the diagnostic holdout. */
export function supportsLocalPartialDependence(selection: LocalFirstSelection): boolean {
  if (selection.family !== "classification" || !isLocalBinarySyntheticClassificationDataset(selection.datasetName)
    || selection.nSamples < 12 || !supportsLocalDiagnosticFit(selection)
    || !LOCAL_AUTOPSY_CLASSIFIERS.includes(selection.algorithm as typeof LOCAL_AUTOPSY_CLASSIFIERS[number])) return false;
  if (selection.algorithm !== "knn") return true;
  return (selection.hyperparameters.n_neighbors ?? 5) < Math.floor(selection.nSamples * 0.75);
}

/** True when shared Python can safely fit the bounded imbalance diagnostic holdout. */
export function supportsLocalImbalance(selection: LocalFirstSelection): boolean {
  if (selection.family !== "classification" || !isLocalBinarySyntheticClassificationDataset(selection.datasetName)
    || selection.nSamples < 12 || !supportsLocalDiagnosticFit(selection)
    || !LOCAL_AUTOPSY_CLASSIFIERS.includes(selection.algorithm as typeof LOCAL_AUTOPSY_CLASSIFIERS[number])) return false;
  if (selection.algorithm !== "knn") return true;
  return (selection.hyperparameters.n_neighbors ?? 5) < Math.floor(selection.nSamples * 0.75);
}

/** True when shared Python can safely run the bounded hyperparameter search splits. */
export function supportsLocalHyperparameterSearch(selection: LocalFirstSelection): boolean {
  if (selection.family !== "classification" || !isLocalSyntheticClassificationDataset(selection.datasetName)
    || selection.nSamples < 20 || !supportsLocalDiagnosticFit(selection)
    || !LOCAL_AUTOPSY_CLASSIFIERS.includes(selection.algorithm as typeof LOCAL_AUTOPSY_CLASSIFIERS[number])) return false;
  if (selection.algorithm !== "knn") return true;
  return (selection.hyperparameters.n_neighbors ?? 5) < Math.floor(selection.nSamples * 0.6);
}

/** True when the synthetic subgroup holdout can fit within local pilot limits. */
export function supportsLocalFairness(selection: LocalFirstSelection): boolean {
  if (selection.family !== "classification" || !isLocalBinarySyntheticClassificationDataset(selection.datasetName)
    || selection.nSamples < 40 || !supportsLocalDiagnosticFit(selection)
    || !LOCAL_AUTOPSY_CLASSIFIERS.includes(selection.algorithm as typeof LOCAL_AUTOPSY_CLASSIFIERS[number])) return false;
  if (selection.algorithm !== "knn") return true;
  return (selection.hyperparameters.n_neighbors ?? 5) < Math.floor(selection.nSamples * 0.75);
}

/** True when the synthetic shift comparison can fit within local pilot limits. */
export function supportsLocalRobustness(selection: LocalFirstSelection): boolean {
  if (selection.family !== "classification" || !isLocalBinarySyntheticClassificationDataset(selection.datasetName)
    || selection.nSamples < 40 || !supportsLocalDiagnosticFit(selection)
    || !LOCAL_AUTOPSY_CLASSIFIERS.includes(selection.algorithm as typeof LOCAL_AUTOPSY_CLASSIFIERS[number])) return false;
  if (selection.algorithm !== "knn") return true;
  return (selection.hyperparameters.n_neighbors ?? 5) < Math.floor(selection.nSamples * 0.75);
}

/** Diagnostic fits use only the measured holdout data; the visualization grid is irrelevant. */
function supportsLocalDiagnosticFit(selection: LocalFirstSelection): boolean {
  const { algorithm, datasetName, nSamples, hyperparameters } = selection;
  if (!isLocalFirstCandidate(selection) || selection.family !== "classification"
    || !isLocalSyntheticClassificationDataset(datasetName) || !Number.isInteger(nSamples)) return false;
  const minimum = localSyntheticClassificationMinimumRows(datasetName) ?? 10;
  const classCount = localSyntheticClassificationClassCount(datasetName) ?? 0;
  const budget = localClassifierBudget(algorithm, "blobs");
  if (!budget || nSamples < minimum || nSamples > budget.rows || classCount > budget.classes) return false;
  return localClassifierParameterError(algorithm, hyperparameters, { rowCount: Math.floor(nSamples * 0.75) }) === null;
}
