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

/** True when a synthetic selection maps to a fixed worker command, even if over budget. */
export function isLocalFirstCandidate(selection: LocalFirstSelection): boolean {
  const { family, algorithm, datasetName, dataSource, hasUploadedDataset, hasCustomDataset } = selection;
  if (dataSource !== "synthetic" || hasUploadedDataset || hasCustomDataset) return false;
  if (family === "classification" && datasetName === "blobs") {
    return ["logistic-regression", "gaussian-nb", "decision-tree", "knn", "random-forest"].includes(algorithm);
  }
  if (family === "regression" && datasetName === "sine") {
    return ["linear-regression", "ridge", "lasso", "elastic-net", "svr-linear", "svr-rbf", "svr-poly", "decision-tree-regressor"].includes(algorithm);
  }
  return family === "clustering" && datasetName === "blobs" && algorithm === "kmeans";
}

/** True only for fixed worker commands whose current input and parameters fit reviewed limits. */
export function supportsLocalFirstRun(selection: LocalFirstSelection): boolean {
  const { family, algorithm, datasetName, dataSource, hasUploadedDataset, hasCustomDataset, nSamples, resolution, noise, hyperparameters } = selection;
  if (!isLocalFirstCandidate(selection)
    || dataSource !== "synthetic" || hasUploadedDataset || hasCustomDataset
    || !Number.isInteger(nSamples) || nSamples < 10 || nSamples > 1000
    || !Number.isInteger(resolution) || resolution < 10 || resolution > 120
    || !Number.isFinite(noise) || noise < 0 || noise > 5) return false;

  if (family === "classification" && datasetName === "blobs") {
    if (algorithm === "logistic-regression") return Number.isFinite(hyperparameters.C ?? 1) && (hyperparameters.C ?? 1) > 0 && (hyperparameters.C ?? 1) <= 10_000;
    if (algorithm === "gaussian-nb") return Number.isFinite(hyperparameters.var_smoothing ?? 1e-9) && (hyperparameters.var_smoothing ?? 1e-9) >= 0 && (hyperparameters.var_smoothing ?? 1e-9) <= 1;
    if (algorithm === "decision-tree") return Number.isInteger(hyperparameters.max_depth ?? 5) && (hyperparameters.max_depth ?? 5)! >= 1 && (hyperparameters.max_depth ?? 5)! <= 20;
    if (algorithm === "knn") return Number.isInteger(hyperparameters.n_neighbors ?? 5)
      && (hyperparameters.n_neighbors ?? 5)! >= 1 && (hyperparameters.n_neighbors ?? 5)! <= 30
      && (hyperparameters.n_neighbors ?? 5)! < nSamples && nSamples * resolution * resolution * 2 <= 15_000_000;
    if (algorithm === "random-forest") return Number.isInteger(hyperparameters.n_estimators ?? 100)
      && (hyperparameters.n_estimators ?? 100)! >= 1 && (hyperparameters.n_estimators ?? 100)! <= 100
      && (hyperparameters.n_estimators ?? 100)! * resolution * resolution <= 1_500_000;
    return false;
  }

  if (family === "regression" && datasetName === "sine") {
    if (["linear-regression"].includes(algorithm)) return Object.keys(hyperparameters).length === 0;
    if (["ridge", "lasso"].includes(algorithm)) {
      const alpha = hyperparameters.alpha ?? 1;
      return Object.keys(hyperparameters).every((key) => key === "alpha") && Number.isFinite(alpha)
        && alpha >= (algorithm === "ridge" ? Number.EPSILON : 0.01) && alpha <= 100;
    }
    if (algorithm === "elastic-net") {
      const alpha = hyperparameters.alpha ?? 1;
      const l1Ratio = hyperparameters.l1_ratio ?? 0.5;
      return Object.keys(hyperparameters).every((key) => ["alpha", "l1_ratio"].includes(key))
        && Number.isFinite(alpha) && alpha >= 0.01 && alpha <= 100
        && Number.isFinite(l1Ratio) && l1Ratio >= 0 && l1Ratio <= 1;
    }
    if (["svr-linear", "svr-rbf", "svr-poly"].includes(algorithm)) {
      const c = hyperparameters.C ?? 1;
      const degree = hyperparameters.degree ?? 3;
      const validKeys = algorithm === "svr-poly" ? ["C", "degree"] : ["C"];
      return Object.keys(hyperparameters).every((key) => validKeys.includes(key))
        && Number.isFinite(c) && c >= 0.01 && c <= 100
        && (algorithm !== "svr-poly" || (Number.isInteger(degree) && degree >= 2 && degree <= 5))
        && nSamples * resolution * resolution * 2 <= 15_000_000;
    }
    if (algorithm === "decision-tree-regressor") return Object.keys(hyperparameters).every((key) => key === "max_depth")
      && Number.isInteger(hyperparameters.max_depth ?? 5) && (hyperparameters.max_depth ?? 5)! >= 1 && (hyperparameters.max_depth ?? 5)! <= 20;
    return false;
  }

  if (family === "clustering" && datasetName === "blobs" && algorithm === "kmeans") {
    const clusters = hyperparameters.n_clusters ?? 3;
    return Object.keys(hyperparameters).every((key) => key === "n_clusters")
      && Number.isInteger(clusters) && clusters >= 2 && clusters <= 10 && clusters < nSamples;
  }
  return false;
}

/** True when the existing local Autopsy path can evaluate this bounded split. */
export function supportsLocalHeldoutMetrics(selection: LocalFirstSelection): boolean {
  if (selection.family !== "classification" || !supportsLocalFirstRun(selection)) return false;
  if (selection.algorithm !== "knn") return true;
  const trainingRows = Math.floor(selection.nSamples * 0.75);
  return (selection.hyperparameters.n_neighbors ?? 5) < trainingRows;
}

/** True when shared Python can safely compute bounded held-out permutation importance. */
export function supportsLocalPermutationImportance(selection: LocalFirstSelection): boolean {
  if (selection.family !== "classification" || selection.datasetName !== "blobs"
    || selection.nSamples < 12 || !supportsLocalFirstRun(selection)) return false;
  if (selection.algorithm !== "knn") return true;
  return (selection.hyperparameters.n_neighbors ?? 5) < Math.floor(selection.nSamples * 0.75);
}

/** True when shared Python can safely fit a bounded calibration diagnostic holdout. */
export function supportsLocalCalibration(selection: LocalFirstSelection): boolean {
  if (selection.family !== "classification" || selection.datasetName !== "blobs"
    || selection.nSamples < 12 || !supportsLocalFirstRun(selection)) return false;
  if (selection.algorithm !== "knn") return true;
  return (selection.hyperparameters.n_neighbors ?? 5) < Math.floor(selection.nSamples * 0.75);
}

/** True when the synthetic subgroup holdout can fit within local pilot limits. */
export function supportsLocalFairness(selection: LocalFirstSelection): boolean {
  if (selection.family !== "classification" || selection.datasetName !== "blobs"
    || selection.nSamples < 40 || !supportsLocalFirstRun(selection)) return false;
  if (selection.algorithm !== "knn") return true;
  return (selection.hyperparameters.n_neighbors ?? 5) < Math.floor(selection.nSamples * 0.75);
}

/** True when the synthetic shift comparison can fit within local pilot limits. */
export function supportsLocalRobustness(selection: LocalFirstSelection): boolean {
  if (selection.family !== "classification" || selection.datasetName !== "blobs"
    || selection.nSamples < 40 || !supportsLocalFirstRun(selection)) return false;
  if (selection.algorithm !== "knn") return true;
  return (selection.hyperparameters.n_neighbors ?? 5) < Math.floor(selection.nSamples * 0.75);
}
