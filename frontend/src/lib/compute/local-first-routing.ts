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

/** True only for fixed worker commands whose current input fits their reviewed limits. */
export function supportsLocalFirstRun(selection: LocalFirstSelection): boolean {
  const { family, algorithm, datasetName, dataSource, hasUploadedDataset, hasCustomDataset, nSamples, resolution, noise, hyperparameters } = selection;
  if (dataSource !== "synthetic" || hasUploadedDataset || hasCustomDataset
    || !Number.isInteger(nSamples) || nSamples < 10 || nSamples > 1000
    || !Number.isInteger(resolution) || resolution < 10 || resolution > 120
    || !Number.isFinite(noise) || noise < 0 || noise > 5) return false;

  if (family === "classification" && datasetName === "blobs") {
    if (["logistic-regression", "gaussian-nb", "decision-tree"].includes(algorithm)) return true;
    if (algorithm === "knn") return nSamples * resolution * resolution * 2 <= 15_000_000;
    if (algorithm === "random-forest") return (hyperparameters.n_estimators ?? 100) * resolution * resolution <= 1_500_000;
    return false;
  }

  if (family === "regression" && datasetName === "sine") {
    if (!["linear-regression", "ridge", "lasso", "elastic-net", "svr-linear", "svr-rbf", "svr-poly", "decision-tree-regressor"].includes(algorithm)) return false;
    return !["svr-linear", "svr-rbf", "svr-poly"].includes(algorithm)
      || nSamples * resolution * resolution * 2 <= 15_000_000;
  }

  return family === "clustering" && datasetName === "blobs" && algorithm === "kmeans";
}
