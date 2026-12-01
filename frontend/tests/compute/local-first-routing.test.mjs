import assert from "node:assert/strict";
import test from "node:test";
import { isLocalFirstCandidate, supportsLocalFirstRun, supportsLocalHeldoutMetrics, supportsLocalPermutationImportance, supportsLocalCalibration, supportsLocalFairness, supportsLocalRobustness } from "../../src/lib/compute/local-first-routing.ts";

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

test("routes supported bounded classification, regression and clustering presets locally", () => {
  assert.equal(supportsLocalFirstRun(selection()), true);
  assert.equal(supportsLocalFirstRun(selection({ algorithm: "random-forest", hyperparameters: { n_estimators: 100 }, resolution: 120 })), true);
  assert.equal(supportsLocalFirstRun(selection({ algorithm: "linear-regression", family: "regression", datasetName: "sine", hyperparameters: {} })), true);
  assert.equal(supportsLocalFirstRun(selection({ algorithm: "svr-rbf", family: "regression", datasetName: "sine", nSamples: 500, resolution: 100, hyperparameters: { C: 1 } })), true);
  assert.equal(supportsLocalFirstRun(selection({ algorithm: "kmeans", family: "clustering", hyperparameters: { n_clusters: 3 } })), true);
});

test("does not route uploaded, custom, unrelated or over-budget experiments to the local pilot", () => {
  assert.equal(supportsLocalFirstRun(selection({ dataSource: "upload", hasUploadedDataset: true })), false);
  assert.equal(supportsLocalFirstRun(selection({ dataSource: "custom", hasCustomDataset: true })), false);
  const overBudgetSvr = selection({ algorithm: "svr-rbf", family: "regression", datasetName: "sine", nSamples: 1000, resolution: 120 });
  const overBudgetKnn = selection({ algorithm: "knn", nSamples: 1000, resolution: 120 });
  assert.equal(isLocalFirstCandidate(overBudgetSvr), true);
  assert.equal(supportsLocalFirstRun(overBudgetSvr), false);
  assert.equal(isLocalFirstCandidate(overBudgetKnn), true);
  assert.equal(supportsLocalFirstRun(overBudgetKnn), false);
  assert.equal(supportsLocalFirstRun(selection({ algorithm: "random-forest", hyperparameters: { n_estimators: 120 } })), false);
  assert.equal(supportsLocalFirstRun(selection({ datasetName: "iris" })), false);
  assert.equal(supportsLocalFirstRun(selection({ resolution: 121 })), false);
});

test("allows local held-out metrics only when the stratified training split can fit the selected classifier", () => {
  assert.equal(supportsLocalHeldoutMetrics(selection()), true);
  assert.equal(supportsLocalHeldoutMetrics(selection({ algorithm: "random-forest", hyperparameters: { n_estimators: 100 } })), true);
  assert.equal(supportsLocalHeldoutMetrics(selection({ algorithm: "knn", nSamples: 40, hyperparameters: { n_neighbors: 29 } })), true);
  assert.equal(supportsLocalHeldoutMetrics(selection({ algorithm: "knn", nSamples: 40, hyperparameters: { n_neighbors: 30 } })), false);
  assert.equal(supportsLocalHeldoutMetrics(selection({ algorithm: "knn", nSamples: 10, hyperparameters: { n_neighbors: 8 } })), false);
  assert.equal(supportsLocalHeldoutMetrics(selection({ algorithm: "linear-regression", family: "regression", datasetName: "sine", hyperparameters: {} })), false);
});

test("allows bounded local permutation importance only for supported held-out classification runs", () => {
  assert.equal(supportsLocalPermutationImportance(selection()), true);
  assert.equal(supportsLocalPermutationImportance(selection({ algorithm: "knn", nSamples: 40, hyperparameters: { n_neighbors: 29 } })), true);
  assert.equal(supportsLocalPermutationImportance(selection({ algorithm: "knn", nSamples: 40, hyperparameters: { n_neighbors: 30 } })), false);
  assert.equal(supportsLocalPermutationImportance(selection({ nSamples: 11 })), false);
  assert.equal(supportsLocalPermutationImportance(selection({ datasetName: "moons" })), false);
  assert.equal(supportsLocalPermutationImportance(selection({ dataSource: "upload", hasUploadedDataset: true })), false);
});

test("allows bounded local calibration diagnostics only for supported held-out classification runs", () => {
  assert.equal(supportsLocalCalibration(selection()), true);
  assert.equal(supportsLocalCalibration(selection({ algorithm: "random-forest", hyperparameters: { n_estimators: 100 } })), true);
  assert.equal(supportsLocalCalibration(selection({ algorithm: "knn", nSamples: 40, hyperparameters: { n_neighbors: 29 } })), true);
  assert.equal(supportsLocalCalibration(selection({ algorithm: "knn", nSamples: 40, hyperparameters: { n_neighbors: 30 } })), false);
  assert.equal(supportsLocalCalibration(selection({ nSamples: 11 })), false);
  assert.equal(supportsLocalCalibration(selection({ datasetName: "moons" })), false);
  assert.equal(supportsLocalCalibration(selection({ dataSource: "upload", hasUploadedDataset: true })), false);
  assert.equal(supportsLocalCalibration(selection({ family: "regression", datasetName: "sine", algorithm: "ridge" })), false);
});

test("allows bounded local feature-group diagnostics only for supported classification runs with enough samples", () => {
  assert.equal(supportsLocalFairness(selection()), true);
  assert.equal(supportsLocalFairness(selection({ algorithm: "knn", nSamples: 40, hyperparameters: { n_neighbors: 29 } })), true);
  assert.equal(supportsLocalFairness(selection({ algorithm: "knn", nSamples: 40, hyperparameters: { n_neighbors: 30 } })), false);
  assert.equal(supportsLocalFairness(selection({ nSamples: 39 })), false);
  assert.equal(supportsLocalFairness(selection({ dataSource: "upload", hasUploadedDataset: true })), false);
  assert.equal(supportsLocalFairness(selection({ family: "regression", datasetName: "sine", algorithm: "ridge" })), false);
});

test("allows bounded local shift diagnostics only for supported classification runs with enough samples", () => {
  assert.equal(supportsLocalRobustness(selection()), true);
  assert.equal(supportsLocalRobustness(selection({ algorithm: "random-forest", hyperparameters: { n_estimators: 100 } })), true);
  assert.equal(supportsLocalRobustness(selection({ algorithm: "knn", nSamples: 40, hyperparameters: { n_neighbors: 29 } })), true);
  assert.equal(supportsLocalRobustness(selection({ algorithm: "knn", nSamples: 40, hyperparameters: { n_neighbors: 30 } })), false);
  assert.equal(supportsLocalRobustness(selection({ nSamples: 39 })), false);
  assert.equal(supportsLocalRobustness(selection({ dataSource: "upload", hasUploadedDataset: true })), false);
  assert.equal(supportsLocalRobustness(selection({ family: "regression", datasetName: "sine", algorithm: "ridge" })), false);
});
