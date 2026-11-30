import assert from "node:assert/strict";
import test from "node:test";
import { supportsLocalFirstRun } from "../../src/lib/compute/local-first-routing.ts";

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
  assert.equal(supportsLocalFirstRun(selection({ algorithm: "svr-rbf", family: "regression", datasetName: "sine", nSamples: 1000, resolution: 120 })), false);
  assert.equal(supportsLocalFirstRun(selection({ algorithm: "knn", nSamples: 1000, resolution: 120 })), false);
  assert.equal(supportsLocalFirstRun(selection({ algorithm: "random-forest", hyperparameters: { n_estimators: 120 } })), false);
  assert.equal(supportsLocalFirstRun(selection({ datasetName: "iris" })), false);
  assert.equal(supportsLocalFirstRun(selection({ resolution: 121 })), false);
});
