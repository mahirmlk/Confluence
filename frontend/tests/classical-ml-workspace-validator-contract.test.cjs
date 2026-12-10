"use strict";

const test = require("node:test");
const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const validator = require("../../packages/module-registry/classical-ml-workspace-validator.cjs");
const { validateLabConfig } = require("../../packages/module-registry/config-schemas.cjs");

const source = path.resolve(__dirname, "../../packages/module-registry/classical-ml-workspace-validator.cjs");
const artifact = path.resolve(__dirname, "../public/workers/classical-ml-workspace-validator.js");

// Deferred phase fixture coverage: keep representative valid and invalid requests
// next to the shared registry contract. This suite is intentionally run at phase close.
const requestFixtures = [
  { name: "synthetic classification", valid: { operation: "synthetic-classification", algorithm: "logistic-regression", dataset_name: "blobs", hyperparameters: {}, noise: 0, n_samples: 100, resolution: 24 }, invalid: { operation: "synthetic-classification", algorithm: "logistic-regression", dataset_name: "blobs", hyperparameters: {}, noise: 0, n_samples: 100, resolution: 24, python: "print(1)" } },
  { name: "recommendations", valid: { operation: "recommendations", dataset_name: "blobs", noise: 0, n_samples: 100 }, invalid: { operation: "recommendations", dataset_name: "not-a-dataset", noise: 0, n_samples: 100 } },
  { name: "PCA explorer", valid: { operation: "pca-explore", dataset_name: "blobs", n_components: 2, noise: 0, n_samples: 100 }, invalid: { operation: "pca-explore", dataset_name: "blobs", n_components: 4, noise: 0, n_samples: 100 } },
  { name: "dimensionality reduction", valid: { operation: "dim-reduction", algorithm: "pca", dataset_name: "blobs", hyperparameters: {}, n_components: 2, noise: 0, n_samples: 100 }, invalid: { operation: "dim-reduction", algorithm: "pca", dataset_name: "blobs", hyperparameters: {}, n_components: 4, noise: 0, n_samples: 100 } },
];
const sourceHash = "a".repeat(64);
const mappedPipelineRequest = {
  operation: "uploaded-pipeline",
  source_format: "csv",
  X: Array.from({ length: 120 }, (_, index) => [index / 10, (index % 7) - 3]),
  y: Array.from({ length: 120 }, (_, index) => index % 2),
  feature_names: ["measure_a", "measure_b"], target_name: "outcome", class_names: ["negative", "positive"],
  source_sha256: sourceHash, row_ids: Array.from({ length: 120 }, (_, index) => `${sourceHash}:${index}`),
  source_row_count: 122, excluded_row_count: 2, excluded_blank_target_count: 1,
  excluded_invalid_feature_row_count: 1, missing_feature_cell_count: 0,
  scaler: "standard", select_features: 2, pca_components: 1, classifier: "logistic-regression",
  hyperparameters: { C: 1 }, random_state: 42,
};

test("browser validator artifact is byte-identical to the registry source", () => {
  assert.deepEqual(fs.readFileSync(artifact), fs.readFileSync(source));
});

test("registry and worker share the same valid and invalid operation fixtures", () => {
  for (const fixture of requestFixtures) {
    assert.doesNotThrow(() => validator.validate(fixture.valid), fixture.name);
    assert.throws(() => validator.validate(fixture.invalid), fixture.name);
    assert.equal(validateLabConfig("classical-ml-workspace", 1, fixture.valid).valid, true, fixture.name);
    assert.equal(validateLabConfig("classical-ml-workspace", 1, fixture.invalid).valid, false, fixture.name);
  }
});

test("all worker operations are represented in the versioned registry discriminator", () => {
  const { CONFIG_SCHEMAS } = require("../../packages/module-registry/config-schemas.cjs");
  const operationSchema = CONFIG_SCHEMAS["classical-ml-workspace"].schema.properties.operation;
  assert.deepEqual(operationSchema.enum, validator.operations);
  assert.equal(validator.isBuiltinClassificationDataset("iris"), true);
  assert.equal(validator.isBuiltinClassificationDataset("unknown"), false);
});

test("mapped CSV pipeline retains blank features, audits excluded rows, and remains source-bound and leakage-free", () => {
  const { validateLabConfig: validateWorkspaceConfig } = require("../../packages/module-registry/config-schemas.cjs");
  assert.doesNotThrow(() => validator.validate(mappedPipelineRequest));
  assert.equal(validateWorkspaceConfig("classical-ml-workspace", 1, mappedPipelineRequest).valid, true);
  assert.equal(validateLabConfig("pipeline-engineering", 1, mappedPipelineRequest).valid, true);
  assert.equal(validateLabConfig("pipeline-engineering", 1, { ...mappedPipelineRequest, source_format: "xml" }).valid, false);
  const withMissing = {
    ...mappedPipelineRequest,
    X: mappedPipelineRequest.X.map((row, index) => index === 0 ? [null, ...row.slice(1)] : row),
    missing_feature_cell_count: 1,
  };
  assert.doesNotThrow(() => validator.validate(withMissing));
  assert.equal(validateWorkspaceConfig("classical-ml-workspace", 1, withMissing).valid, true);
  assert.equal(validateLabConfig("pipeline-engineering", 1, withMissing).valid, true);

  for (const source_format of ["csv", "tsv", "txt", "json"]) {
    assert.doesNotThrow(() => validator.validate({ ...mappedPipelineRequest, source_format }));
    assert.equal(validateWorkspaceConfig("classical-ml-workspace", 1, { ...mappedPipelineRequest, source_format }).valid, true);
  }

  const invalidRequests = [
    { ...mappedPipelineRequest, source_format: "xml" },
    { ...mappedPipelineRequest, X: mappedPipelineRequest.X.map((row, index) => index === 0 ? [null, ...row.slice(1)] : row) },
    { ...mappedPipelineRequest, leakage: true },
    { ...mappedPipelineRequest, class_names: ["a", "b", "c"] },
    { ...mappedPipelineRequest, excluded_row_count: 1 },
    { ...mappedPipelineRequest, excluded_blank_target_count: 2 },
    { ...mappedPipelineRequest, missing_feature_cell_count: 1 },
    { ...mappedPipelineRequest, row_ids: mappedPipelineRequest.row_ids.map((id, index) => index === 1 ? `${sourceHash}:00` : id) },
    { ...mappedPipelineRequest, row_ids: mappedPipelineRequest.row_ids.map((id, index) => index === 1 ? `${sourceHash}:0` : id) },
  ];
  for (const invalid of invalidRequests) {
    assert.throws(() => validator.validate(invalid));
    assert.equal(validateWorkspaceConfig("classical-ml-workspace", 1, invalid).valid, false);
  }
});
