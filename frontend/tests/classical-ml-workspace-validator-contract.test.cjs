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
