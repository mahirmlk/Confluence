const assert = require("node:assert/strict");
const { readFileSync } = require("node:fs");
const { resolve } = require("node:path");
const test = require("node:test");
const { validateLabConfig } = require("../../packages/module-registry/index.cjs");

const root = resolve(__dirname, "../..");
const read = (path) => readFileSync(resolve(root, path), "utf8");

test("training playback reuses shared measured frames in Pyodide with no WebSocket fallback", () => {
  const core = read("packages/ml-core/src/confluence_ml/algorithms/training_playground.py");
  const worker = read("frontend/public/workers/ml-core.worker.js");
  const component = read("frontend/src/components/training/TrainingPlayground.tsx");
  const streaming = read("frontend/src/components/streaming/StreamingViz.tsx");

  const cataloguedRequest = {
    operation: "training-playground", algorithm: "logistic-regression", dataset_name: "blobs",
    hyperparameters: {}, noise: 0.5, n_samples: 20, resolution: 40,
  };
  assert.equal(validateLabConfig("classical-ml-workspace", 1, cataloguedRequest).valid, true,
    "the shared classical workspace schema must accept the existing measured training-playground request");
  assert.equal(validateLabConfig("classical-ml-workspace", 1, { ...cataloguedRequest, n_samples: 300 }).valid, true,
    "the workspace default of 300 rows must be accepted by training playback");

  assert.match(core, /SUPPORTED_TRAINING_PLAYGROUND_ALGORITHMS/u);
  assert.match(core, /build_training_playground_frames/u);
  assert.match(core, /model\.fit\(X, y\)/u);
  assert.match(worker, /operation === "training-playground"/u);
  assert.match(worker, /build_training_playground_frames/u);
  assert.match(component, /operation: "training-playground"/u);
  assert.match(component, /new PyodideRunCoordinator\(client\)/u);
  assert.match(component, /coordinator\.start<LocalTrainingPlaygroundResult>/u);
  assert.doesNotMatch(component, /Server fallback|startServerTraining|WS_URL|new WebSocket/u);
  assert.match(component, /localCoordinatorRef\.current\?\.cancel/u);
  assert.match(streaming, /operation: "training-playground"/u);
  assert.match(streaming, /new PyodideRunCoordinator\(client\)/u);
  assert.match(streaming, /coordinator\.start<LocalTrainingPlaygroundResult>/u);
  assert.match(streaming, /new Set\(\["sgd", "mlp", "decision-tree", "knn"/u,
    "local-first streaming must permit the existing bounded KNN training-playground operation");
  assert.match(streaming, /localAlgorithm === "knn" \? \{ max_k: boundedMaxK \}/u,
    "KNN playback must map the selected n_neighbors hyperparameter to the extracted Python max_k frame limit");
  assert.match(streaming, /Math\.min\(Math\.trunc\(requestedK\), 30, effectiveRows\)/u,
    "KNN frame count must stay integral, at most 30, and no greater than the (capped) training rows");
  assert.match(streaming, /20–500 rows/u,
    "the raised local row bound must remain visible");
  assert.match(streaming, /KNN, MLP/u,
    "the visible supported-algorithm list must include KNN");
  assert.doesNotMatch(streaming, /Use server fallback|startStream|WS_URL|new WebSocket/u);
  assert.match(streaming, /localCoordinatorRef\.current\?\.cancel/u);
});
