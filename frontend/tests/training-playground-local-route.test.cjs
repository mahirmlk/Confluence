const assert = require("node:assert/strict");
const { readFileSync } = require("node:fs");
const { resolve } = require("node:path");
const test = require("node:test");
const { validateLabConfig } = require("../../packages/module-registry/index.cjs");

const root = resolve(__dirname, "../..");
const read = (path) => readFileSync(resolve(root, path), "utf8");

test("training playback reuses shared measured frames in Pyodide and retains the explicit WebSocket fallback", () => {
  const core = read("packages/ml-core/src/confluence_ml/algorithms/training_playground.py");
  const worker = read("frontend/public/workers/ml-core.worker.js");
  const component = read("frontend/src/components/training/TrainingPlayground.tsx");
  const streaming = read("frontend/src/components/streaming/StreamingViz.tsx");
  const backend = read("backend/app/routers/training.py");

  const cataloguedRequest = {
    operation: "training-playground", algorithm: "logistic-regression", dataset_name: "blobs",
    hyperparameters: {}, noise: 0.5, n_samples: 20, resolution: 40,
  };
  assert.equal(validateLabConfig("classical-ml-workspace", 1, cataloguedRequest).valid, true,
    "the shared classical workspace schema must accept the existing measured training-playground request");

  assert.match(core, /SUPPORTED_TRAINING_PLAYGROUND_ALGORITHMS/u);
  assert.match(core, /build_training_playground_frames/u);
  assert.match(core, /model\.fit\(X, y\)/u);
  assert.match(worker, /operation === "training-playground"/u);
  assert.match(worker, /build_training_playground_frames/u);
  assert.match(component, /operation: "training-playground"/u);
  assert.match(component, /new PyodideRunCoordinator\(client\)/u);
  assert.match(component, /coordinator\.start<LocalTrainingPlaygroundResult>/u);
  assert.match(component, /Server fallback/u);
  assert.match(component, /localCoordinatorRef\.current\?\.cancel/u);
  assert.match(streaming, /operation: "training-playground"/u);
  assert.match(streaming, /new PyodideRunCoordinator\(client\)/u);
  assert.match(streaming, /coordinator\.start<LocalTrainingPlaygroundResult>/u);
  assert.match(streaming, /Use server fallback/u);
  assert.match(streaming, /localCoordinatorRef\.current\?\.cancel/u);
  assert.match(backend, /iter_training_playground_frames/u);
  assert.match(backend, /@router\.websocket\("\/ws\/training-playground"\)/u);
});
