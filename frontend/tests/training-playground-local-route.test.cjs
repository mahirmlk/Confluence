const assert = require("node:assert/strict");
const { readFileSync } = require("node:fs");
const { resolve } = require("node:path");
const test = require("node:test");

const root = resolve(__dirname, "../..");
const read = (path) => readFileSync(resolve(root, path), "utf8");

test("training playback reuses shared measured frames in Pyodide and retains the explicit WebSocket fallback", () => {
  const core = read("packages/ml-core/src/confluence_ml/algorithms/training_playground.py");
  const worker = read("frontend/public/workers/ml-core.worker.js");
  const component = read("frontend/src/components/training/TrainingPlayground.tsx");
  const backend = read("backend/app/routers/training.py");

  assert.match(core, /SUPPORTED_TRAINING_PLAYGROUND_ALGORITHMS/u);
  assert.match(core, /build_training_playground_frames/u);
  assert.match(core, /model\.fit\(X, y\)/u);
  assert.match(worker, /operation === "training-playground"/u);
  assert.match(worker, /build_training_playground_frames/u);
  assert.match(component, /operation: "training-playground"/u);
  assert.match(component, /Server fallback/u);
  assert.match(component, /localCoordinatorRef\.current\?\.cancel/u);
  assert.match(backend, /iter_training_playground_frames/u);
  assert.match(backend, /@router\.websocket\("\/ws\/training-playground"\)/u);
});
