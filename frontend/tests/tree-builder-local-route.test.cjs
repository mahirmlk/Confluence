const assert = require("node:assert/strict");
const { readFileSync } = require("node:fs");
const { resolve } = require("node:path");
const test = require("node:test");

const root = resolve(__dirname, "../..");
const read = (path) => readFileSync(resolve(root, path), "utf8");

test("tree builder reuses fitted shared frames in local Pyodide and keeps explicit server compatibility", () => {
  const core = read("packages/ml-core/src/confluence_ml/algorithms/training_playground.py");
  const backend = read("backend/app/routers/streaming.py");
  const component = read("frontend/src/components/explain/TreeBuilder.tsx");
  const app = read("frontend/src/app/app/page.tsx");

  assert.match(core, /def extract_tree_structure/u);
  assert.match(core, /"tree": extract_tree_structure\(model, feature_names\)/u);
  assert.match(backend, /iter_training_playground_frames\(\s*"decision-tree"/u);
  assert.match(component, /operation: "training-playground", algorithm: "decision-tree"/u);
  assert.match(component, /runLocal<LocalTrainingPlaygroundResult>/u);
  assert.doesNotMatch(component, /new LocalMlWorkerClient|new PyodideRunCoordinator/u);
  assert.match(component, /Use server fallback/u);
  assert.match(component, /Training accuracy \(resubstitution\)/u);
  assert.match(app, /<TreeBuilder[\s\S]*localFirstMode=\{localFirstMode\}[\s\S]*runLocal=\{runCataloguedLocal\}[\s\S]*cancelLocal=\{cancelLocalRequest\}/u);
});
