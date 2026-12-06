const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const test = require("node:test");

const root = path.resolve(__dirname, "..");
const read = (file) => fs.readFileSync(path.join(root, file), "utf8");

test("Hyperparameter comparison uses the catalogued bounded local worker and keeps explicit server fallback", () => {
  const component = read("src/components/compare/HyperparameterComparison.tsx");
  const worker = read("public/workers/ml-core.worker.js");
  const engine = read("src/lib/compute/experiment-engine.ts");
  const core = read("../packages/ml-core/src/confluence_ml/algorithms/classification.py");

  assert.match(component, /operation: "hyperparameter-comparison"/u);
  assert.match(component, /runLocalExperiment<LocalHyperparameterComparisonResult>/u);
  assert.match(component, /createRunArtifactEnvelope/u);
  assert.match(component, /artifactProvenance: output\.artifactProvenance/u);
  assert.match(component, /Export local run JSON/u);
  assert.match(component, /No fit ran/u);
  assert.match(component, /Use server comparison/u);
  assert.match(worker, /request\.configs\.length !== 4/u);
  assert.match(worker, /work > 600_000_000/u);
  assert.match(worker, /run_hyperparameter_comparison/u);
  assert.match(engine, /"benchmark-suite", "hyperparameter-comparison"/u);
  assert.match(core, /"predicted-class"/u);
});
