const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const test = require("node:test");

const root = path.resolve(__dirname, "..");
const read = (file) => fs.readFileSync(path.join(root, file), "utf8");

test("Hyperparameter comparison uses the catalogued bounded local worker with no server fallback", () => {
  const component = read("src/components/compare/HyperparameterComparison.tsx");
  const localHandler = component.slice(component.indexOf("const runComparison = useCallback"));
  const worker = read("public/workers/ml-core.worker.js");
  const validator = read("public/workers/classical-ml-workspace-validator.js");
  const engine = read("../packages/compute-core/src/experiment-engine.ts");
  const core = read("../packages/ml-core/src/confluence_ml/algorithms/classification.py");

  assert.match(component, /operation: "hyperparameter-comparison"/u);
  assert.match(component, /runLocalExperiment<LocalHyperparameterComparisonResult>/u);
  assert.match(component, /createRunArtifactEnvelope/u);
  assert.match(component, /provenance: output\.artifactProvenance/u);
  assert.match(component, /Export local run JSON/u);
  assert.match(component, /No fit ran/u);
  assert.match(component, /Compare in browser \(Pyodide\)/u);
  assert.match(component, /there is no server fallback/u);
  assert.match(component, /catch \(cause\)[\s\S]*?setError\(cause instanceof Error/u);
  assert.doesNotMatch(localHandler, /compareOnServer|fetch\(/u);
  assert.doesNotMatch(component, /Run legacy FastAPI comparison|const runServerComparison|compareOnServer/u);
  assert.match(worker, /const request = validate\(rawRequest\)/u);
  assert.match(validator, /operation === "hyperparameter-comparison"[\s\S]*?request\.configs\.length !== 4[\s\S]*?work > 600_000_000/u);
  assert.match(worker, /run_hyperparameter_comparison/u);
  assert.match(engine, /"benchmark-suite", "hyperparameter-comparison"/u);
  assert.match(core, /"predicted-class"/u);
});
