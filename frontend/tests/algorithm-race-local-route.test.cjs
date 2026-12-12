const assert = require("node:assert/strict");
const { readFileSync } = require("node:fs");
const { resolve } = require("node:path");
const test = require("node:test");

const root = resolve(__dirname, "../..");
const read = (path) => readFileSync(resolve(root, path), "utf8");

test("Algorithm Race shares its seeded holdout core and prefers bounded local Pyodide", () => {
  const core = read("packages/ml-core/src/confluence_ml/algorithms/classification.py");
  const backend = read("backend/app/routers/compare.py");
  const worker = read("frontend/public/workers/ml-core.worker.js");
  const validator = read("frontend/public/workers/classical-ml-workspace-validator.js");
  const component = read("frontend/src/components/compare/AlgorithmRace.tsx");
  const app = read("frontend/src/app/app/page.tsx");

  assert.match(core, /def iter_classification_race_from_data/u);
  assert.match(core, /test_size=0\.2, random_state=42, stratify=y/u);
  assert.match(backend, /iter_classification_race_from_data\(X, y, valid_algorithms, resolution\)/u);
  assert.match(worker, /operation === "algorithm-race"/u);
  assert.match(worker, /importScripts\("\/workers\/classical-ml-workspace-validator\.js"\)/u);
  assert.match(worker, /const request = validate\(rawRequest\)/u);
  assert.match(validator, /operation === "algorithm-race"[\s\S]*?request\.n_samples > 400[\s\S]*?work > 200_000_000/u);
  assert.match(validator, /const algorithms = \[[^\]]*"mlp"\]/u, "the race allowlist includes the existing shared MLP estimator");
  assert.match(validator, /algorithm === "mlp" \? \{ rows: 250, resolution: 40, classes: 10 \}/u,
    "the shared classifier budget keeps MLP at 250 rows and a 40×40 grid");
  assert.match(core, /MLPClassifier\(hidden_layer_sizes=\(int\(values\.get\("hidden_layer_sizes", 100\)\),\), max_iter=500, random_state=42\)/u,
    "the local race must reuse the existing 100-unit, 500-iteration seeded MLP");
  assert.match(validator, /const mlpFitPredictionWork = request\.algorithms\.includes\("mlp"\)[\s\S]*?request\.n_samples \* 500[\s\S]*?request\.resolution \*\* 2[\s\S]*?\* 4[\s\S]*?work > 200_000_000/u,
    "MLP training and grid prediction are included in the pre-runtime aggregate work guard");
  assert.match(component, /operation: "algorithm-race"/u);
  assert.match(component, /selected as LocalAlgorithmRaceClassifier\[\]/u);
  assert.match(component, /LOCAL_ALGORITHMS = new Set\([^\n]*"mlp"\)/u);
  assert.match(component, /mlpSelected && nSamples > 250/u);
  assert.match(component, /createRunArtifactEnvelope/u);
  assert.match(component, /provenance: output\.artifactProvenance/u);
  assert.match(component, /Export local run JSON/u);
  assert.match(component, /No fit ran/u);
  assert.match(component, /One stratified 80\/20 holdout/u);
  assert.match(component, /Use server fallback/u);
  assert.match(app, /<AlgorithmRace[\s\S]*localFirstMode=\{true\}/u);
});
