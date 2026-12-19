const assert = require("node:assert/strict");
const { readFileSync } = require("node:fs");
const { resolve } = require("node:path");
const test = require("node:test");

const root = resolve(__dirname, "../..");
const read = (path) => readFileSync(resolve(root, path), "utf8").replace(/\r\n/gu, "\n");

test("Algorithm Race shares its seeded holdout core and prefers bounded local Pyodide", () => {
  const core = read("packages/ml-core/src/confluence_ml/algorithms/classification.py");
  const worker = read("frontend/public/workers/ml-core.worker.js");
  const validator = read("frontend/public/workers/classical-ml-workspace-validator.js");
  const component = read("frontend/src/components/compare/AlgorithmRace.tsx");
  const app = (read("frontend/src/components/lab/ExperimentView.tsx") + read("frontend/src/components/lab/LabShell.tsx") + read("frontend/src/components/lab/CompareView.tsx") + read("frontend/src/components/lab/NotebookView.tsx") + read("frontend/src/components/lab/SetupFolder.tsx") + read("frontend/src/components/lab/LabSession.tsx"));

  assert.match(core, /def iter_classification_race_from_data/u);
  assert.match(core, /test_size=0\.2, random_state=42, stratify=y/u);
  assert.match(worker, /operation === "algorithm-race"/u);
  assert.match(worker, /importScripts\("\/workers\/classical-ml-workspace-validator\.js"\)/u);
  assert.match(worker, /const request = validate\(rawRequest\)/u);
  assert.match(validator, /operation === "algorithm-race"[\s\S]*?request\.n_samples > 400[\s\S]*?work > 200_000_000/u);
  assert.match(validator, /const algorithms = \["logistic-regression", "knn", "decision-tree", "rbf-svm", "linear-svm", "poly-svm", "random-forest", "extra-trees", "adaboost", "gradient-boosting", "gaussian-nb", "qda", "perceptron"\]/u, "the local race allowlist deliberately excludes GP and MLP by fit budget");
  assert.match(validator, /Gaussian Process and MLP remain excluded by the fit budget/u, "excluded estimators get an explicit server-fallback explanation");
  assert.match(validator, /algorithm === "mlp" \? \{ rows: 250, resolution: 40, classes: 10 \}/u,
    "the shared classifier budget keeps MLP at 250 rows and a 40×40 grid");
  assert.match(core, /MLPClassifier\(hidden_layer_sizes=\(int\(values\.get\("hidden_layer_sizes", 100\)\),\), max_iter=500, random_state=42\)/u,
    "the local race must reuse the existing 100-unit, 500-iteration seeded MLP");
  assert.match(validator, /const work = request\.algorithms\.length \* \(request\.n_samples \*\* 2 \+ request\.resolution \*\* 2 \* request\.n_samples \* 4\)[\s\S]*?request\.n_samples \*\* 3 \* 5[\s\S]*?work > 200_000_000/u,
    "fit plus grid-prediction work is included in the pre-runtime aggregate work guard");
  assert.match(component, /operation: "algorithm-race"/u);
  assert.match(component, /selected as LocalAlgorithmRaceClassifier\[\]/u);
  assert.match(component, /LOCAL_ALGORITHMS = new Set\(\[[^\]]*"mlp"\]\)/u);
  assert.match(component, /mlpSelected && nSamples > 250/u);
  assert.match(component, /createRunArtifactEnvelope/u);
  assert.match(component, /provenance: output\.artifactProvenance/u);
  assert.match(component, /Export local run JSON/u);
  assert.match(component, /No fit ran/u);
  assert.match(component, /One stratified 80\/20 holdout/u);
  assert.doesNotMatch(component, /Use server fallback|startServerRace|WS_URL|new WebSocket/u);
  assert.match(app, /<AlgorithmRace[\s\S]*localFirstMode=\{true\}/u);
});
