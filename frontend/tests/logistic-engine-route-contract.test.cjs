const test = require("node:test");
const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");

const sourcePath = path.join(__dirname, "../src/app/labs/ml/logistic-regression/LogisticRegressionLesson.tsx");
const source = fs.readFileSync(sourcePath, "utf8");

test("Logistic Regression lesson uses catalog routing and the local Pyodide engine", () => {
  assert.match(source, /new ComputeEngineRegistry\(\)/u);
  assert.match(source, /new PyodideEngine\(client\)/u);
  assert.match(source, /moduleId:\s*"logistic-regression"/u);
  assert.match(source, /preference:\s*"local-only"/u);
  assert.match(source, /registry\.route\(experiment,/u);
  assert.match(source, /route\.engine\.estimate\(experiment\)/u);
  assert.match(source, /route\.engine\.execute\(experiment, controller\.signal\)/u);
  assert.doesNotMatch(source, /client\.run\(/u);
});

test("Logistic Regression cancels stale attempts and labels cached output as replay", () => {
  assert.match(source, /generationRef\.current\+\+/u);
  assert.match(source, /engineRef\.current\?\.cancel\(runId\)/u);
  assert.match(source, /abortRef\.current\?\.abort\(\)/u);
  assert.match(source, /event\.source === "ReplayEngine"/u);
  assert.match(source, /replayed_from_run_id/u);
  assert.match(source, /no new model fit or grid evaluation ran/u);
});
