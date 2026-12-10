const test = require("node:test");
const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");

const sourcePath = path.join(__dirname, "../src/app/labs/ml/logistic-regression/LogisticRegressionLesson.tsx");
const source = fs.readFileSync(sourcePath, "utf8");

test("Logistic Regression lesson uses the shared catalog-routed Pyodide coordinator", () => {
  assert.match(source, /new PyodideRunCoordinator\(client\)/u);
  assert.match(source, /coordinator\.start<PredictionResponse>\(/u);
  assert.match(source, /"logistic-regression",/u);
  assert.match(source, /setComputeEstimate\(estimate\)/u);
  assert.match(source, /validateWorkerResult\(output\.result as unknown as LocalComputeResponse, nextConfig\.resolution\)/u);
  assert.match(source, /The worker will enforce local command bounds; runtime and memory are not measured/u);
  assert.doesNotMatch(source, /new ComputeEngineRegistry|new PyodideEngine|probeLocalRuntime|client\.run\(/u);
  assert.doesNotMatch(source, /\.post\(|\.runClassification\(|\.runRegression\(/u);
});

test("Logistic Regression cancels the active coordinator run and ignores stale output", () => {
  assert.match(source, /generationRef\.current\+\+/u);
  assert.match(source, /if \(runId !== null && coordinatorRef\.current\) void coordinatorRef\.current\.cancel\(runId\)/u);
  assert.match(source, /generation !== generationRef\.current/u);
  assert.match(source, /output\.engineId === "ReplayEngine"/u);
  assert.match(source, /output\.artifactProvenance\.source_run_id/u);
  assert.match(source, /output\.artifactProvenance\.replayed_at/u);
  assert.match(source, /replayed_from_run_id/u);
  assert.match(source, /no new model fit or grid evaluation ran/u);
});
