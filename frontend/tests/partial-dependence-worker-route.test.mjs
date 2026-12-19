import assert from "node:assert/strict";
import { readFile } from "node:fs/promises";
import { fileURLToPath } from "node:url";
import { dirname, resolve } from "node:path";
import test from "node:test";

const here = dirname(fileURLToPath(import.meta.url));
const read = (path) => readFile(resolve(here, path), "utf8");

test("partial dependence is a bounded local Pyodide command", async () => {
  const [worker, validator, engine, core, routing, client, page] = await Promise.all([
    read("../public/workers/ml-core.worker.js"),
    read("../public/workers/classical-ml-workspace-validator.js"),
    read("../../packages/compute-core/src/experiment-engine.ts"),
    read("../../packages/ml-core/src/confluence_ml/algorithms/partial_dependence.py"),
    read("../../packages/compute-core/src/local-first-routing.ts"),
    read("../../packages/compute-core/src/local-ml.ts"),
    ((await Promise.all([read("../src/components/lab/ExperimentView.tsx"), read("../src/components/lab/LabShell.tsx"), read("../src/components/lab/CompareView.tsx"), read("../src/components/lab/NotebookView.tsx"), read("../src/components/lab/SetupFolder.tsx"), read("../src/components/lab/LabSession.tsx")])).join("")),
  ]);

  assert.match(worker, /operation === "partial-dependence"/u);
  assert.match(worker, /held_out_partial_dependence\(/u);
  assert.match(worker, /grid_points=request\["grid_points"\]/u);
  assert.match(validator, /"partial-dependence"/u);
  assert.match(validator, /request\.feature_index !== 0 && request\.feature_index !== 1/u);
  assert.match(validator, /validateSyntheticDiagnosticClassifier\(request\)/u);
  assert.match(engine, /"partial-dependence"/u);
  assert.match(core, /training quantiles only/u);
  assert.match(core, /unrealistic feature combinations/u);
  assert.match(routing, /supportsLocalPartialDependence/u);
  assert.match(client, /runPartialDependence/u);
  assert.match(client, /LocalPartialDependenceRequest/u);
  assert.match(page, /fetchLocalPartialDependence/u);
  assert.match(page, /PartialDependencePanel/u);
  assert.match(page, /partial dependence and ICE curves locally/u);
});