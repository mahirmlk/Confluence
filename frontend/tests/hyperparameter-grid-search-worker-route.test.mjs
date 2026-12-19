import assert from "node:assert/strict";
import { readFile } from "node:fs/promises";
import { fileURLToPath } from "node:url";
import { dirname, resolve } from "node:path";
import test from "node:test";

const here = dirname(fileURLToPath(import.meta.url));
const read = (path) => readFile(resolve(here, path), "utf8");

test("hyperparameter grid search is a bounded local Pyodide command", async () => {
  const [worker, validator, engine, core, routing, client, page, panel] = await Promise.all([
    read("../public/workers/ml-core.worker.js"),
    read("../public/workers/classical-ml-workspace-validator.js"),
    read("../../packages/compute-core/src/experiment-engine.ts"),
    read("../../packages/ml-core/src/confluence_ml/algorithms/hyperparameter_search.py"),
    read("../../packages/compute-core/src/local-first-routing.ts"),
    read("../../packages/compute-core/src/local-ml.ts"),
    ((await Promise.all([read("../src/components/lab/ExperimentView.tsx"), read("../src/components/lab/LabShell.tsx"), read("../src/components/lab/CompareView.tsx"), read("../src/components/lab/NotebookView.tsx"), read("../src/components/lab/SetupFolder.tsx"), read("../src/components/lab/LabSession.tsx")])).join("")),
    read("../src/components/metrics/HyperparameterGridSearchPanel.tsx"),
  ]);

  assert.match(worker, /operation === "hyperparameter-grid-search"/u);
  assert.match(worker, /held_out_grid_search\(/u);
  assert.match(worker, /param_grid=request\["param_grid"\]/u);
  assert.match(validator, /"hyperparameter-grid-search"/u);
  assert.match(validator, /Candidate values for/u);
  assert.match(validator, /Hyperparameter grid expands to more than 24 combinations/u);
  assert.match(validator, /validateSyntheticDiagnosticClassifier\(request\)/u);
  assert.match(engine, /"hyperparameter-grid-search"/u);
  assert.match(core, /def held_out_grid_search/u);
  assert.match(core, /selection on validation only/u);
  assert.match(core, /untouched test/u);
  assert.match(routing, /supportsLocalHyperparameterSearch/u);
  assert.match(client, /runHyperparameterGridSearch/u);
  assert.match(client, /LocalHyperparameterGridSearchRequest/u);
  assert.match(page, /fetchLocalHyperparameterGridSearch/u);
  assert.match(page, /HyperparameterGridSearchPanel/u);
  assert.match(panel, /Hyperparameter grid search — local/u);
  assert.match(panel, /Mean validation/u);
});