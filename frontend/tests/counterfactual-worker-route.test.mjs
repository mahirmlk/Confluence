import assert from "node:assert/strict";
import { readFile } from "node:fs/promises";
import { fileURLToPath } from "node:url";
import { dirname, resolve } from "node:path";
import test from "node:test";

const here = dirname(fileURLToPath(import.meta.url));
const read = (path) => readFile(resolve(here, path), "utf8");

test("counterfactual search is a bounded local Pyodide command", async () => {
  const [worker, validator, engine, core, routing, client, page] = await Promise.all([
    read("../public/workers/ml-core.worker.js"),
    read("../public/workers/classical-ml-workspace-validator.js"),
    read("../../packages/compute-core/src/experiment-engine.ts"),
    read("../../packages/ml-core/src/confluence_ml/algorithms/counterfactuals.py"),
    read("../../packages/compute-core/src/local-first-routing.ts"),
    read("../../packages/compute-core/src/local-ml.ts"),
    ((await Promise.all([read("../src/components/lab/ExperimentView.tsx"), read("../src/components/lab/LabShell.tsx"), read("../src/components/lab/CompareView.tsx"), read("../src/components/lab/NotebookView.tsx"), read("../src/components/lab/SetupFolder.tsx"), read("../src/components/lab/LabSession.tsx")])).join("")),
  ]);

  assert.match(worker, /operation === "counterfactual"/u);
  assert.match(worker, /held_out_counterfactual\(/u);
  assert.match(worker, /immutable_feature_index=request\["immutable_feature_index"\]/u);
  assert.match(validator, /"counterfactual"/u);
  assert.match(validator, /immutable_feature_index !== null && request\.immutable_feature_index !== 0 && request\.immutable_feature_index !== 1/u);
  assert.match(validator, /validateSyntheticDiagnosticClassifier\(request\)/u);
  assert.match(engine, /"counterfactual"/u);
  assert.match(core, /stratified train_test_split/u);
  assert.match(core, /hypothetical model input/u);
  assert.match(routing, /supportsLocalCounterfactual/u);
  assert.match(client, /runCounterfactual/u);
  assert.match(client, /LocalCounterfactualRequest/u);
  assert.match(page, /fetchLocalCounterfactual/u);
  assert.match(page, /CounterfactualPanel/u);
  assert.match(page, /single-feature counterfactual/u);
});