import assert from "node:assert/strict";
import { readFile } from "node:fs/promises";
import { fileURLToPath } from "node:url";
import { dirname, resolve } from "node:path";
import test from "node:test";

const here = dirname(fileURLToPath(import.meta.url));
const read = (path) => readFile(resolve(here, path), "utf8");

test("imbalance diagnostics are a bounded local Pyodide command", async () => {
  const [worker, validator, engine, core, routing, client, page] = await Promise.all([
    read("../public/workers/ml-core.worker.js"),
    read("../public/workers/classical-ml-workspace-validator.js"),
    read("../../packages/compute-core/src/experiment-engine.ts"),
    read("../../packages/ml-core/src/confluence_ml/algorithms/imbalance.py"),
    read("../../packages/compute-core/src/local-first-routing.ts"),
    read("../../packages/compute-core/src/local-ml.ts"),
    ((await Promise.all([read("../src/components/lab/ExperimentView.tsx"), read("../src/components/lab/LabShell.tsx"), read("../src/components/lab/CompareView.tsx"), read("../src/components/lab/NotebookView.tsx"), read("../src/components/lab/SetupFolder.tsx"), read("../src/components/lab/LabSession.tsx")])).join("")),
  ]);

  assert.match(worker, /operation === "imbalance"/u);
  assert.match(worker, /held_out_imbalance_diagnostics\(/u);
  assert.match(worker, /target_prevalence=request\["target_prevalence"\]/u);
  assert.match(validator, /"imbalance"/u);
  assert.match(validator, /Target prevalence must be between 0\.05 and 0\.95/u);
  assert.match(validator, /validateSyntheticDiagnosticClassifier\(request\)/u);
  assert.match(engine, /"imbalance"/u);
  assert.match(core, /training rows only|applied to training rows only/u);
  assert.match(core, /cost_total/u);
  assert.match(routing, /supportsLocalImbalance/u);
  assert.match(client, /runImbalance/u);
  assert.match(client, /LocalImbalanceRequest/u);
  assert.match(page, /fetchLocalImbalance/u);
  assert.match(page, /ImbalancePanel/u);
  assert.match(page, /prevalence, resampling and threshold effects/u);
});