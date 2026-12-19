import assert from "node:assert/strict";
import { readFile } from "node:fs/promises";
import { fileURLToPath } from "node:url";
import { dirname, resolve } from "node:path";
import test from "node:test";

const here = dirname(fileURLToPath(import.meta.url));
const read = (path) => readFile(resolve(here, path), "utf8");

test("bias-variance decomposition is a bounded local Pyodide command", async () => {
  const [worker, validator, engine, core, client, page, panel] = await Promise.all([
    read("../public/workers/ml-core.worker.js"),
    read("../public/workers/classical-ml-workspace-validator.js"),
    read("../../packages/compute-core/src/experiment-engine.ts"),
    read("../../packages/ml-core/src/confluence_ml/algorithms/bias_variance.py"),
    read("../../packages/compute-core/src/local-ml.ts"),
    ((await Promise.all([read("../src/components/lab/ExperimentView.tsx"), read("../src/components/lab/LabShell.tsx"), read("../src/components/lab/CompareView.tsx"), read("../src/components/lab/NotebookView.tsx"), read("../src/components/lab/SetupFolder.tsx"), read("../src/components/lab/LabSession.tsx")])).join("")),
    read("../src/components/metrics/BiasVariancePanel.tsx"),
  ]);

  assert.match(worker, /operation === "bias-variance"/u);
  assert.match(worker, /bias_variance_decomposition\(/u);
  assert.match(worker, /n_bootstrap=request\["n_bootstrap"\]/u);
  assert.match(validator, /"bias-variance"/u);
  assert.match(validator, /bootstrap refits for local bias-variance/u);
  assert.match(validator, /validateSyntheticDiagnosticClassifier\(request\)/u);
  assert.match(engine, /"bias-variance"/u);
  assert.match(core, /def bias_variance_decomposition/u);
  assert.match(core, /residual/u);
  assert.match(client, /runBiasVariance/u);
  assert.match(client, /LocalBiasVarianceRequest/u);
  assert.match(page, /fetchLocalBiasVariance/u);
  assert.match(page, /BiasVariancePanel/u);
  assert.match(panel, /Bias–variance decomposition — local/u);
});