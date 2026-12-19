import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";
import test from "node:test";
import { fileURLToPath } from "node:url";

const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "../..");
const read = (file) => fs.readFileSync(path.join(root, file), "utf8").replace(/\r\n/gu, "\n");

test("multiclass PDP/ICE is wired kernel -> validator -> worker -> client -> panel -> page", () => {
  const kernel = read("packages/ml-core/src/confluence_ml/algorithms/multiclass_pdp.py");
  assert.match(kernel, /held_out_multiclass_partial_dependence/u);
  assert.match(kernel, /per_class/u);
  assert.match(kernel, /predicted_probability_per_class/u);
  assert.match(kernel, /decision_function_per_class/u);
  assert.match(kernel, /at least three classes/u);
  assert.match(kernel, /training quantiles only/u);

  const validator = read("packages/module-registry/classical-ml-workspace-validator.cjs");
  assert.match(validator, /"multiclass-partial-dependence"/u);
  assert.match(validator, /classCount < 3/u);
  assert.match(validator, /Multiclass partial-dependence feature must be 0 or 1/u);

  const worker = read("frontend/public/workers/ml-core.worker.js");
  assert.match(worker, /request\.operation === "multiclass-partial-dependence"/u);
  assert.match(worker, /held_out_multiclass_partial_dependence/u);
  assert.match(worker, /CORE_WHEEL_SHA256 = "522c4948b27199bfcdf3b7d374f6e292373fd016afeebd3bff3040bb20813c4c"/u);
  assert.match(worker, /\/ml-core\/v0\.1\.79\//u);

  const client = read("packages/compute-core/src/local-ml.ts");
  assert.match(client, /operation: "multiclass-partial-dependence"/u);
  assert.match(client, /runMulticlassPartialDependence/u);
  assert.match(client, /MulticlassPartialDependenceResult/u);
  assert.match(client, /per_class/u);

  const panel = read("frontend/src/components/metrics/MulticlassPartialDependencePanel.tsx");
  assert.match(panel, /per_class/u);
  assert.match(panel, /PDP class/u);
  assert.match(panel, /sum to 1 at every grid point/u);
  assert.match(panel, /unrealistic combinations/u);

  const page = (read("frontend/src/components/lab/ExperimentView.tsx") + read("frontend/src/components/lab/LabShell.tsx") + read("frontend/src/components/lab/CompareView.tsx") + read("frontend/src/components/lab/NotebookView.tsx") + read("frontend/src/components/lab/SetupFolder.tsx") + read("frontend/src/components/lab/LabSession.tsx"));
  assert.match(page, /MulticlassPartialDependencePanel/u);
  assert.match(page, /Multiclass partial dependence/u);
  assert.match(page, /isLocalMulticlassSyntheticClassificationDataset/u);
  assert.match(page, /fetchLocalMulticlassPartialDependence/u);
  assert.match(page, /multiclassPdpGenerationRef/u);

  const pyproject = read("packages/ml-core/pyproject.toml");
  assert.match(pyproject, /version = "0\.1\.79"/u);
  const resultCache = read("packages/compute-core/src/local-result-cache.ts");
  assert.match(resultCache, /worker-ml-core-0\.1\.79-r8/u);
});
