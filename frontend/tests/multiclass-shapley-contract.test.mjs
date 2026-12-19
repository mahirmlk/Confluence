import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";
import test from "node:test";
import { fileURLToPath } from "node:url";

const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "../..");
const read = (file) => fs.readFileSync(path.join(root, file), "utf8").replace(/\r\n/gu, "\n");

test("multiclass SHAP is wired kernel -> validator -> worker -> client -> panel -> page", () => {
  const kernel = read("packages/ml-core/src/confluence_ml/algorithms/multiclass_shapley.py");
  assert.match(kernel, /held_out_multiclass_shapley_attribution/u);
  assert.match(kernel, /exact_multiclass_shapley_values/u);
  assert.match(kernel, /per_class_contributions/u);
  assert.match(kernel, /efficiency_residuals/u);
  assert.match(kernel, /at least three classes/u);
  assert.match(kernel, /predicted_probability_per_class/u);

  const validator = read("packages/module-registry/classical-ml-workspace-validator.cjs");
  assert.match(validator, /"multiclass-shapley"/u);
  assert.match(validator, /classCount < 3/u);
  assert.match(validator, /Background size must be an integer from 2 to 16/u);

  const worker = read("frontend/public/workers/ml-core.worker.js");
  assert.match(worker, /request\.operation === "multiclass-shapley"/u);
  assert.match(worker, /held_out_multiclass_shapley_attribution/u);
  assert.match(worker, /CORE_WHEEL_SHA256 = "522c4948b27199bfcdf3b7d374f6e292373fd016afeebd3bff3040bb20813c4c"/u);
  assert.match(worker, /\/ml-core\/v0\.1\.79\//u);

  const client = read("packages/compute-core/src/local-ml.ts");
  assert.match(client, /operation: "multiclass-shapley"/u);
  assert.match(client, /runMulticlassShapley/u);
  assert.match(client, /MulticlassShapleyResult/u);
  assert.match(client, /per_class_contributions/u);

  const panel = read("frontend/src/components/metrics/MulticlassShapleyPanel.tsx");
  assert.match(panel, /per_class_contributions/u);
  assert.match(panel, /efficiency residuals/u);
  assert.match(panel, /Attributed class/u);
  assert.match(panel, /causal claim/u);

  const page = (read("frontend/src/components/lab/ExperimentView.tsx") + read("frontend/src/components/lab/LabShell.tsx") + read("frontend/src/components/lab/CompareView.tsx") + read("frontend/src/components/lab/NotebookView.tsx") + read("frontend/src/components/lab/SetupFolder.tsx") + read("frontend/src/components/lab/LabSession.tsx"));
  assert.match(page, /MulticlassShapleyPanel/u);
  assert.match(page, /Multiclass SHAP/u);
  assert.match(page, /isLocalMulticlassSyntheticClassificationDataset/u);
  assert.match(page, /fetchLocalMulticlassShapley/u);

  const pyproject = read("packages/ml-core/pyproject.toml");
  assert.match(pyproject, /version = "0\.1\.79"/u);
  const resultCache = read("packages/compute-core/src/local-result-cache.ts");
  assert.match(resultCache, /worker-ml-core-0\.1\.79-r8/u);
});