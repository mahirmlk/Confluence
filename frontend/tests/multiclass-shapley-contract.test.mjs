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
  assert.match(worker, /CORE_WHEEL_SHA256 = "b0ef1daecd59b86a1044c9fa091125c62158ab640b85c72c9c237d29ba5aeb14"/u);
  assert.match(worker, /\/ml-core\/v0\.1\.76\//u);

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

  const page = read("frontend/src/app/app/page.tsx");
  assert.match(page, /MulticlassShapleyPanel/u);
  assert.match(page, /Multiclass SHAP/u);
  assert.match(page, /isLocalMulticlassSyntheticClassificationDataset/u);
  assert.match(page, /fetchLocalMulticlassShapley/u);

  const pyproject = read("packages/ml-core/pyproject.toml");
  assert.match(pyproject, /version = "0\.1\.76"/u);
  const resultCache = read("packages/compute-core/src/local-result-cache.ts");
  assert.match(resultCache, /worker-ml-core-0\.1\.76-r3/u);
});
