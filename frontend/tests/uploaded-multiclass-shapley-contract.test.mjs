import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";
import test from "node:test";
import { fileURLToPath } from "node:url";

const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "../..");
const read = (file) => fs.readFileSync(path.join(root, file), "utf8").replace(/\r\n/gu, "\n");

test("uploaded multiclass SHAP is wired validator -> worker -> client -> page (kernel reused)", () => {
  const kernel = read("packages/ml-core/src/confluence_ml/algorithms/multiclass_shapley.py");
  assert.match(kernel, /held_out_multiclass_shapley_attribution/u);
  assert.match(kernel, /per_class_contributions/u);
  assert.match(kernel, /efficiency_residuals/u);

  const validator = read("packages/module-registry/classical-ml-workspace-validator.cjs");
  assert.match(validator, /"uploaded-multiclass-shapley"/u);
  assert.match(validator, /Mapped CSV multiclass SHAP requires 150/u);
  assert.match(validator, /Each mapped multiclass class needs at least 20 rows/u);
  assert.match(validator, /unique stable source row ID/u);
  assert.match(validator, /validateUploadedClassifierBudget\(\{ \.\.\.request, resolution: 1 \}, classCount\)/u);

  const worker = read("frontend/public/workers/ml-core.worker.js");
  assert.match(worker, /request\.operation === "uploaded-multiclass-shapley"/u);
  assert.match(worker, /StandardScaler/u);
  assert.match(worker, /held_out_multiclass_shapley_attribution/u);

  const client = read("packages/compute-core/src/local-ml.ts");
  assert.match(client, /operation: "uploaded-multiclass-shapley"/u);
  assert.match(client, /runUploadedMulticlassShapley/u);
  assert.match(client, /source_sha256/u);
  assert.match(client, /background_size/u);

  const page = (read("frontend/src/components/lab/ExperimentView.tsx") + read("frontend/src/components/lab/LabShell.tsx") + read("frontend/src/components/lab/CompareView.tsx") + read("frontend/src/components/lab/NotebookView.tsx") + read("frontend/src/components/lab/SetupFolder.tsx") + read("frontend/src/components/lab/LabSession.tsx"));
  assert.match(page, /Multiclass SHAP attributions \(CSV\)/u);
  assert.match(page, /MulticlassShapleyPanel/u);
  assert.match(page, /fetchLocalUploadedMulticlassShapley/u);
  assert.match(page, /training-only scaling inside the pipeline/u);
  assert.match(page, /uploadedShapleyGenerationRef/u);

  // Result-cache revision bumped again for the worker change (wheel 0.1.79).
  const resultCache = read("packages/compute-core/src/local-result-cache.ts");
  assert.match(resultCache, /worker-ml-core-0\.1\.79-r8/u);
});
