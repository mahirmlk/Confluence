import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";
import test from "node:test";
import { fileURLToPath } from "node:url";

const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "../..");
const read = (file) => fs.readFileSync(path.join(root, file), "utf8").replace(/\r\n/gu, "\n");

test("uploaded multiclass temperature calibration is wired validator -> worker -> client -> page (kernel reused)", () => {
  const kernel = read("packages/ml-core/src/confluence_ml/algorithms/multiclass_calibration.py");
  assert.match(kernel, /held_out_multiclass_temperature_calibration/u);
  assert.match(kernel, /at least three classes/u);

  const validator = read("packages/module-registry/classical-ml-workspace-validator.cjs");
  assert.match(validator, /"uploaded-multiclass-temperature-calibration"/u);
  assert.match(validator, /Mapped CSV multiclass temperature calibration requires 150/u);
  assert.match(validator, /Each mapped multiclass class needs at least 30 rows/u);
  assert.match(validator, /unique stable source row ID/u);
  assert.match(validator, /validateUploadedClassifierBudget\(\{ \.\.\.request, resolution: 1 \}, classCount\)/u);

  const worker = read("frontend/public/workers/ml-core.worker.js");
  assert.match(worker, /request\.operation === "uploaded-multiclass-temperature-calibration"/u);
  assert.match(worker, /StandardScaler/u);
  assert.match(worker, /held_out_multiclass_temperature_calibration/u);
  assert.match(worker, /CORE_WHEEL_SHA256 = "522c4948b27199bfcdf3b7d374f6e292373fd016afeebd3bff3040bb20813c4c"/u);

  const client = read("packages/compute-core/src/local-ml.ts");
  assert.match(client, /operation: "uploaded-multiclass-temperature-calibration"/u);
  assert.match(client, /runUploadedMulticlassTemperatureCalibration/u);
  assert.match(client, /source_sha256/u);
  assert.match(client, /row_ids/u);

  const page = (read("frontend/src/components/lab/ExperimentView.tsx") + read("frontend/src/components/lab/LabShell.tsx") + read("frontend/src/components/lab/CompareView.tsx") + read("frontend/src/components/lab/NotebookView.tsx") + read("frontend/src/components/lab/SetupFolder.tsx") + read("frontend/src/components/lab/LabSession.tsx"));
  assert.match(page, /Multiclass calibration \(CSV\)/u);
  assert.match(page, /fetchLocalUploadedMulticlassTemperatureCalibration/u);
  assert.match(page, /uploaded-multiclass-temperature-calibration/u);
  assert.match(page, /training-only scaling inside the pipeline/u);
  assert.match(page, /uploadedMulticlassGenerationRef/u);

  // Result-cache revision bumped for the worker change (wheel 0.1.79).
  const resultCache = read("packages/compute-core/src/local-result-cache.ts");
  assert.match(resultCache, /worker-ml-core-0\.1\.79-r8/u);
});