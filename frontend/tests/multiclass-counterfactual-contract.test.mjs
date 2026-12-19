import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";
import test from "node:test";
import { fileURLToPath } from "node:url";

const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "../..");
const read = (file) => fs.readFileSync(path.join(root, file), "utf8").replace(/\r\n/gu, "\n");

test("multiclass counterfactual is wired kernel -> validator -> worker -> client -> panel -> page", () => {
  const kernel = read("packages/ml-core/src/confluence_ml/algorithms/multiclass_counterfactuals.py");
  assert.match(kernel, /held_out_multiclass_counterfactual/u);
  assert.match(kernel, /at least three classes/u);
  assert.match(kernel, /first misclassified/i);
  assert.match(kernel, /normalized_distance/u);
  assert.match(kernel, /no-single-feature-flip/u);
  assert.match(kernel, /does not prove changing the real-world feature/u);

  const validator = read("packages/module-registry/classical-ml-workspace-validator.cjs");
  assert.match(validator, /"multiclass-counterfactual"/u);
  assert.match(validator, /classCount < 3/u);
  assert.match(validator, /Immutable feature must be null, 0 or 1/u);

  const worker = read("frontend/public/workers/ml-core.worker.js");
  assert.match(worker, /request\.operation === "multiclass-counterfactual"/u);
  assert.match(worker, /held_out_multiclass_counterfactual/u);
  assert.match(worker, /CORE_WHEEL_SHA256 = "522c4948b27199bfcdf3b7d374f6e292373fd016afeebd3bff3040bb20813c4c"/u);
  assert.match(worker, /\/ml-core\/v0\.1\.79\//u);

  const client = read("packages/compute-core/src/local-ml.ts");
  assert.match(client, /operation: "multiclass-counterfactual"/u);
  assert.match(client, /runMulticlassCounterfactual/u);
  assert.match(client, /MulticlassCounterfactualResult/u);
  assert.match(client, /immutable_feature_index/u);

  const panel = read("frontend/src/components/metrics/MulticlassCounterfactualPanel.tsx");
  assert.match(panel, /true class among/u);
  assert.match(panel, /does not prove changing the real feature/u);
  assert.match(panel, /Best attempt \(no flip\)/u);
  assert.match(panel, /misclassified holdout sample\(s\)/u);

  const page = (read("frontend/src/components/lab/ExperimentView.tsx") + read("frontend/src/components/lab/LabShell.tsx") + read("frontend/src/components/lab/CompareView.tsx") + read("frontend/src/components/lab/NotebookView.tsx") + read("frontend/src/components/lab/SetupFolder.tsx") + read("frontend/src/components/lab/LabSession.tsx"));
  assert.match(page, /MulticlassCounterfactualPanel/u);
  assert.match(page, /Multiclass counterfactual/u);
  assert.match(page, /isLocalMulticlassSyntheticClassificationDataset/u);
  assert.match(page, /fetchLocalMulticlassCounterfactual/u);
  assert.match(page, /multiclassCounterfactualGenerationRef/u);

  const pyproject = read("packages/ml-core/pyproject.toml");
  assert.match(pyproject, /version = "0\.1\.79"/u);
  const resultCache = read("packages/compute-core/src/local-result-cache.ts");
  assert.match(resultCache, /worker-ml-core-0\.1\.79-r8/u);
});