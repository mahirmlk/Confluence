import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { fileURLToPath } from "node:url";
import test from "node:test";

const root = new URL("../", import.meta.url);
const read = (path) => readFileSync(fileURLToPath(new URL(path, root)), "utf8");

test("local decision paths use the shared Pyodide engine and validate measured output", () => {
  const page = (read("src/components/lab/ExperimentView.tsx") + read("src/components/lab/LabShell.tsx") + read("src/components/lab/CompareView.tsx") + read("src/components/lab/NotebookView.tsx") + read("src/components/lab/SetupFolder.tsx") + read("src/components/lab/LabSession.tsx"));
  const worker = read("public/workers/ml-core.worker.js");
  const validator = read("../packages/module-registry/classical-ml-workspace-validator.cjs");
  const engine = read("../packages/compute-core/src/experiment-engine.ts");

  assert.match(page, /operation:\s*"decision-path"/u);
  assert.match(page, /Local query fit completed with scikit-learn/u);
  assert.match(page, /value\.path\.length > 64/u);
  assert.match(worker, /operation === "decision-path"/u);
  assert.match(worker, /compute_decision_path_from_data/u);
  assert.match(validator, /validateUploadedClassifierBudget\(\{ \.\.\.request, resolution: 1 \}, classCount\)/u);
  assert.match(engine, /"decision-path"/u);
});
