import assert from "node:assert/strict";
import { readFile } from "node:fs/promises";
import { fileURLToPath } from "node:url";
import { dirname, resolve } from "node:path";
import test from "node:test";

const here = dirname(fileURLToPath(import.meta.url));

test("local previews route synthetic and registered datasets through shared classifier operations", async () => {
  const [app, worker, engine] = await Promise.all([
    ((async () => { const parts = await Promise.all([readFile(resolve(here, "../../src/components/lab/ExperimentView.tsx"), "utf8"), readFile(resolve(here, "../../src/components/lab/LabShell.tsx"), "utf8"), readFile(resolve(here, "../../src/components/lab/CompareView.tsx"), "utf8"), readFile(resolve(here, "../../src/components/lab/NotebookView.tsx"), "utf8"), readFile(resolve(here, "../../src/components/lab/SetupFolder.tsx"), "utf8"), readFile(resolve(here, "../../src/components/lab/LabSession.tsx"), "utf8")]); return parts.join(""); })()),
    readFile(resolve(here, "../../public/workers/ml-core.worker.js"), "utf8"),
    readFile(resolve(here, "../../../packages/compute-core/src/experiment-engine.ts"), "utf8"),
  ]);

  assert.match(app, /operation: "synthetic-classification",\s*algorithm: "logistic-regression",\s*dataset_name: datasetName,\s*hyperparameters:/u);
  assert.match(worker, /operation === "synthetic-classification" \|\| request\.operation === "builtin-classification"/u);
  assert.match(worker, /"builtin-classification"/u);
  assert.match(worker, /request\.noise !== 0/u);
  assert.match(worker, /isBuiltinClassificationDataset\(request\.dataset_name\)/u);
  assert.match(app, /scikit-learn \$\{datasetName\} \(registered built-in\)/u);
  assert.match(engine, /"builtin-classification"/u);
});
