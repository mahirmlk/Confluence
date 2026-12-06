import assert from "node:assert/strict";
import { readFile } from "node:fs/promises";
import { fileURLToPath } from "node:url";
import { dirname, resolve } from "node:path";
import test from "node:test";

const here = dirname(fileURLToPath(import.meta.url));

test("local previews route synthetic and registered datasets through shared classifier operations", async () => {
  const [app, worker, engine] = await Promise.all([
    readFile(resolve(here, "../../src/app/app/page.tsx"), "utf8"),
    readFile(resolve(here, "../../public/workers/ml-core.worker.js"), "utf8"),
    readFile(resolve(here, "../../src/lib/compute/experiment-engine.ts"), "utf8"),
  ]);

  assert.match(app, /operation: "synthetic-classification",\s*algorithm: "logistic-regression",\s*dataset_name: datasetName,\s*hyperparameters:/u);
  assert.match(worker, /operation === "synthetic-classification" \|\| request\.operation === "builtin-classification"/u);
  assert.match(worker, /"builtin-classification"/u);
  assert.match(worker, /request\.noise !== 0/u);
  assert.match(worker, /Object\.hasOwn\(LOCAL_BUILTIN_CLASSIFICATION_DATASETS, request\.dataset_name\)/u);
  assert.match(app, /scikit-learn \$\{datasetName\} \(registered built-in\)/u);
  assert.match(engine, /"builtin-classification"/u);
});
