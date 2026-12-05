import assert from "node:assert/strict";
import { readFile } from "node:fs/promises";
import { fileURLToPath } from "node:url";
import { dirname, resolve } from "node:path";
import test from "node:test";

const here = dirname(fileURLToPath(import.meta.url));

test("local logistic previews use the selected seeded dataset through the shared classifier operation", async () => {
  const [app, worker, engine] = await Promise.all([
    readFile(resolve(here, "../../src/app/app/page.tsx"), "utf8"),
    readFile(resolve(here, "../../public/workers/ml-core.worker.js"), "utf8"),
    readFile(resolve(here, "../../src/lib/compute/experiment-engine.ts"), "utf8"),
  ]);

  assert.match(app, /operation: "synthetic-classification",\s*algorithm: "logistic-regression",\s*dataset_name: datasetName,\s*hyperparameters:/u);
  assert.match(worker, /operation === "synthetic-classification"/u);
  assert.match(engine, /"synthetic-classification"/u);
});

