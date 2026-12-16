import assert from "node:assert/strict";
import { readFile } from "node:fs/promises";
import { fileURLToPath } from "node:url";
import { dirname, resolve } from "node:path";
import test from "node:test";

const here = dirname(fileURLToPath(import.meta.url));
const read = (path) => readFile(resolve(here, path), "utf8");

test("training-error Autopsy is a bounded local Pyodide command", async () => {
  const [worker, validator, engine, core] = await Promise.all([
    read("../public/workers/ml-core.worker.js"),
    read("../public/workers/classical-ml-workspace-validator.js"),
    read("../../packages/compute-core/src/experiment-engine.ts"),
    read("../../packages/ml-core/src/confluence_ml/algorithms/training_errors.py"),
  ]);

  assert.match(worker, /operation === "training-errors"/u);
  assert.match(worker, /const request = validate\(rawRequest\)/u);
  assert.match(validator, /operation === "training-errors"[\s\S]*?\["operation", "algorithm", "dataset_name", "hyperparameters", "noise", "n_samples"\]/u);
  assert.match(validator, /validateSyntheticDiagnosticClassifier\(request\)/u);
  assert.match(worker, /build_training_error_autopsy\(/u);
  assert.match(worker, /max_cases=20, neighbor_count=3/u);
  assert.match(worker, /"training-errors"/u);
  assert.match(engine, /"training-errors"/u);
  assert.match(engine, /"classification-coefficients"/u);
  assert.match(core, /This deliberately reports resubstitution errors/u);
  assert.match(core, /estimator_factory=None/u);
});
