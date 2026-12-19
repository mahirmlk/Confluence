import assert from "node:assert/strict";
import { readFile } from "node:fs/promises";
import { fileURLToPath } from "node:url";
import { dirname, resolve } from "node:path";
import test from "node:test";

const here = dirname(fileURLToPath(import.meta.url));
const read = (path) => readFile(resolve(here, path), "utf8");

test("prediction explanation is a bounded local Pyodide operation using shared Python", async () => {
  const [page, worker, validator, engine, core, registry] = await Promise.all([
    read("../src/app/app/page.tsx"),
    read("../public/workers/ml-core.worker.js"),
    read("../../packages/module-registry/classical-ml-workspace-validator.cjs"),
    read("../../packages/compute-core/src/experiment-engine.ts"),
    read("../../packages/ml-core/src/confluence_ml/algorithms/prediction_explanation.py"),
    read("../../packages/module-registry/index.cjs"),
  ]);

  assert.match(page, /operation: "prediction-explanation"/u);
  assert.doesNotMatch(page, /Use the server for this explanation|runServerPredictionExplanation/u);
  assert.match(page, /Computed locally with scikit-learn/u);
  assert.match(page, /core SHA-256 \{explainProvenance\.ml_core_sha256\}/u);
  assert.match(worker, /operation === "prediction-explanation"/u);
  assert.match(validator, /validateSyntheticDiagnosticClassifier\(request\)/u);
  assert.match(worker, /compute_classification_prediction_explanation_from_data/u);
  assert.match(engine, /"prediction-explanation"/u);
  assert.match(core, /PredictionExplainer\.explain\(model, point, feature_names/u);
  assert.match(registry, /id: "classical-ml-workspace"[\s\S]*?prediction explanations/u);
});
