import assert from "node:assert/strict";
import { readFile } from "node:fs/promises";
import { fileURLToPath } from "node:url";
import { dirname, resolve } from "node:path";
import test from "node:test";

const here = dirname(fileURLToPath(import.meta.url));
const read = (path) => readFile(resolve(here, path), "utf8");

test("dataset recommendations use measured local shape and preserve an explicit server fallback", async () => {
  const [worker, validator, engine, panel, core, router] = await Promise.all([
    read("../public/workers/ml-core.worker.js"),
    read("../../packages/module-registry/classical-ml-workspace-validator.cjs"),
    read("../../packages/compute-core/src/experiment-engine.ts"),
    read("../src/components/controls/RecommendPanel.tsx"),
    read("../../packages/ml-core/src/confluence_ml/algorithms/recommendations.py"),
    read("../../backend/app/routers/datasets.py"),
  ]);

  assert.match(worker, /operation === "recommendations"/u);
  assert.match(worker, /recommend_algorithms\(request\["dataset_name"\]/u);
  assert.match(validator, /request\.n_samples > MAX_SAMPLES/u);
  assert.match(engine, /"recommendations"/u);
  assert.match(panel, /operation: "recommendations"/u);
  assert.match(panel, /Analyze locally/u);
  assert.match(panel, /Server fallback/u);
  assert.match(panel, /Local analysis is the default/u);
  assert.match(panel, /a local error never switches paths automatically/u);
  const localHandler = panel.slice(panel.indexOf("const analyzeLocally"), panel.indexOf("const fetchRecommendations"));
  assert.doesNotMatch(localHandler, /fetchRecommendations|API_URL|fetch\(/u);
  assert.match(panel, /No shape-based suggestions yet/u);
  assert.doesNotMatch(panel, /DEFAULT_RECOMMENDATIONS/u);
  assert.match(core, /not fitted,\s+scored,\s+ranked by\s+validation accuracy, or probabilities of success/u);
  assert.match(router, /recommend_from_shape\(/u);
});
