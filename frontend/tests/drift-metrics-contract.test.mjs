import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";
import test from "node:test";
import { fileURLToPath } from "node:url";

const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "../..");
const read = (file) => fs.readFileSync(path.join(root, file), "utf8").replace(/\r\n/gu, "\n");

test("drift metrics: kernel KS/Wasserstein exactness fields flow to client type and panel caption", () => {
  const kernel = read("packages/ml-core/src/confluence_ml/algorithms/robustness.py");
  assert.match(kernel, /def _ks_and_wasserstein/u);
  assert.match(kernel, /ks_statistic/u);
  assert.match(kernel, /wasserstein1_over_training_std/u);
  assert.match(kernel, /integral \|F_base - F_shift\| dx|CDF integral|segment width/u);
  assert.match(kernel, /no universal drift alarm threshold|universal PSI threshold is implied/u);

  const client = read("packages/compute-core/src/local-ml.ts");
  assert.match(client, /ks_statistic: number/u);
  assert.match(client, /wasserstein1: number/u);
  assert.match(client, /wasserstein1_over_training_std: number \| null/u);
  assert.match(client, /worker-ml-core-0\.1\.77-r6|pyodide-0\.27\.7:ml-core-25706a3d4c0983dc6aec770cd74784fb331ce2a9452888abf452a314761a5e01/u);

  const panel = read("frontend/src/components/metrics/LocalRobustnessPanel.tsx");
  assert.match(panel, /KS: \{distribution\.ks_statistic\.toFixed\(3\)\}/u);
  assert.match(panel, /Wasserstein-1:/u);
  assert.match(panel, /training σ/u);
  assert.match(panel, /likewise descriptive/u);
});
