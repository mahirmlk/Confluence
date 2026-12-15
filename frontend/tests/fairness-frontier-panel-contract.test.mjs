import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";
import test from "node:test";
import { fileURLToPath } from "node:url";

const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "../..");
const read = (file) => fs.readFileSync(path.join(root, file), "utf8").replace(/\r\n/gu, "\n");

test("fairness panel renders the threshold frontier from measured holdout scores with honest labeling", () => {
  const panel = read("frontend/src/components/metrics/LocalFairnessPanel.tsx");
  assert.match(panel, /summarizeFairnessFrontier/u);
  assert.match(panel, /sweepFairnessThresholds/u);
  assert.match(panel, /equal-opportunity gap/u);
  assert.match(panel, /Threshold frontier on this holdout/u);
  assert.match(panel, /AUC by slice/u);
  assert.match(panel, /Selecting a threshold from this same holdout is optimistic/u);
  assert.match(panel, /descriptive tradeoff, not a chosen operating point/u);
  assert.doesNotMatch(panel, /optimal threshold|best threshold is/u);

  const metrics = read("packages/compute-core/src/fairness-metrics.ts");
  assert.match(metrics, /export function sweepFairnessThresholds/u);
  assert.match(metrics, /export function groupedAuc/u);
  assert.match(metrics, /export function summarizeFairnessFrontier/u);
  assert.match(metrics, /Mann-Whitney/u);
  assert.match(metrics, /accuracy_tolerance/u);
});
