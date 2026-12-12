import assert from "node:assert/strict";
import { createHash } from "node:crypto";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import test from "node:test";

const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");
const FILES = ["learning-explanations.mjs"];
const hash = (buf) => createHash("sha256").update(buf.toString("utf8").replace(/\r\n/gu, "\n")).digest("hex");

test("every synced file is byte-identical (EOL-normalized) between package and frontend copy", () => {
  for (const file of FILES) {
    const source = fs.readFileSync(path.join(root, "src", file));
    const copy = fs.readFileSync(path.resolve(root, "../../frontend/src/lib/education", file));
    assert.equal(hash(copy), hash(source), file);
  }
});

test("package metadata declares exports and sync entry point", () => {
  const pkg = JSON.parse(fs.readFileSync(path.join(root, "package.json"), "utf8"));
  assert.equal(pkg.name, "@confluence/education-core");
  assert.equal(pkg.private, true);
  assert.equal(pkg.exports["./learning-explanations"], "./src/learning-explanations.mjs");
  assert.match(pkg.scripts.sync, /sync-education-core/u);
});

test("package sources run standalone (metric semantics + boundary tips)", async () => {
  const { explainDisplayedMetric, getLearningBoundaryTip } = await import("../src/learning-explanations.mjs");

  const f1 = explainDisplayedMetric("f1", 0.875);
  assert.equal(f1.value, 0.875);
  assert.match(f1.formula, /support-weighted mean of per-class F1/u);
  assert.match(f1.explanation, /does not refit a model/u);
  assert.match(f1.explanation, /not generally the harmonic mean/u);

  // Lookup is case-insensitive; unknown metrics decline to null.
  assert.match(explainDisplayedMetric("F1", 0.5).formula, /per-class F1/u);
  assert.equal(explainDisplayedMetric("silhouette", 0.5), null);

  // Non-finite values are described without being echoed as the value.
  const nanExplained = explainDisplayedMetric("accuracy");
  assert.equal("value" in nanExplained, false);
  assert.match(nanExplained.explanation, /rare class/u);

  assert.match(explainDisplayedMetric("precision", 0.8).formula, /support-weighted mean of per-class precision/u);
  assert.match(explainDisplayedMetric("recall", 0.8).explanation, /weighted recall equals accuracy/u);
  assert.match(explainDisplayedMetric("rmse", 2.5).explanation, /target's units/u);
  assert.match(explainDisplayedMetric("r2", -0.2).explanation, /may be negative/u);

  assert.match(getLearningBoundaryTip("knn", "boundary"), /k nearest training points/u);
  assert.match(getLearningBoundaryTip("unlisted-model", "boundary"), /divides the feature space/u);
  assert.match(getLearningBoundaryTip("knn", "surface"), /Inspect how knn/u);
});
