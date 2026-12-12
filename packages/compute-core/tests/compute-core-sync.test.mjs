import assert from "node:assert/strict";
import { createHash } from "node:crypto";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import test from "node:test";

const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");
const FILES = [
  "fairness-metrics.ts",
  "robustness-metrics.ts",
  "local-result-cache.ts",
  "local-runtime-probe.ts",
  "runtime-asset-cache.ts",
  "dedicated-worker-events.ts",
  "local-classifier-capabilities.ts",
  "local-dataset-capabilities.ts",
  "pipeline-evaluation.ts",
];
const normalize = (text) => text
  .replace(/\r\n/gu, "\n")
  .replaceAll("../../schemas/src/worker-contract.ts", "WORKERCONTRACT")
  .replaceAll("./worker-contract.ts", "WORKERCONTRACT");
const hash = (buf) => createHash("sha256").update(normalize(buf.toString("utf8"))).digest("hex");

test("every synced file matches its frontend copy (EOL + contract-specifier normalized)", () => {
  for (const file of FILES) {
    const source = fs.readFileSync(path.join(root, "src", file));
    const copy = fs.readFileSync(path.resolve(root, "../../frontend/src/lib/compute", file));
    assert.equal(hash(copy), hash(source), file);
  }
});

test("package metadata declares exports and sync entry point", () => {
  const pkg = JSON.parse(fs.readFileSync(path.join(root, "package.json"), "utf8"));
  assert.equal(pkg.name, "@confluence/compute-core");
  assert.equal(pkg.private, true);
  for (const sub of ["dedicated-worker-events", "runtime-asset-cache", "local-runtime-probe", "local-result-cache", "fairness-metrics", "robustness-metrics", "local-classifier-capabilities", "local-dataset-capabilities", "pipeline-evaluation"]) {
    assert.ok(pkg.exports[`./${sub}`], `missing export ./${sub}`);
  }
  assert.match(pkg.scripts.sync, /sync-compute-core/u);
});

test("package sources run standalone (wilson interval + cache revision)", async () => {
  const fairness = await import("../src/fairness-metrics.ts");
  const interval = fairness.wilson95(40, 100);
  assert.ok(interval.lower > 0.3 && interval.upper < 0.55, `wilson95 ${JSON.stringify(interval)}`);
  assert.equal(fairness.wilson95(0, 0), null);
  const cache = await import("../src/local-result-cache.ts");
  assert.match(cache.LOCAL_RESULT_CACHE_REVISION, /^worker-ml-core-/u);
  const events = await import("../src/dedicated-worker-events.ts");
  assert.equal(typeof events.bindDedicatedWorkerEvents, "function");
});

test("capability catalogs run standalone (parameters, budgets, pipeline evaluation)", async () => {
  const classifiers = await import("../src/local-classifier-capabilities.ts");
  assert.equal(classifiers.LOCAL_CLASSIFIER_ALGORITHMS.length, 15);
  assert.equal(classifiers.isLocalClassifierAlgorithm("knn"), true);
  assert.equal(classifiers.isLocalClassifierAlgorithm("spectral"), false);
  assert.deepEqual(classifiers.localClassifierParameterKeys("knn"), ["n_neighbors"]);
  assert.deepEqual(classifiers.localClassifierParameterKeys("logistic-regression"), ["C"]);
  assert.equal(classifiers.localClassifierParameterKeys("nope"), null);
  assert.deepEqual(classifiers.localClassifierBudget("knn", "blobs"), { rows: 1000, grid: 120, classes: 10 });
  assert.equal(classifiers.localClassifierParameterError("knn", { n_neighbors: 5 }), null);
  assert.match(classifiers.localClassifierParameterError("knn", { n_neighbors: 0 }), /at least 1 and at most 30/u);

  const datasets = await import("../src/local-dataset-capabilities.ts");
  assert.equal(datasets.isLocalBuiltinClassificationDataset("iris"), true);
  assert.equal(datasets.isLocalBuiltinClassificationDataset("blobs"), false, "blobs is synthetic, not builtin");
  assert.equal(datasets.localBuiltinClassificationRowLimit("iris"), 150);
  assert.equal(datasets.isLocalSyntheticClassificationDataset("blobs-3class"), true);
  assert.equal(datasets.localSyntheticClassificationClassCount("blobs-3class"), 3);
  assert.equal(datasets.supportsLocalLdaDataset("iris"), true);
  assert.equal(datasets.supportsLocalLdaDataset("blobs"), false);

  const pipeline = await import("../src/pipeline-evaluation.ts");
  assert.equal(pipeline.PIPELINE_EVALUATOR_VERSION, "binary-classification-v1");
  const evaluation = {
    evaluator_version: pipeline.PIPELINE_EVALUATOR_VERSION,
    source_sha256: "a".repeat(64),
    feature_names: ["f1"],
    target_name: "y",
    class_names: ["neg", "pos"],
    source_row_count: 16,
    included_row_count: 16,
    excluded_row_count: 0,
    split: { strategy: "holdout", test_fraction: 0.25, random_state: 42, holdout_row_ids: ["r1", "r2", "r3", "r4"] },
    positive_class_id: 1,
    score_order: [0, 1],
    cases: [
      { row_id: "r1", status: "evaluated", expected_class: 0, predicted_class: 0, class_scores: [0.9, 0.1] },
      { row_id: "r2", status: "evaluated", expected_class: 1, predicted_class: 1, class_scores: [0.2, 0.8] },
      { row_id: "r3", status: "evaluated", expected_class: 1, predicted_class: 0, class_scores: [0.7, 0.3] },
      { row_id: "r4", status: "evaluated", expected_class: 0, predicted_class: 1, class_scores: [0.4, 0.6] },
    ],
  };
  const summary = pipeline.derivePipelineEvaluation(evaluation);
  assert.equal(summary.status, "complete");
  assert.equal(summary.accuracy.value, 0.5);
  assert.deepEqual(summary.confusion_matrix, [[1, 1], [1, 1]]);
  assert.equal(summary.coverage, 1);
  const key = pipeline.pipelineEvaluationCompatibilityKey(evaluation);
  assert.equal(key, pipeline.pipelineEvaluationCompatibilityKey(evaluation), "compatibility key is stable");
  assert.notEqual(key, pipeline.pipelineEvaluationCompatibilityKey({ ...evaluation, source_row_count: 17 }), "compatibility key reacts to source changes");
});
