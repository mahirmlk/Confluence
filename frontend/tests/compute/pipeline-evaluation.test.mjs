import assert from "node:assert/strict";
import test from "node:test";
import { createRunArtifactEnvelope } from "../../src/lib/compute/run-artifact-envelope.ts";
import { compareGuestLabRunArtifacts, validateGuestLabRunArtifact } from "../../src/lib/compute/lab-artifact-contract.ts";
import { derivePipelineEvaluation, hasValidHoldoutOutcomes, pipelineEvaluationCompatibilityKey } from "../../src/lib/compute/pipeline-evaluation.ts";

const sourceHash = "a".repeat(64);
const evaluation = () => ({
  evaluator_version: "binary-classification-v1",
  source_sha256: sourceHash,
  feature_names: ["measure_a", "measure_b"], target_name: "outcome", class_names: ["negative", "positive"],
  source_row_count: 160, included_row_count: 160, excluded_row_count: 0,
  split: { strategy: "stratified random holdout", test_fraction: 0.25, random_state: 42, holdout_row_ids: Array.from({ length: 40 }, (_, index) => `${sourceHash}:${index}`) },
  positive_class_id: 1, score_order: [0, 1],
  cases: Array.from({ length: 40 }, (_, index) => {
    const patterns = [
      { expected_class: 1, predicted_class: 1, class_scores: [0.1, 0.9] },
      { expected_class: 1, predicted_class: 0, class_scores: [0.8, 0.2] },
      { expected_class: 0, predicted_class: 1, class_scores: [0.2, 0.8] },
      { expected_class: 0, predicted_class: 0, class_scores: [0.9, 0.1] },
    ];
    return { row_id: `${sourceHash}:${index}`, status: "evaluated", ...patterns[index % 4] };
  }),
});

const config = (C = 1) => ({
  dataset_kind: "mapped-csv", n_samples: 160, n_features: 2, scaler: "standard",
  select_features: 2, pca_components: 1, classifier: "logistic-regression", hyperparameters: { C }, random_state: 42,
});

async function artifact(value, configValue = config(), runId = `pipeline-run-${Math.random()}`) {
  const evaluationValue = value;
  const summary = derivePipelineEvaluation(evaluationValue);
  return createRunArtifactEnvelope({
    run_id: runId, module_id: "pipeline-engineering", execution_mode: "live-local",
    created_at: "2026-12-08T00:00:00.000Z", engine_id: "PyodideEngine", config_field: "config",
    provenance: { engine: "Pyodide Web Worker", pyodide_version: "0.27.7", python_version: "3.12.7", scikit_learn_version: "1.6.1", scikit_image_version: null, numpy_version: "2.0.2", seed: 42, ml_core_sha256: "b".repeat(64) },
    payload: { config: configValue, evaluation: evaluationValue, summary },
  });
}

test("binary metrics derive from actual evaluated cases with explicit orientation", () => {
  const result = derivePipelineEvaluation(evaluation());
  assert.equal(result.status, "complete");
  assert.equal(result.coverage, 1);
  assert.deepEqual([result.failed_cases, result.unsupported_cases, result.unevaluated_cases], [0, 0, 0]);
  assert.equal(result.accuracy.value, 0.5);
  assert.equal(result.balanced_accuracy.value, 0.5);
  assert.equal(result.roc_auc.value, 0.75);
  assert.ok(Math.abs(result.average_precision.value - 5 / 6) < 1e-15,
    `Average precision should be 5/6 within floating-point rounding; got ${result.average_precision.value}`);
  assert.equal(result.per_class[0].f1.value, 0.5);
  const tied = evaluation();
  const tiedPatterns = [
    { expected_class: 1, predicted_class: 1, class_scores: [0.1, 0.9] },
    { expected_class: 0, predicted_class: 1, class_scores: [0.1, 0.9] },
    { expected_class: 1, predicted_class: 0, class_scores: [0.8, 0.2] },
    { expected_class: 0, predicted_class: 0, class_scores: [0.8, 0.2] },
  ];
  tied.cases = tiedPatterns.map((item, index) => ({ row_id: `${sourceHash}:${index}`, status: "evaluated", ...item }));
  const tieMetrics = derivePipelineEvaluation(tied);
  assert.equal(tieMetrics.roc_auc.value, 0.5);
  assert.equal(tieMetrics.average_precision.value, 0.5);
  const perfectlyRanked = evaluation();
  perfectlyRanked.cases = perfectlyRanked.cases.map((item) => ({ ...item, predicted_class: item.expected_class, class_scores: item.expected_class === 1 ? [0.1, 0.9] : [0.9, 0.1] }));
  assert.equal(derivePipelineEvaluation(perfectlyRanked).roc_auc.value, 1);
  const inverselyRanked = evaluation();
  inverselyRanked.cases = inverselyRanked.cases.map((item) => ({ ...item, predicted_class: item.expected_class === 1 ? 0 : 1, class_scores: item.expected_class === 1 ? [0.9, 0.1] : [0.1, 0.9] }));
  assert.equal(derivePipelineEvaluation(inverselyRanked).roc_auc.value, 0);
});

test("holdout outcomes are ordered by canonical source IDs and predictions match score argmax", () => {
  const value = evaluation();
  const base = { evaluator_version: value.evaluator_version, source_sha256: value.source_sha256, source_row_count: value.source_row_count, included_row_count: value.included_row_count, feature_names: value.feature_names, target_name: value.target_name, class_names: value.class_names, test_row_ids: value.split.holdout_row_ids, score_order: value.score_order, positive_class_id: value.positive_class_id, cases: value.cases };
  assert.equal(hasValidHoldoutOutcomes(base), true);
  assert.equal(hasValidHoldoutOutcomes({ ...base, cases: base.cases.map((item, index) => index === 0 ? { ...item, predicted_class: 0 } : item) }), false);
  assert.equal(hasValidHoldoutOutcomes({ ...base, test_row_ids: [...base.test_row_ids].reverse() }), false);
});

test("mapped pipeline audit counters are optional for legacy artifacts and strict for new runs", async () => {
  const legacy = evaluation();
  const validNew = { ...legacy, source_row_count: 164, excluded_row_count: 4, excluded_blank_target_count: 3, excluded_invalid_feature_row_count: 1, missing_feature_cell_count: 17 };
  const base = { evaluator_version: validNew.evaluator_version, source_sha256: validNew.source_sha256,
    source_row_count: validNew.source_row_count, included_row_count: validNew.included_row_count,
    excluded_row_count: validNew.excluded_row_count, excluded_blank_target_count: validNew.excluded_blank_target_count,
    excluded_invalid_feature_row_count: validNew.excluded_invalid_feature_row_count,
    missing_feature_cell_count: validNew.missing_feature_cell_count, feature_names: validNew.feature_names,
    target_name: validNew.target_name, class_names: validNew.class_names,
    test_row_ids: validNew.split.holdout_row_ids, score_order: validNew.score_order,
    positive_class_id: validNew.positive_class_id, cases: validNew.cases };
  assert.equal(hasValidHoldoutOutcomes(base), true);
  assert.equal(hasValidHoldoutOutcomes({ ...base, excluded_invalid_feature_row_count: 0 }), false);
  assert.equal(hasValidHoldoutOutcomes({ ...base, missing_feature_cell_count: -1 }), false);
  assert.equal(hasValidHoldoutOutcomes({ ...base, missing_feature_cell_count: undefined }), false,
    "new audit counters are an all-or-none group");
  assert.equal(validateGuestLabRunArtifact(await artifact(legacy)).valid, true,
    "legacy artifacts without audit counters remain readable");
  const validated = validateGuestLabRunArtifact(await artifact(validNew));
  assert.equal(validated.valid, true);
  if (validated.valid) assert.equal(validated.artifact.payload.evaluation.missing_feature_cell_count, 17);
});

test("unsupported metrics and case failures remain unavailable or lower coverage, never zero-filled", () => {
  const cases = evaluation();
  cases.cases[3] = { row_id: cases.cases[3].row_id, status: "failed", reason: "model score unavailable" };
  const result = derivePipelineEvaluation(cases);
  assert.equal(result.status, "partial");
  assert.equal(result.coverage, 39 / 40);
  assert.equal(result.failed_cases, 1);
  const absentPositive = { ...cases, cases: cases.cases.slice(0, 2).map((item) => ({ ...item, expected_class: 1, predicted_class: 0, class_scores: [0.8, 0.2] })) };
  const unsupported = derivePipelineEvaluation(absentPositive);
  assert.equal(unsupported.per_class[1].precision.value, null);
  assert.ok(unsupported.per_class[1].precision.unsupported_reason);
  assert.equal(unsupported.per_class[1].f1.value, 0);
  assert.equal(unsupported.roc_auc.value, null);
});

test("saved pipeline artifacts validate and compare only on the exact evaluation fingerprint", async () => {
  const baseline = await artifact(evaluation(), config(1), "pipeline-run-baseline");
  const candidate = await artifact(evaluation(), config(2), "pipeline-run-candidate");
  await validateGuestLabRunArtifact(baseline);
  const compatible = compareGuestLabRunArtifacts(baseline, candidate);
  assert.equal(compatible.compatible, true);
  assert.equal(compatible.metrics.find((item) => item.name === "accuracy")?.delta, 0);
  assert.equal(pipelineEvaluationCompatibilityKey(baseline.payload.evaluation), pipelineEvaluationCompatibilityKey(candidate.payload.evaluation));
  await assert.rejects(async () => validateGuestLabRunArtifact(await artifact({ ...evaluation(), split: { ...evaluation().split, test_fraction: 0.2 } })));
  await assert.rejects(async () => validateGuestLabRunArtifact(await artifact({ ...evaluation(), class_names: ["positive", "negative"] })));
  await assert.rejects(async () => validateGuestLabRunArtifact(await artifact(evaluation(), { ...config(), hyperparameters: { C: 11 } })));

  const changedHoldout = evaluation();
  changedHoldout.split.holdout_row_ids[0] = `${sourceHash}:99`;
  changedHoldout.cases[0].row_id = `${sourceHash}:99`;
  const incompatible = compareGuestLabRunArtifacts(baseline, await artifact(changedHoldout, config(1), "pipeline-run-other-split"));
  assert.equal(incompatible.compatible, false);
  assert.match(incompatible.reason, /ordered holdout IDs/u);
});

test("pipeline evaluation artifact stores outcomes and scores without raw feature rows", async () => {
  const value = evaluation();
  assert.equal(value.cases.length, value.split.holdout_row_ids.length);
  const saved = await artifact(value);
  const serialized = JSON.stringify(saved.payload);
  assert.match(serialized, /row_id/u);
  assert.match(serialized, /class_scores/u);
  assert.doesNotMatch(serialized, /measurement|raw_preview|feature_rows/u);
  const tampered = await createRunArtifactEnvelope({
    run_id: "pipeline-run-tampered-summary", module_id: "pipeline-engineering", execution_mode: "live-local",
    created_at: "2026-12-08T00:00:00.000Z", engine_id: "PyodideEngine", config_field: "config",
    provenance: saved.provenance,
    payload: { ...saved.payload, summary: { ...saved.payload.summary, accuracy: { ...saved.payload.summary.accuracy, value: 0 } } },
  });
  await assert.rejects(() => validateGuestLabRunArtifact(tampered), /module's supported recorded-result contract/u);
  const malformedCase = evaluation();
  malformedCase.cases[0] = { row_id: malformedCase.cases[0].row_id, status: "failed", reason: "score missing", expected_class: 1 };
  await assert.rejects(async () => validateGuestLabRunArtifact(await artifact(malformedCase)), /module's supported recorded-result contract/u);
});
