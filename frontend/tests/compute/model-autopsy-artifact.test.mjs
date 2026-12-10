import assert from "node:assert/strict";
import test from "node:test";
import {
  createModelAutopsyArtifactPayload,
  compareModelAutopsyArtifacts,
  MODEL_AUTOPSY_ARTIFACT_VERSION,
  modelAutopsyEvaluatorId,
  validateModelAutopsyArtifactEnvelope,
  validateModelAutopsyArtifactPayload,
} from "../../src/lib/compute/model-autopsy-artifact.ts";

const runtimeProvenance = {
  engine: "Pyodide Web Worker", pyodide_version: "0.27.7", python_version: "3.12", numpy_version: "2.2",
  scikit_learn_version: "1.6", scikit_image_version: null, seed: 42, ml_core_sha256: "c".repeat(64),
};

const source = {
  kind: "builtin",
  fingerprint: "a".repeat(64),
  label: "moons",
  rowCount: 40,
  featureNames: ["Feature 1", "Feature 2"],
  classNames: ["Class 0", "Class 1"],
  holdoutRowIds: Array.from({ length: 10 }, (_, index) => String(index + 30)),
};

function response({ candidate = false, reverseHoldout = false, uploaded = false } = {}) {
  const matrix = candidate ? [[5, 0], [1, 4]] : [[4, 1], [0, 5]];
  const diagonal = matrix[0][0] + matrix[1][1];
  const supports = matrix.map((row) => row.reduce((sum, count) => sum + count, 0));
  const predicted = matrix.map((_, column) => matrix.reduce((sum, row) => sum + row[column], 0));
  const perClass = matrix.map((row, index) => {
    const precision = predicted[index] ? matrix[index][index] / predicted[index] : 0;
    const recall = supports[index] ? matrix[index][index] / supports[index] : 0;
    return { class_label: index, precision, recall, f1: precision + recall ? 2 * precision * recall / (precision + recall) : 0, support: supports[index] };
  });
  const failure = candidate
    ? { sample_id: 39, expected_class: 1, predicted_class: 0 }
    : { sample_id: 34, expected_class: 0, predicted_class: 1 };
  const outcomes = candidate
    ? [[0, 0], [0, 0], [0, 0], [0, 0], [0, 0], [1, 1], [1, 1], [1, 1], [1, 1], [1, 0]]
    : [[0, 0], [0, 0], [0, 0], [0, 0], [0, 1], [1, 1], [1, 1], [1, 1], [1, 1], [1, 1]];
  const holdoutIds = reverseHoldout ? Array.from({ length: 10 }, (_, index) => index + 30).reverse() : Array.from({ length: 10 }, (_, index) => index + 30);
  const orderedOutcomes = reverseHoldout ? [...outcomes].reverse() : outcomes;
  return {
    schema_version: 1,
    provenance: { engine: "Pyodide Web Worker", model_class: "LogisticRegression", python_version: "3.12", numpy_version: "2.2", scikit_learn_version: "1.6", computed_at: "2026-12-09T00:00:00.000Z" },
    config: { algorithm: "logistic-regression", dataset_name: uploaded ? "uploaded-csv" : "moons", hyperparameters: { C: 1 }, effective_hyperparameters: { C: 1 }, noise: 0.2, n_samples: 40, requested_n_samples: 40, test_fraction: 0.25, random_state: 42 },
    split: { strategy: "stratified random holdout", train_size: 30, test_size: 10, test_fraction: 0.25, random_state: 42, note: "Training rows are separate from the untouched holdout.", train_sample_ids: Array.from({ length: 30 }, (_, index) => index), holdout_sample_ids: holdoutIds },
    feature_names: ["Feature 1", "Feature 2"],
    metrics: { accuracy: diagonal / 10, balanced_accuracy: (perClass[0].recall + perClass[1].recall) / 2, errors: 10 - diagonal, total: 10, per_class: perClass, confusion_matrix: matrix },
    cases: holdoutIds.map((sample_id, index) => ({ sample_id, expected_class: orderedOutcomes[index][0], predicted_class: orderedOutcomes[index][1], probabilities: [{ class_label: 0, probability: orderedOutcomes[index][1] === 0 ? 0.7 : 0.3 }, { class_label: 1, probability: orderedOutcomes[index][1] === 1 ? 0.7 : 0.3 }] })),
    failures: [{
      ...(uploaded ? { source_row_id: `source-row-${failure.sample_id}` } : {}),
      sample_id: failure.sample_id, features: [
        { name: "Feature 1", value: 1.25, train_min: -1, train_max: 1, inside_train_range: false },
        { name: "Feature 2", value: 0.5, train_min: -1, train_max: 1, inside_train_range: true },
      ], expected_class: failure.expected_class, predicted_class: failure.predicted_class,
      predicted_probability: candidate ? 0.7 : 0.7, true_class_probability: candidate ? 0.3 : 0.3, margin: 0.4,
      probabilities: candidate ? [{ class_label: 0, probability: 0.7 }, { class_label: 1, probability: 0.3 }] : [{ class_label: 0, probability: 0.3 }, { class_label: 1, probability: 0.7 }],
      neighbors: [{ sample_id: 2, label: 0, distance: 0.4, features: [{ name: "Feature 1", value: -0.2 }, { name: "Feature 2", value: 0.1 }] }],
      neighbor_distance_space: "Euclidean distance in feature space", evidence: [], observations: [], hypotheses: [],
      proposed_test: null, proposed_test_unavailable_reason: "No bounded test is available.",
    }],
    failure_count: 1, returned_failure_count: 1, truncated: false, limitations: ["One holdout split."],
  };
}

const config = (role, parentRunId = null, overrides = {}) => ({
  artifactVersion: MODEL_AUTOPSY_ARTIFACT_VERSION,
  evaluatorId: modelAutopsyEvaluatorId(runtimeProvenance),
  source: structuredClone(source),
  role,
  parentRunId,
  ...overrides,
});

function envelope(runId, payload) {
  return { module_id: "model-autopsy", run_id: runId, engine_id: "PyodideEngine", execution_mode: "live-local", provenance: structuredClone(runtimeProvenance), payload };
}

test("saved Autopsy evidence checks confusion metrics and omits raw feature rows", () => {
  const payload = createModelAutopsyArtifactPayload(config("baseline"), response());
  assert.equal(validateModelAutopsyArtifactPayload(payload), true);
  assert.equal(validateModelAutopsyArtifactEnvelope(envelope("autopsy-baseline", payload)), true);
  const mismatchedRuntime = envelope("autopsy-runtime-mismatch", payload);
  mismatchedRuntime.provenance.numpy_version = "2.3";
  assert.equal(validateModelAutopsyArtifactEnvelope(mismatchedRuntime), false);
  assert.equal(payload.result.metrics.accuracy, 0.9);
  assert.equal("value" in payload.result.failures[0].features[0], false);
  assert.equal("features" in payload.result.failures[0].neighbors[0], false);
  assert.equal(payload.config.source.holdoutRowIds.length, payload.result.split.holdout_sample_ids.length);
});

test("artifact validation rejects inconsistent metrics, altered split identities, and restored raw feature values", () => {
  const payload = createModelAutopsyArtifactPayload(config("baseline"), response());
  const badMetric = structuredClone(payload);
  badMetric.result.metrics.accuracy = 0.4;
  assert.equal(validateModelAutopsyArtifactPayload(badMetric), false);
  const badSplit = structuredClone(payload);
  badSplit.result.split.holdout_sample_ids[0] = badSplit.result.split.train_sample_ids[0];
  assert.equal(validateModelAutopsyArtifactPayload(badSplit), false);
  const leaked = structuredClone(payload);
  leaked.result.failures[0].features[0].value = 1.25;
  assert.equal(validateModelAutopsyArtifactPayload(leaked), false);
  const reorderedCase = structuredClone(payload);
  [reorderedCase.result.cases[0], reorderedCase.result.cases[1]] = [reorderedCase.result.cases[1], reorderedCase.result.cases[0]];
  assert.equal(validateModelAutopsyArtifactPayload(reorderedCase), false);
  const changedProbability = structuredClone(payload);
  changedProbability.result.cases[0].probabilities[0].probability = 0.2;
  assert.equal(validateModelAutopsyArtifactPayload(changedProbability), false);
  const changedOutcome = structuredClone(payload);
  changedOutcome.result.cases[0].predicted_class = 1;
  assert.equal(validateModelAutopsyArtifactPayload(changedOutcome), false);
  const extraFollowUpKey = response();
  extraFollowUpKey.failures[0].proposed_test = { id: "depth", description: "Compare depth", parameter: "max_depth", baseline_value: 5, candidate_value: 3, candidate_hyperparameters: { max_depth: 3 }, rationale: "Check tree complexity.", limitations: [], unexpected: "not in the contract" };
  assert.throws(() => createModelAutopsyArtifactPayload(config("baseline"), extraFollowUpKey), /artifact contract/u);
});

test("legacy v1 artifacts without the held-out case ledger remain readable", () => {
  const legacy = createModelAutopsyArtifactPayload(config("baseline"), response());
  delete legacy.result.cases;
  assert.equal(validateModelAutopsyArtifactPayload(legacy), true);
});

test("uploaded artifacts preserve ordered source-row linkage without storing the source values", () => {
  const uploadedSource = {
    ...structuredClone(source),
    kind: "uploaded-csv",
    fingerprint: "b".repeat(64),
    label: "uploaded-csv",
    holdoutRowIds: Array.from({ length: 10 }, (_, index) => `source-row-${index + 30}`),
  };
  const payload = createModelAutopsyArtifactPayload(config("baseline", null, { source: uploadedSource }), response({ uploaded: true }));
  assert.equal(validateModelAutopsyArtifactPayload(payload), true);
  assert.equal(payload.result.failures[0].source_row_id, "source-row-34");
  const changedRow = structuredClone(payload);
  changedRow.result.failures[0].source_row_id = "source-row-35";
  assert.equal(validateModelAutopsyArtifactPayload(changedRow), false);
});

test("uploaded Pyodide source identity binds the complete ordered holdout to its CSV digest", () => {
  const sourceSha256 = "d".repeat(64);
  const sourceRows = Array.from({ length: 10 }, (_, index) => `${sourceSha256}:${index + 30}`);
  const uploadedSource = {
    ...structuredClone(source),
    kind: "uploaded-csv",
    fingerprint: "b".repeat(64),
    label: "uploaded-csv",
    holdoutRowIds: sourceRows,
  };
  const measured = response({ uploaded: true });
  measured.failures[0].source_row_id = sourceRows[4];
  measured.local_source_identity = {
    kind: "uploaded-csv",
    source_sha256: sourceSha256,
    row_count: 40,
    holdout_source_row_ids: [...sourceRows],
  };
  const payload = createModelAutopsyArtifactPayload(config("baseline", null, { source: uploadedSource }), measured);
  assert.equal(validateModelAutopsyArtifactPayload(payload), true);
  assert.deepEqual(payload.result.local_source_identity.holdout_source_row_ids, sourceRows);

  const reordered = structuredClone(payload);
  reordered.result.local_source_identity.holdout_source_row_ids.reverse();
  assert.equal(validateModelAutopsyArtifactPayload(reordered), false);
  const wrongDigest = structuredClone(payload);
  wrongDigest.result.local_source_identity.source_sha256 = "e".repeat(64);
  assert.equal(validateModelAutopsyArtifactPayload(wrongDigest), false);
  const foreignSource = createModelAutopsyArtifactPayload(config("baseline"), response());
  foreignSource.result.local_source_identity = structuredClone(measured.local_source_identity);
  assert.equal(validateModelAutopsyArtifactPayload(foreignSource), false);

  const uppercaseSourceRows = sourceRows.map((rowId) => `${sourceSha256.toUpperCase()}:${rowId.split(":")[1]}`);
  const uppercaseSource = { ...uploadedSource, holdoutRowIds: uppercaseSourceRows };
  const uppercaseResult = response({ uploaded: true });
  uppercaseResult.failures[0].source_row_id = uppercaseSourceRows[4];
  uppercaseResult.local_source_identity = {
    ...structuredClone(measured.local_source_identity),
    holdout_source_row_ids: uppercaseSourceRows,
  };
  const uppercasePayload = createModelAutopsyArtifactPayload(config("baseline", null, { source: uppercaseSource }), uppercaseResult);
  assert.equal(validateModelAutopsyArtifactPayload(uppercasePayload), true);
});

test("comparison requires exact ordered source/split identity and explicit candidate linkage", () => {
  const baseline = envelope("autopsy-baseline", createModelAutopsyArtifactPayload(config("baseline"), response()));
  const candidatePayload = createModelAutopsyArtifactPayload(config("candidate", "autopsy-baseline"), response({ candidate: true }));
  const candidate = envelope("autopsy-candidate", candidatePayload);
  const comparison = compareModelAutopsyArtifacts(baseline, candidate);
  assert.equal(comparison.compatible, true);
  assert.equal(comparison.metrics[0].name, "Accuracy");
  assert.equal(comparison.metrics[2].name, "Misclassified holdout rows");
  assert.match(comparison.reason, /not independently recomputed/u);

  const wrongParent = envelope("autopsy-other", createModelAutopsyArtifactPayload(config("candidate", "other-baseline"), response({ candidate: true })));
  assert.equal(compareModelAutopsyArtifacts(baseline, wrongParent).compatible, false);
  const changedTrainOrder = response({ candidate: true });
  changedTrainOrder.split.train_sample_ids.reverse();
  const wrongTrainOrder = envelope("autopsy-train-order", createModelAutopsyArtifactPayload(config("candidate", "autopsy-baseline"), changedTrainOrder));
  assert.equal(compareModelAutopsyArtifacts(baseline, wrongTrainOrder).compatible, false);
  const changedSource = config("candidate", "autopsy-baseline");
  changedSource.source.holdoutRowIds.reverse();
  const wrongSplit = envelope("autopsy-split", createModelAutopsyArtifactPayload(changedSource, response({ candidate: true, reverseHoldout: true })));
  assert.equal(compareModelAutopsyArtifacts(baseline, wrongSplit).compatible, false);
});
