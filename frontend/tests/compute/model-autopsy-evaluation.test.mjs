import assert from "node:assert/strict";
import test from "node:test";
import {
  createModelAutopsyArtifactPayload,
  MODEL_AUTOPSY_ARTIFACT_VERSION,
  modelAutopsyEvaluatorId,
} from "../../src/lib/compute/model-autopsy-artifact.ts";
import {
  adaptModelAutopsyEvaluation,
  compareModelAutopsyEvaluations,
} from "../../src/lib/compute/model-autopsy-evaluation.ts";

const runtime = {
  engine: "Pyodide Web Worker", pyodide_version: "0.27.7", python_version: "3.12", numpy_version: "2.2",
  scikit_learn_version: "1.6", scikit_image_version: null, seed: 42, ml_core_sha256: "c".repeat(64),
};

function fixture({ candidate = false, fingerprint = "a".repeat(64), includeCases = true } = {}) {
  const outcomes = candidate
    ? [[0, 0], [0, 0], [0, 0], [0, 0], [0, 0], [1, 1], [1, 1], [1, 1], [1, 1], [1, 0]]
    : [[0, 0], [0, 0], [0, 0], [0, 0], [0, 1], [1, 1], [1, 1], [1, 1], [1, 1], [1, 1]];
  const holdoutIds = Array.from({ length: 10 }, (_, index) => index + 30);
  const matrix = candidate ? [[5, 0], [1, 4]] : [[4, 1], [0, 5]];
  const perClass = matrix.map((row, index) => {
    const support = row.reduce((sum, count) => sum + count, 0);
    const predicted = matrix.reduce((sum, values) => sum + values[index], 0);
    const precision = predicted ? matrix[index][index] / predicted : 0;
    const recall = support ? matrix[index][index] / support : 0;
    return { class_label: index, precision, recall, f1: precision + recall ? 2 * precision * recall / (precision + recall) : 0, support };
  });
  const diagonal = matrix[0][0] + matrix[1][1];
  const result = {
    schema_version: 1,
    provenance: { engine: "Pyodide Web Worker", model_class: "LogisticRegression", python_version: "3.12", numpy_version: "2.2", scikit_learn_version: "1.6", computed_at: "2026-12-09T00:00:00.000Z" },
    config: { algorithm: "logistic-regression", dataset_name: "moons", hyperparameters: { C: 1 }, effective_hyperparameters: { C: 1 }, noise: 0.2, n_samples: 40, requested_n_samples: 40, test_fraction: 0.25, random_state: 42 },
    split: { strategy: "stratified random holdout", train_size: 30, test_size: 10, test_fraction: 0.25, random_state: 42, note: "Training rows are separate from the untouched holdout.", train_sample_ids: Array.from({ length: 30 }, (_, index) => index), holdout_sample_ids: holdoutIds },
    feature_names: ["Feature 1", "Feature 2"],
    metrics: { accuracy: diagonal / 10, balanced_accuracy: (perClass[0].recall + perClass[1].recall) / 2, errors: 10 - diagonal, total: 10, per_class: perClass, confusion_matrix: matrix },
    cases: outcomes.map(([expected_class, predicted_class], index) => ({ sample_id: holdoutIds[index], expected_class, predicted_class, probabilities: [{ class_label: 0, probability: predicted_class === 0 ? 0.7 : 0.3 }, { class_label: 1, probability: predicted_class === 1 ? 0.7 : 0.3 }] })),
    failures: [{
      sample_id: candidate ? 39 : 34,
      features: [{ name: "Feature 1", value: 1, train_min: -1, train_max: 1, inside_train_range: true }, { name: "Feature 2", value: 0.5, train_min: -1, train_max: 1, inside_train_range: true }],
      expected_class: candidate ? 1 : 0, predicted_class: candidate ? 0 : 1,
      predicted_probability: 0.7, true_class_probability: 0.3, margin: 0.4,
      probabilities: candidate ? [{ class_label: 0, probability: 0.7 }, { class_label: 1, probability: 0.3 }] : [{ class_label: 0, probability: 0.3 }, { class_label: 1, probability: 0.7 }],
      neighbors: [{ sample_id: 2, label: 0, distance: 0.4, features: [{ name: "Feature 1", value: -0.2 }, { name: "Feature 2", value: 0.1 }] }],
      neighbor_distance_space: "Euclidean distance in feature space", evidence: [], observations: [], hypotheses: [], proposed_test: null, proposed_test_unavailable_reason: "No bounded test is available.",
    }],
    failure_count: 10 - diagonal, returned_failure_count: 1, truncated: 10 - diagonal > 1, limitations: ["One holdout split."],
  };
  const config = {
    artifactVersion: MODEL_AUTOPSY_ARTIFACT_VERSION,
    evaluatorId: modelAutopsyEvaluatorId(runtime),
    source: { kind: "builtin", fingerprint, label: "moons", rowCount: 40, featureNames: ["Feature 1", "Feature 2"], classNames: ["Class 0", "Class 1"], holdoutRowIds: holdoutIds.map(String) },
    role: candidate ? "candidate" : "baseline",
    parentRunId: candidate ? "autopsy-baseline" : null,
  };
  const payload = createModelAutopsyArtifactPayload(config, result);
  if (!includeCases) delete payload.result.cases;
  return payload;
}

function reference(payload, runId, { provenance = runtime, trainIds, testFraction = 0.25, randomState = 42, datasetName } = {}) {
  const result = structuredClone(payload.result);
  if (trainIds) result.split.train_sample_ids = trainIds;
  result.config.test_fraction = testFraction;
  result.split.test_fraction = testFraction;
  result.config.random_state = randomState;
  result.split.random_state = randomState;
  const config = structuredClone(payload.config);
  if (datasetName) {
    result.config.dataset_name = datasetName;
    config.source.label = datasetName;
  }
  const envelopeProvenance = {
    engine: "Pyodide Web Worker", pyodide_version: provenance.pyodide_version, python_version: provenance.python_version,
    numpy_version: provenance.numpy_version, scikit_learn_version: provenance.scikit_learn_version,
    scikit_image_version: null, seed: result.config.random_state, ml_core_sha256: provenance.ml_core_sha256,
  };
  return {
    envelope: {
      schema_version: 1, artifact_type: "confluence.experiment-run", run_id: runId, module_id: "model-autopsy",
      execution_mode: "live-local", created_at: "2026-12-09T00:00:00.000Z", engine_id: "PyodideEngine",
      provenance: envelopeProvenance, config_field: "config", config_sha256: "0".repeat(64), payload_format: "application/json",
      payload_bytes: 2, payload_sha256: "0".repeat(64), payload: { config, result },
    },
  };
}

test("Autopsy case ledger adapts with source fingerprint, ordered holdout IDs, and mapped class labels", () => {
  const payload = fixture();
  const adapted = adaptModelAutopsyEvaluation(payload, "autopsy-baseline");
  assert.equal(adapted.available, true);
  assert.equal(adapted.suite.suite_id, `model-autopsy:${payload.config.source.fingerprint}`);
  assert.deepEqual(adapted.suite.cases.map(({ case_id }) => case_id), payload.config.source.holdoutRowIds);
  assert.equal(adapted.suite.cases[0].expected, "Class 0");
  assert.equal(adapted.run.cases[4].actual, "Class 1");
  assert.equal(adapted.run.run_id, "autopsy-baseline");
  assert.equal(adapted.summary.metrics.accuracy.value, 0.9);
  assert.equal(JSON.stringify(adapted).includes('"features"'), false, "saved evaluation must not restore raw feature values");
});

test("legacy artifacts without a case ledger retain an explicit incompatible reason", () => {
  const legacy = fixture({ includeCases: false });
  const result = adaptModelAutopsyEvaluation(legacy, "autopsy-baseline");
  assert.equal(result.available, false);
  assert.match(result.reason, /no complete ordered holdout case ledger/u);
  const comparison = compareModelAutopsyEvaluations(
    reference(legacy, "autopsy-baseline"),
    reference(fixture({ candidate: true }), "autopsy-candidate"),
  );
  assert.equal(comparison.compatible, false);
  assert.match(comparison.reason, /Baseline evaluation unavailable/u);
});

test("Autopsy evaluation comparison rejects a different source fingerprint and otherwise returns shared metrics", () => {
  const baseline = reference(fixture(), "autopsy-baseline");
  const candidate = reference(fixture({ candidate: true }), "autopsy-candidate");
  const comparison = compareModelAutopsyEvaluations(baseline, candidate);
  const baselineEvaluation = adaptModelAutopsyEvaluation(baseline.envelope.payload, baseline.envelope.run_id);
  const candidateEvaluation = adaptModelAutopsyEvaluation(candidate.envelope.payload, candidate.envelope.run_id);
  assert.equal(baselineEvaluation.available, true);
  assert.equal(candidateEvaluation.available, true);
  assert.deepEqual(baselineEvaluation.suite, candidateEvaluation.suite);
  assert.equal(comparison.compatible, true, comparison.reason ?? "expected compatible Autopsy evaluations");
  assert.equal(comparison.metrics.find(({ name }) => name === "accuracy")?.baseline, 0.9);
  assert.equal(comparison.metrics.find(({ name }) => name === "accuracy")?.candidate, 0.9);

  const otherSource = reference(fixture({ candidate: true, fingerprint: "b".repeat(64) }), "other-source-candidate");
  const incompatible = compareModelAutopsyEvaluations(baseline, otherSource);
  assert.equal(incompatible.compatible, false);
  assert.match(incompatible.reason, /exact same source fingerprint/u);
});

test("Autopsy comparison requires baseline/candidate roles and explicit parent linkage", () => {
  const baseline = reference(fixture(), "autopsy-baseline");
  const validCandidate = fixture({ candidate: true });

  const unlinked = structuredClone(validCandidate);
  unlinked.config.parentRunId = "another-baseline";
  const unlinkedResult = compareModelAutopsyEvaluations(baseline, reference(unlinked, "autopsy-candidate"));
  assert.equal(unlinkedResult.compatible, false);
  assert.match(unlinkedResult.reason, /not explicitly linked/u);

  const sameRoleResult = compareModelAutopsyEvaluations(baseline, reference(fixture(), "autopsy-another-baseline"));
  assert.equal(sameRoleResult.compatible, false);
  assert.match(sameRoleResult.reason, /requires a baseline artifact followed by a candidate/u);

  const candidateFirst = compareModelAutopsyEvaluations(
    reference(validCandidate, "autopsy-baseline"),
    reference(fixture(), "autopsy-candidate"),
  );
  assert.equal(candidateFirst.compatible, false);
  assert.match(candidateFirst.reason, /requires a baseline artifact followed by a candidate/u);
});

test("Autopsy comparison rejects different prediction runtime evaluator or artifact versions", () => {
  const baseline = reference(fixture(), "autopsy-baseline");

  const differentEvaluator = fixture({ candidate: true });
  const otherRuntime = { ...runtime, ml_core_sha256: "d".repeat(64) };
  differentEvaluator.config.evaluatorId = modelAutopsyEvaluatorId(otherRuntime);
  const evaluatorResult = compareModelAutopsyEvaluations(baseline, reference(differentEvaluator, "autopsy-candidate", { provenance: otherRuntime }));
  assert.equal(evaluatorResult.compatible, false);
  assert.match(evaluatorResult.reason, /different prediction evaluator runtimes/u);

  const differentArtifact = fixture({ candidate: true });
  differentArtifact.config.artifactVersion = "model-autopsy-v2";
  const artifactResult = compareModelAutopsyEvaluations(baseline, reference(differentArtifact, "autopsy-candidate"));
  assert.equal(artifactResult.compatible, false);
  assert.match(artifactResult.reason, /valid Model Autopsy envelopes/u);
});

test("Autopsy evaluation comparison rejects envelope provenance that disagrees with the evaluator ID", () => {
  const baseline = reference(fixture(), "autopsy-baseline");
  const candidate = reference(fixture({ candidate: true }), "autopsy-candidate");
  candidate.envelope.provenance.ml_core_sha256 = "d".repeat(64);
  const result = compareModelAutopsyEvaluations(baseline, candidate);
  assert.equal(result.compatible, false);
  assert.match(result.reason, /envelopes whose evaluator IDs match/u);
});

test("Autopsy evaluation comparison rejects changed training partition and split configuration", () => {
  const baseline = reference(fixture(), "autopsy-baseline");
  for (const candidate of [
    reference(fixture({ candidate: true }), "autopsy-candidate", { trainIds: Array.from({ length: 30 }, (_, index) => 29 - index) }),
    reference(fixture({ candidate: true }), "autopsy-candidate", { testFraction: 0.249 }),
    reference(fixture({ candidate: true }), "autopsy-candidate", { randomState: 9 }),
    reference(fixture({ candidate: true }), "autopsy-candidate", { datasetName: "other-source" }),
  ]) {
    const result = compareModelAutopsyEvaluations(baseline, candidate);
    assert.equal(result.compatible, false);
    assert.match(result.reason, /exact same source fingerprint, ordered train\/holdout split/u);
  }
});
