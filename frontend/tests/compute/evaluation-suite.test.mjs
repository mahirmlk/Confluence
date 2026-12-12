import assert from "node:assert/strict";
import test from "node:test";
import {
  CLASSIFICATION_EVALUATOR_VERSION,
  createEvaluationRun,
  createEvaluationSuite,
  compareEvaluationRuns,
  deriveEvaluationSummary,
  evaluateRegressionGate,
} from "../../src/lib/compute/evaluation-suite.ts";

function makeSuite(overrides = {}) {
  return createEvaluationSuite({
    schema_version: 1,
    suite_id: "fixture-classifier",
    suite_version: 1,
    task: "classification",
    evaluator_version: CLASSIFICATION_EVALUATOR_VERSION,
    dataset_version: "fixture-data-v1",
    class_labels: ["cat", "dog"],
    metrics: ["accuracy", "macro_precision", "macro_recall", "macro_f1"],
    cases: [
      { case_id: "row-01", expected: "cat" },
      { case_id: "row-02", expected: "dog" },
      { case_id: "row-03", expected: "cat" },
      { case_id: "row-04", expected: "dog" },
    ],
    ...overrides,
  });
}

function makeRun(suite, runId, outcomes) {
  return createEvaluationRun(suite, {
    suite_id: suite.suite_id,
    suite_version: suite.suite_version,
    evaluator_version: suite.evaluator_version,
    run_id: runId,
    cases: suite.cases.map((item, index) => ({ case_id: item.case_id, ...outcomes[index] })),
  });
}

const perfect = [
  { status: "evaluated", actual: "cat" },
  { status: "evaluated", actual: "dog" },
  { status: "evaluated", actual: "cat" },
  { status: "evaluated", actual: "dog" },
];

test("suite and run are copied, immutable, bounded, and preserve exact ordered case IDs", () => {
  const source = {
    schema_version: 1, suite_id: "s", suite_version: 1, task: "classification",
    evaluator_version: CLASSIFICATION_EVALUATOR_VERSION, dataset_version: "d1", class_labels: ["a", "b"],
    metrics: ["accuracy"], cases: [{ case_id: "first", expected: "a" }, { case_id: "second", expected: "b" }],
  };
  const suite = createEvaluationSuite(source);
  source.cases.reverse();
  assert.deepEqual(suite.cases.map(({ case_id }) => case_id), ["first", "second"]);
  assert.equal(Object.isFrozen(suite), true);
  assert.equal(Object.isFrozen(suite.cases[0]), true);
  const run = makeRun(suite, "run-1", [
    { status: "evaluated", actual: "a" },
    { status: "unevaluated", reason: "not run" },
  ]);
  assert.equal(Object.isFrozen(run.cases), true);
  assert.equal(run.cases[1].status, "unevaluated");
  assert.throws(() => createEvaluationRun(suite, {
    suite_id: suite.suite_id, suite_version: suite.suite_version, evaluator_version: suite.evaluator_version,
    run_id: "wrong-order", cases: [...run.cases].reverse(),
  }), /ordered case IDs/u);
  assert.throws(() => createEvaluationSuite({ ...source, cases: [{ case_id: "duplicate", expected: "a" }, { case_id: "duplicate", expected: "b" }] }), /unique/u);
  assert.throws(() => createEvaluationSuite({ ...source, suite_version: 0 }), /schema/u);
});

test("aggregation uses only measured outcomes and retains every non-evaluated status", () => {
  const suite = makeSuite();
  const run = makeRun(suite, "partial", [
    { status: "evaluated", actual: "cat" },
    { status: "failed", reason: "worker error" },
    { status: "skipped", reason: "excluded by user" },
    { status: "unsupported", reason: "output not classifiable" },
  ]);
  const summary = deriveEvaluationSummary(suite, run);
  assert.equal(summary.status, "partial");
  assert.equal(summary.coverage, 0.25);
  assert.deepEqual([summary.failed_cases, summary.skipped_cases, summary.unsupported_cases, summary.unevaluated_cases], [1, 1, 1, 0]);
  assert.equal(summary.metrics.accuracy.value, 1);
  assert.equal(summary.metrics.macro_recall.value, null);
  assert.match(summary.metrics.macro_recall.unavailable_reason, /every suite class/u);
  assert.deepEqual(summary.confusion_matrix, [[1, 0], [0, 0]]);

  const noOutcomes = makeRun(suite, "none", [
    { status: "failed", reason: "failure" }, { status: "skipped", reason: "skipped" },
    { status: "unsupported", reason: "unsupported" }, { status: "unevaluated", reason: "not evaluated" },
  ]);
  const empty = deriveEvaluationSummary(suite, noOutcomes);
  assert.equal(empty.status, "insufficient-data");
  assert.equal(empty.coverage, 0);
  assert.equal(empty.metrics.accuracy.value, null);
  assert.equal(empty.confusion_matrix, null);
});

test("classification macro metrics use explicit zero-division convention", () => {
  const suite = makeSuite();
  const run = makeRun(suite, "one-class-predictions", [
    { status: "evaluated", actual: "cat" },
    { status: "evaluated", actual: "cat" },
    { status: "evaluated", actual: "cat" },
    { status: "evaluated", actual: "cat" },
  ]);
  const summary = deriveEvaluationSummary(suite, run);
  assert.equal(summary.metrics.accuracy.value, 0.5);
  assert.equal(summary.metrics.macro_precision.value, 0.25);
  assert.equal(summary.metrics.macro_recall.value, 0.5);
  assert.equal(summary.metrics.macro_f1.value, 1 / 3);
});

test("comparison requires the same versioned suite and exact ordered IDs", () => {
  const suite = makeSuite();
  const before = makeRun(suite, "before", perfect);
  const after = makeRun(suite, "after", perfect);
  const same = compareEvaluationRuns(suite, before, suite, after);
  assert.equal(same.compatible, true);
  assert.equal(same.comparable, true);
  assert.equal(same.baseline_coverage, 1);
  assert.equal(same.paired_measured_cases, 4);
  assert.ok(same.metrics.every(({ delta }) => delta === 0));

  const differentVersion = makeSuite({ suite_version: 2 });
  const next = makeRun(differentVersion, "next", perfect);
  assert.equal(compareEvaluationRuns(suite, before, differentVersion, next).compatible, false);

  const reordered = makeSuite({ cases: [...suite.cases].reverse() });
  const reversedRun = makeRun(reordered, "reordered", [...perfect].reverse());
  assert.equal(compareEvaluationRuns(suite, before, reordered, reversedRun).compatible, false);
});

test("same suite comparisons suppress deltas for unpaired measured case IDs", () => {
  const suite = makeSuite();
  const baseline = makeRun(suite, "baseline-partial", [
    { status: "evaluated", actual: "cat" },
    { status: "evaluated", actual: "dog" },
    { status: "skipped", reason: "not measured" },
    { status: "failed", reason: "worker error" },
  ]);
  const candidate = makeRun(suite, "candidate-partial", [
    { status: "skipped", reason: "not measured" },
    { status: "evaluated", actual: "dog" },
    { status: "evaluated", actual: "dog" },
    { status: "failed", reason: "worker error" },
  ]);

  const comparison = compareEvaluationRuns(suite, baseline, suite, candidate);
  assert.equal(comparison.compatible, true, "the immutable suite contract remains compatible");
  assert.equal(comparison.comparable, false, "different measured rows cannot support a paired delta");
  assert.equal(comparison.baseline_coverage, 0.5);
  assert.equal(comparison.candidate_coverage, 0.5);
  assert.equal(comparison.baseline_measured_cases, 2);
  assert.equal(comparison.candidate_measured_cases, 2);
  assert.equal(comparison.paired_measured_cases, 1);
  assert.match(comparison.reason, /measured different case IDs/u);
  const accuracy = comparison.metrics.find(({ name }) => name === "accuracy");
  assert.equal(accuracy.baseline, 1);
  assert.equal(accuracy.candidate, 0.5);
  assert.equal(accuracy.delta, null, "unpaired aggregate accuracy must not be presented as a change");
  assert.ok(comparison.metrics.every(({ delta }) => delta === null));
});

test("same partial measured rows remain comparable even when suite coverage is incomplete", () => {
  const suite = makeSuite();
  const baseline = makeRun(suite, "baseline-partial", [
    { status: "evaluated", actual: "cat" },
    { status: "skipped", reason: "not measured" },
    { status: "evaluated", actual: "cat" },
    { status: "failed", reason: "worker error" },
  ]);
  const candidate = makeRun(suite, "candidate-partial", [
    { status: "evaluated", actual: "cat" },
    { status: "failed", reason: "worker error" },
    { status: "evaluated", actual: "dog" },
    { status: "skipped", reason: "not measured" },
  ]);

  const comparison = compareEvaluationRuns(suite, baseline, suite, candidate);
  assert.equal(comparison.compatible, true);
  assert.equal(comparison.comparable, true);
  assert.equal(comparison.baseline_coverage, 0.5);
  assert.equal(comparison.candidate_coverage, 0.5);
  assert.equal(comparison.paired_measured_cases, 2);
  assert.equal(comparison.reason, null);
  assert.equal(comparison.metrics.find(({ name }) => name === "accuracy")?.delta, -0.5);
});

test("regression gates fail only measured regressions and return insufficient-data for weak coverage", () => {
  const suite = makeSuite();
  const baseline = makeRun(suite, "baseline", perfect);
  const worse = makeRun(suite, "worse", [
    { status: "evaluated", actual: "cat" },
    { status: "evaluated", actual: "cat" },
    { status: "evaluated", actual: "cat" },
    { status: "evaluated", actual: "dog" },
  ]);
  const rule = { metric: "accuracy", direction: "higher-is-better", maximum_regression: 0.1, minimum_coverage: 0.75 };
  assert.equal(evaluateRegressionGate(suite, baseline, baseline, rule).status, "pass");
  const failed = evaluateRegressionGate(suite, baseline, worse, rule);
  assert.equal(failed.status, "fail");
  assert.equal(failed.delta, -0.25);
  assert.equal(failed.regression, 0.25);

  const sparse = makeRun(suite, "sparse", [
    { status: "evaluated", actual: "cat" }, { status: "failed", reason: "error" },
    { status: "skipped", reason: "skipped" }, { status: "unevaluated", reason: "pending" },
  ]);
  const insufficient = evaluateRegressionGate(suite, baseline, sparse, rule);
  assert.equal(insufficient.status, "insufficient-data");
  assert.equal(insufficient.delta, null);
  assert.match(insufficient.reason, /minimum measured-case coverage/u);

  const baselinePartial = makeRun(suite, "baseline-partial", [
    { status: "evaluated", actual: "cat" }, { status: "evaluated", actual: "dog" },
    { status: "evaluated", actual: "cat" }, { status: "skipped", reason: "not measured" },
  ]);
  const candidateDifferentRows = makeRun(suite, "candidate-different-rows", [
    { status: "evaluated", actual: "cat" }, { status: "evaluated", actual: "dog" },
    { status: "skipped", reason: "not measured" }, { status: "evaluated", actual: "dog" },
  ]);
  const unpaired = evaluateRegressionGate(suite, baselinePartial, candidateDifferentRows, { ...rule, minimum_coverage: 0.75 });
  assert.equal(unpaired.status, "insufficient-data");
  assert.equal(unpaired.delta, null);
  assert.match(unpaired.reason, /same case IDs/u);

  assert.throws(() => evaluateRegressionGate(suite, baseline, worse, { ...rule, maximum_regression: -1 }), /schema/u);
});
