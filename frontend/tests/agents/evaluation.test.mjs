import assert from "node:assert/strict";
import test from "node:test";
import {
  AGENT_EVALUATION_CASES,
  AGENT_EVALUATION_LIMITS,
  AGENT_EVALUATION_SUITE_VERSION,
  evaluateAgentRegressionGate,
  runAgentEvaluationSuite,
  scoreAgentEvaluationCase,
} from "@confluence/agent-core/evaluation";
import { runAgentWorkflow } from "@confluence/agent-core/workflow";

test("the fixed suite executes every authored case and reports exact evidence and trace rates", async () => {
  const result = await runAgentEvaluationSuite({ runWorkflow: runAgentWorkflow });
  assert.equal(result.suiteVersion, AGENT_EVALUATION_SUITE_VERSION);
  assert.equal(result.provenance, "deterministic-local-fixed-suite");
  assert.equal(result.cases.length, 4);
  assert.equal(result.summary.totalCases, AGENT_EVALUATION_CASES.length);
  assert.equal(result.summary.completedCases, 4);
  assert.equal(result.summary.skippedCases, 0);
  assert.equal(result.summary.coverage, 1);
  assert.equal(result.summary.taskExactMatchRate, 1);
  assert.equal(result.summary.traceConformanceRate, 1);
  assert.equal(result.summary.toolSelectionRate, 1);
  assert.equal(result.summary.meanSteps, 4);
  assert.equal(result.summary.meanTraceDepth, 3);
  assert.ok(result.summary.meanDurationMs !== null && result.summary.meanDurationMs >= 0);
  assert.equal(result.timingNote, "single local run; not a benchmark");
});

test("the negative case expects no evidence and remains a scored case", async () => {
  const result = await runAgentEvaluationSuite({ runWorkflow: runAgentWorkflow });
  const negative = result.cases.find((item) => item.caseId === "no-catalog-match");
  assert.ok(negative);
  assert.equal(negative.expectedEvidenceId, null);
  assert.equal(negative.actualEvidenceId, null);
  assert.equal(negative.checks?.evidenceExactMatch, true);
  assert.equal(negative.status, "passed");
});

test("case scoring marks wrong evidence as failed without changing expected provenance", async () => {
  const evaluationCase = AGENT_EVALUATION_CASES[0];
  const workflow = await runAgentWorkflow(evaluationCase.question);
  const mismatched = scoreAgentEvaluationCase({ ...evaluationCase, expectedEvidenceId: "not-the-answer" }, workflow, ["curated-knowledge-lookup"]);
  assert.equal(mismatched.status, "failed");
  assert.equal(mismatched.checks?.workflowSucceeded, true);
  assert.equal(mismatched.checks?.evidenceExactMatch, false);
  assert.equal(mismatched.checks?.traceSequenceMatches, true);
});

test("deadline skips stay visible and are not treated as zero-score failures", async () => {
  let tick = 0;
  const result = await runAgentEvaluationSuite({ runWorkflow: runAgentWorkflow, maxDurationMs: 1, now: () => tick++ });
  assert.equal(result.cases.length, AGENT_EVALUATION_LIMITS.maxCases);
  assert.ok(result.cases.every((item) => item.status === "skipped" && item.checks === null));
  assert.equal(result.summary.skippedCases, 4);
  assert.equal(result.summary.completedCases, 0);
  assert.equal(result.summary.coverage, 0);
  assert.equal(result.summary.taskExactMatchRate, null);
  assert.equal(result.summary.traceConformanceRate, null);
  assert.equal(result.summary.meanDurationMs, null);
});

test("an already-cancelled suite reports every case as skipped", async () => {
  const controller = new AbortController();
  controller.abort();
  const result = await runAgentEvaluationSuite({ runWorkflow: runAgentWorkflow, signal: controller.signal });
  assert.equal(result.summary.skippedCases, AGENT_EVALUATION_LIMITS.maxCases);
  assert.equal(result.summary.coverage, 0);
  assert.ok(result.cases.every((item) => item.note?.includes("cancelled")));
});

test("suite wall-time budget cannot be raised beyond the reviewed cap", async () => {
  await assert.rejects(() => runAgentEvaluationSuite({ runWorkflow: runAgentWorkflow, maxDurationMs: AGENT_EVALUATION_LIMITS.maxSuiteDurationMs + 1 }), RangeError);
});

test("regression gate passes within explicit coverage and tolerated regression", async () => {
  const baseline = await runAgentEvaluationSuite({ runWorkflow: runAgentWorkflow });
  const candidate = { ...baseline, summary: { ...baseline.summary, taskExactMatchRate: 0.75 } };
  const result = evaluateAgentRegressionGate({
    baseline,
    candidate,
    minimumCoverage: 0.9,
    rules: [{ metric: "taskExactMatchRate", direction: "higher-is-better", maxRegression: 0.25 }],
  });
  assert.equal(result.status, "pass");
  assert.equal(result.metrics[0].delta, -0.25);
  assert.equal(result.metrics[0].regression, 0.25);
});

test("regression gate reports a failure when any configured metric regresses past its allowance", async () => {
  const baseline = await runAgentEvaluationSuite({ runWorkflow: runAgentWorkflow });
  const candidate = { ...baseline, summary: { ...baseline.summary, taskExactMatchRate: 0.5, meanSteps: 5 } };
  const result = evaluateAgentRegressionGate({
    baseline,
    candidate,
    minimumCoverage: 1,
    rules: [
      { metric: "taskExactMatchRate", direction: "higher-is-better", maxRegression: 0.1 },
      { metric: "meanSteps", direction: "lower-is-better", maxRegression: 0.5 },
    ],
  });
  assert.equal(result.status, "fail");
  assert.deepEqual(result.metrics.map((metric) => metric.status), ["fail", "fail"]);
  assert.deepEqual(result.metrics.map((metric) => metric.regression), [0.5, 1]);
});

test("missing metrics and low coverage are insufficient data, never zero-score successes", async () => {
  const baseline = await runAgentEvaluationSuite({ runWorkflow: runAgentWorkflow });
  const candidate = { ...baseline, summary: { ...baseline.summary, coverage: 0.5, taskExactMatchRate: null } };
  const result = evaluateAgentRegressionGate({
    baseline,
    candidate,
    minimumCoverage: 0.75,
    rules: [{ metric: "taskExactMatchRate", direction: "higher-is-better", maxRegression: 1 }],
  });
  assert.equal(result.status, "insufficient-data");
  assert.equal(result.metrics[0].candidate, null);
  assert.equal(result.metrics[0].regression, null);
  assert.equal(result.metrics[0].status, "insufficient-data");
});

test("regression gate labels different suite versions incompatible", async () => {
  const baseline = await runAgentEvaluationSuite({ runWorkflow: runAgentWorkflow });
  const candidate = { ...baseline, suiteVersion: "agent-workflow-fixed-v2" };
  const result = evaluateAgentRegressionGate({
    baseline,
    candidate,
    minimumCoverage: 1,
    rules: [{ metric: "toolSelectionRate", direction: "higher-is-better", maxRegression: 0 }],
  });
  assert.equal(result.status, "incompatible-suite");
  assert.equal(result.suiteVersionMatches, false);
});

test("regression gate validates rule bounds and forbids duplicate metrics", async () => {
  const baseline = await runAgentEvaluationSuite({ runWorkflow: runAgentWorkflow });
  const rule = { metric: "toolSelectionRate", direction: "higher-is-better", maxRegression: 0 };
  assert.throws(() => evaluateAgentRegressionGate({ baseline, candidate: baseline, minimumCoverage: 1.1, rules: [rule] }), RangeError);
  assert.throws(() => evaluateAgentRegressionGate({ baseline, candidate: baseline, minimumCoverage: 1, rules: [rule, rule] }), TypeError);
});
