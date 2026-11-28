import assert from "node:assert/strict";
import test from "node:test";
import {
  AGENT_EVALUATION_CASES,
  AGENT_EVALUATION_LIMITS,
  AGENT_EVALUATION_SUITE_VERSION,
  runAgentEvaluationSuite,
  scoreAgentEvaluationCase,
} from "./evaluation.ts";
import { runAgentWorkflow } from "./workflow.ts";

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
