import test from "node:test";
import assert from "node:assert/strict";
import { createRequire } from "node:module";
import { agentEvaluationCsv } from "../../src/lib/agents/evaluation.ts";

const { parseCsvText } = createRequire(import.meta.url)("../../src/lib/datasets/csv-studio.cjs");

const result = {
  suiteVersion: "agent-workflow-fixed-v1",
  provenance: "deterministic-local-fixed-suite",
  cases: [{
    caseId: "case-1", question: "Will the evidence match?", status: "failed",
    checks: { workflowSucceeded: true, evidenceExactMatch: false, traceSequenceMatches: true, toolSelectionMatches: true },
    expectedEvidenceId: "local-01", actualEvidenceId: "local-02", actualToolCalls: ["curated-knowledge-lookup"],
    stepCount: 4, maxTraceDepth: 1, durationMs: 3.25,
    trace: [{ schemaVersion: 1, spanId: "span-1", parentSpanId: null, name: "lookup_curated_record", spanKind: "TOOL", status: "ok", startedAtMs: 0, durationMs: 1, input: { query: "fixed question" }, output: { evidenceId: "local-02" }, attributes: { sequence: 1 } }],
    note: "Evidence ID differed.",
  }],
  summary: {
    totalCases: 4, completedCases: 1, failedCases: 1, cancelledCases: 0, skippedCases: 3, coverage: 0.25,
    taskExactMatchRate: 0, traceConformanceRate: 1, toolSelectionRate: 1,
    meanSteps: 4, meanTraceDepth: 1, meanDurationMs: 3.25,
  },
  elapsedMs: 4.5,
  timingNote: "single local run; not a benchmark",
};

test("case report preserves actual outcomes, nullable checks and suite metrics", () => {
  const csv = agentEvaluationCsv(result);

  assert.match(csv, /^record_type,suite_version,provenance,timing_note,case_id,question,/u);
  const [header, summary, caseRow] = csv.trimEnd().split("\n");
  const parsed = parseCsvText(csv);
  assert.equal(parsed.columns.length, 29);
  assert.equal(parsed.rows.length, 2);
  assert.equal(parsed.rows[0].length, 29);
  assert.equal(parsed.rows[1].length, 29);
  assert.match(summary, /^summary,agent-workflow-fixed-v1,deterministic-local-fixed-suite,/u);
  assert.ok(caseRow.includes("case-1,Will the evidence match?,failed,local-01,local-02,true,false,true,true,"));
  assert.ok(caseRow.includes('"[{""schemaVersion"":1,""spanId"":""span-1"",""parentSpanId"":null,""name"":""lookup_curated_record""'));
  assert.ok(caseRow.includes('"[""curated-knowledge-lookup""]",4,1,3.25,Evidence ID differed.'));
  assert.match(summary, /0\.25,0,1,1,4\.5$/u);
});

test("unavailable metrics and formula-leading text stay honest and spreadsheet-safe", () => {
  const incomplete = structuredClone(result);
  incomplete.cases[0].question = "=HYPERLINK(\"https://invalid\")";
  incomplete.cases[0].checks = null;
  incomplete.cases[0].durationMs = null;
  incomplete.summary.taskExactMatchRate = null;

  const csv = agentEvaluationCsv(incomplete);
  const caseRow = csv.split("\n").find((row) => row.startsWith("case,"));

  assert.ok(caseRow?.includes('"\'=HYPERLINK(""https://invalid"")"'));
  assert.ok(caseRow?.includes(",unavailable,unavailable,unavailable,unavailable,"));
  assert.ok(csv.includes(",unavailable,1,1,4.5"));
});
