import type { runAgentWorkflow, TraceSpan, WorkflowResult } from "./workflow";

export const AGENT_EVALUATION_SUITE_VERSION = "agent-workflow-fixed-v1";
export const AGENT_EVALUATION_LIMITS = Object.freeze({
  maxCases: 4,
  maxSuiteDurationMs: 3_000,
});

export interface AgentEvaluationCase {
  id: string;
  question: string;
  expectedEvidenceId: string | null;
  expectedSpanNames: readonly string[];
  expectedToolCalls: readonly string[];
}

export const AGENT_EVALUATION_CASES: readonly AgentEvaluationCase[] = Object.freeze([
  {
    id: "trace-observations",
    question: "How do workflow traces work?",
    expectedEvidenceId: "local-01",
    expectedSpanNames: ["normalize_query", "lookup_curated_record", "route_on_evidence", "format_answer"],
    expectedToolCalls: ["curated-knowledge-lookup"],
  },
  {
    id: "permission-boundary",
    question: "Why are tool permissions fixed?",
    expectedEvidenceId: "local-02",
    expectedSpanNames: ["normalize_query", "lookup_curated_record", "route_on_evidence", "format_answer"],
    expectedToolCalls: ["curated-knowledge-lookup"],
  },
  {
    id: "bounded-execution",
    question: "How do bounded workflows stop?",
    expectedEvidenceId: "local-03",
    expectedSpanNames: ["normalize_query", "lookup_curated_record", "route_on_evidence", "format_answer"],
    expectedToolCalls: ["curated-knowledge-lookup"],
  },
  {
    id: "no-catalog-match",
    question: "Explain quasar nebula chronometer.",
    expectedEvidenceId: null,
    expectedSpanNames: ["normalize_query", "lookup_curated_record", "route_on_evidence", "format_answer"],
    expectedToolCalls: ["curated-knowledge-lookup"],
  },
]);

export type CaseRunStatus = "passed" | "failed" | "cancelled" | "skipped";

export interface AgentEvaluationCaseResult {
  caseId: string;
  question: string;
  status: CaseRunStatus;
  checks: {
    workflowSucceeded: boolean;
    evidenceExactMatch: boolean;
    traceSequenceMatches: boolean;
    toolSelectionMatches: boolean;
  } | null;
  expectedEvidenceId: string | null;
  actualEvidenceId: string | null;
  actualToolCalls: string[];
  stepCount: number;
  maxTraceDepth: number;
  durationMs: number | null;
  trace: TraceSpan[];
  note?: string;
}

export interface AgentEvaluationResult {
  suiteVersion: typeof AGENT_EVALUATION_SUITE_VERSION;
  provenance: "deterministic-local-fixed-suite";
  cases: AgentEvaluationCaseResult[];
  summary: {
    totalCases: number;
    completedCases: number;
    failedCases: number;
    cancelledCases: number;
    skippedCases: number;
    coverage: number;
    taskExactMatchRate: number | null;
    traceConformanceRate: number | null;
    toolSelectionRate: number | null;
    meanSteps: number | null;
    meanTraceDepth: number | null;
    meanDurationMs: number | null;
  };
  elapsedMs: number;
  timingNote: "single local run; not a benchmark";
}

/** Serialize recorded suite outcomes without recomputing scores. Null metrics
 * remain explicit `unavailable` cells, and untrusted text is safe to open in
 * spreadsheet software.
 */
export function agentEvaluationCsv(result: AgentEvaluationResult): string {
  const cell = (value: string | number | boolean | null): string => {
    const raw = value === null ? "unavailable" : String(value);
    const safe = /^[\uFEFF\u0000-\u0020]*[=+\-@]/u.test(raw) ? `'${raw}` : raw;
    return /[",\r\n]/u.test(safe) ? `"${safe.replaceAll('"', '""')}"` : safe;
  };
  const header = [
    "record_type", "suite_version", "provenance", "timing_note", "case_id", "question", "status",
    "expected_evidence_id", "actual_evidence_id", "workflow_succeeded", "evidence_exact_match",
    "trace_sequence_matches", "tool_selection_matches", "trace_json", "actual_tool_calls", "step_count", "max_trace_depth",
    "duration_ms", "note", "total_cases", "completed_cases", "failed_cases", "cancelled_cases",
    "skipped_cases", "coverage", "task_exact_match_rate", "trace_conformance_rate", "tool_selection_rate", "elapsed_ms",
  ];
  const summary = result.summary;
  const rows: (string | number | boolean | null)[][] = [[
    "summary", result.suiteVersion, result.provenance, result.timingNote, ...Array(15).fill(""),
    summary.totalCases, summary.completedCases, summary.failedCases, summary.cancelledCases, summary.skippedCases,
    summary.coverage, summary.taskExactMatchRate, summary.traceConformanceRate, summary.toolSelectionRate, result.elapsedMs,
  ]];
  for (const item of result.cases) {
    rows.push([
      "case", result.suiteVersion, result.provenance, result.timingNote, item.caseId, item.question, item.status,
      item.expectedEvidenceId ?? "none", item.actualEvidenceId ?? "none",
      item.checks?.workflowSucceeded ?? null, item.checks?.evidenceExactMatch ?? null,
      item.checks?.traceSequenceMatches ?? null, item.checks?.toolSelectionMatches ?? null,
      JSON.stringify(item.trace), JSON.stringify(item.actualToolCalls), item.stepCount, item.maxTraceDepth, item.durationMs, item.note ?? "",
      ...Array(10).fill(""),
    ]);
  }
  return [header.map(cell).join(","), ...rows.map((row) => row.map(cell).join(",")), ""].join("\n");
}

export type AgentRegressionMetric =
  | "taskExactMatchRate"
  | "traceConformanceRate"
  | "toolSelectionRate"
  | "meanSteps"
  | "meanTraceDepth"
  | "meanDurationMs";

export interface AgentRegressionRule {
  metric: AgentRegressionMetric;
  direction: "higher-is-better" | "lower-is-better";
  /** Maximum tolerated regression in the metric's own units (rates are 0..1). */
  maxRegression: number;
}

export interface AgentRegressionGateResult {
  status: "pass" | "fail" | "insufficient-data" | "incompatible-suite";
  minimumCoverage: number;
  baselineCoverage: number;
  candidateCoverage: number;
  suiteVersionMatches: boolean;
  metrics: Array<{
    metric: AgentRegressionMetric;
    direction: AgentRegressionRule["direction"];
    baseline: number | null;
    candidate: number | null;
    delta: number | null;
    regression: number | null;
    maxRegression: number;
    status: "pass" | "fail" | "insufficient-data";
  }>;
}

function maxParentDepth(trace: readonly TraceSpan[]): number {
  const parentById = new Map(trace.map((span) => [span.spanId, span.parentSpanId]));
  return trace.reduce((maximum, span) => {
    let depth = 0;
    let parent = span.parentSpanId;
    const visited = new Set<string>([span.spanId]);
    while (parent && parentById.has(parent) && !visited.has(parent)) {
      visited.add(parent);
      depth += 1;
      parent = parentById.get(parent) ?? null;
    }
    return Math.max(maximum, depth);
  }, 0);
}

export function scoreAgentEvaluationCase(
  evaluationCase: AgentEvaluationCase,
  workflow: WorkflowResult,
  actualToolCalls: readonly string[],
): AgentEvaluationCaseResult {
  const names = workflow.trace.map((span) => span.name);
  const checks = {
    workflowSucceeded: workflow.status === "succeeded",
    evidenceExactMatch: (workflow.evidence?.id ?? null) === evaluationCase.expectedEvidenceId,
    traceSequenceMatches: names.length === evaluationCase.expectedSpanNames.length
      && names.every((name, index) => name === evaluationCase.expectedSpanNames[index])
      && workflow.trace.every((span) => span.schemaVersion === 1 && span.status === "ok"),
    toolSelectionMatches: actualToolCalls.length === evaluationCase.expectedToolCalls.length
      && actualToolCalls.every((toolId, index) => toolId === evaluationCase.expectedToolCalls[index]),
  };
  const passed = Object.values(checks).every(Boolean);
  return {
    caseId: evaluationCase.id,
    question: evaluationCase.question,
    status: passed ? "passed" : workflow.status === "cancelled" ? "cancelled" : "failed",
    checks,
    expectedEvidenceId: evaluationCase.expectedEvidenceId,
    actualEvidenceId: workflow.evidence?.id ?? null,
    actualToolCalls: [...actualToolCalls],
    stepCount: workflow.trace.length,
    maxTraceDepth: maxParentDepth(workflow.trace),
    durationMs: workflow.durationMs,
    trace: workflow.trace,
    ...(passed ? {} : { note: workflow.status === "succeeded" ? "One or more fixed-suite expectations did not match." : workflow.answer }),
  };
}

function skippedCase(evaluationCase: AgentEvaluationCase, note: string): AgentEvaluationCaseResult {
  return {
    caseId: evaluationCase.id,
    question: evaluationCase.question,
    status: "skipped",
    checks: null,
    expectedEvidenceId: evaluationCase.expectedEvidenceId,
    actualEvidenceId: null,
    actualToolCalls: [],
    stepCount: 0,
    maxTraceDepth: 0,
    durationMs: null,
    trace: [],
    note,
  };
}

function summarize(cases: readonly AgentEvaluationCaseResult[], elapsedMs: number): AgentEvaluationResult {
  const completed = cases.filter((item) => item.checks !== null);
  const rate = (predicate: (item: AgentEvaluationCaseResult) => boolean) => completed.length
    ? completed.filter(predicate).length / completed.length
    : null;
  const mean = (values: number[]) => values.length ? values.reduce((sum, value) => sum + value, 0) / values.length : null;
  return {
    suiteVersion: AGENT_EVALUATION_SUITE_VERSION,
    provenance: "deterministic-local-fixed-suite",
    cases: [...cases],
    summary: {
      totalCases: AGENT_EVALUATION_CASES.length,
      completedCases: completed.length,
      failedCases: cases.filter((item) => item.status === "failed").length,
      cancelledCases: cases.filter((item) => item.status === "cancelled").length,
      skippedCases: cases.filter((item) => item.status === "skipped").length,
      coverage: completed.length / AGENT_EVALUATION_CASES.length,
      taskExactMatchRate: rate((item) => item.checks?.workflowSucceeded === true && item.checks.evidenceExactMatch),
      traceConformanceRate: rate((item) => item.checks?.traceSequenceMatches === true),
      toolSelectionRate: rate((item) => item.checks?.toolSelectionMatches === true),
      meanSteps: mean(completed.map((item) => item.stepCount)),
      meanTraceDepth: mean(completed.map((item) => item.maxTraceDepth)),
      meanDurationMs: mean(completed.flatMap((item) => item.durationMs === null ? [] : [item.durationMs])),
    },
    elapsedMs,
    timingNote: "single local run; not a benchmark",
  };
}

/** Compare two compatible evaluations without turning absent metrics into zero. */
export function evaluateAgentRegressionGate(options: {
  baseline: AgentEvaluationResult;
  candidate: AgentEvaluationResult;
  minimumCoverage: number;
  rules: readonly AgentRegressionRule[];
}): AgentRegressionGateResult {
  const { baseline, candidate, minimumCoverage, rules } = options;
  if (!Number.isFinite(minimumCoverage) || minimumCoverage < 0 || minimumCoverage > 1) {
    throw new RangeError("Minimum coverage must be between 0 and 1.");
  }
  if (!Array.isArray(rules) || rules.length === 0 || rules.length > 6) {
    throw new RangeError("Provide between 1 and 6 regression rules.");
  }
  const configuredRules = rules as readonly AgentRegressionRule[];
  const supportedMetrics = new Set<AgentRegressionMetric>([
    "taskExactMatchRate", "traceConformanceRate", "toolSelectionRate",
    "meanSteps", "meanTraceDepth", "meanDurationMs",
  ]);
  const seen = new Set<AgentRegressionMetric>();
  for (const rule of configuredRules) {
    if (!rule || !supportedMetrics.has(rule.metric) || seen.has(rule.metric)) {
      throw new TypeError("Regression rules must use unique supported metrics.");
    }
    if (rule.direction !== "higher-is-better" && rule.direction !== "lower-is-better") {
      throw new TypeError("Regression rule direction is not supported.");
    }
    if (!Number.isFinite(rule.maxRegression) || rule.maxRegression < 0) {
      throw new RangeError("Maximum regression must be a finite non-negative number.");
    }
    seen.add(rule.metric);
  }

  const suiteVersionMatches = baseline.suiteVersion === candidate.suiteVersion;
  const sufficientCoverage = baseline.summary.coverage >= minimumCoverage
    && candidate.summary.coverage >= minimumCoverage;
  const metrics = configuredRules.map((rule) => {
    const baselineValue = baseline.summary[rule.metric];
    const candidateValue = candidate.summary[rule.metric];
    const validValues = typeof baselineValue === "number" && Number.isFinite(baselineValue)
      && typeof candidateValue === "number" && Number.isFinite(candidateValue);
    const delta = validValues ? candidateValue - baselineValue : null;
    const regression = delta === null ? null : rule.direction === "higher-is-better" ? -delta : delta;
    const status = !suiteVersionMatches || !sufficientCoverage || regression === null
      ? "insufficient-data" as const
      : regression > rule.maxRegression ? "fail" as const : "pass" as const;
    return {
      metric: rule.metric,
      direction: rule.direction,
      baseline: typeof baselineValue === "number" && Number.isFinite(baselineValue) ? baselineValue : null,
      candidate: typeof candidateValue === "number" && Number.isFinite(candidateValue) ? candidateValue : null,
      delta,
      regression,
      maxRegression: rule.maxRegression,
      status,
    };
  });
  const status = !suiteVersionMatches
    ? "incompatible-suite"
    : !sufficientCoverage || metrics.some((metric) => metric.status === "insufficient-data")
      ? "insufficient-data"
      : metrics.some((metric) => metric.status === "fail") ? "fail" : "pass";
  return {
    status,
    minimumCoverage,
    baselineCoverage: baseline.summary.coverage,
    candidateCoverage: candidate.summary.coverage,
    suiteVersionMatches,
    metrics,
  };
}

/** Execute only the versioned authored cases against the actual fixed local workflow. */
export async function runAgentEvaluationSuite(options: {
  runWorkflow: typeof runAgentWorkflow;
  signal?: AbortSignal;
  maxDurationMs?: number;
  now?: () => number;
}): Promise<AgentEvaluationResult> {
  if (typeof options.runWorkflow !== "function") throw new TypeError("A local workflow runner is required.");
  const maxDurationMs = options.maxDurationMs ?? AGENT_EVALUATION_LIMITS.maxSuiteDurationMs;
  if (!Number.isFinite(maxDurationMs) || maxDurationMs <= 0 || maxDurationMs > AGENT_EVALUATION_LIMITS.maxSuiteDurationMs) {
    throw new RangeError(`Suite duration budget must be greater than 0 and at most ${AGENT_EVALUATION_LIMITS.maxSuiteDurationMs} ms.`);
  }
  const now = options.now ?? (() => performance.now());
  const started = now();
  const deadline = started + maxDurationMs;
  const results: AgentEvaluationCaseResult[] = [];

  for (const evaluationCase of AGENT_EVALUATION_CASES.slice(0, AGENT_EVALUATION_LIMITS.maxCases)) {
    if (options.signal?.aborted) {
      results.push(skippedCase(evaluationCase, "Suite cancelled before this case started."));
      continue;
    }
    if (now() >= deadline) {
      results.push(skippedCase(evaluationCase, "Suite wall-time budget reached before this case started."));
      continue;
    }
    const actualToolCalls: string[] = [];
    try {
      const workflow = await options.runWorkflow(evaluationCase.question, {
        signal: options.signal,
        now,
        onToolCall: (toolId) => actualToolCalls.push(toolId),
      });
      results.push(scoreAgentEvaluationCase(evaluationCase, workflow, actualToolCalls));
    } catch (error) {
      // A case that cannot produce a workflow result is visible as failed, never silently omitted.
      results.push({
        caseId: evaluationCase.id,
        question: evaluationCase.question,
        status: options.signal?.aborted ? "cancelled" : "failed",
        checks: null,
        expectedEvidenceId: evaluationCase.expectedEvidenceId,
        actualEvidenceId: null,
        actualToolCalls,
        stepCount: 0,
        maxTraceDepth: 0,
        durationMs: null,
        trace: [],
        note: options.signal?.aborted ? "Case cancelled before a result was produced." : error instanceof Error ? error.message : "Case failed safely.",
      });
      if (options.signal?.aborted) {
        for (const pending of AGENT_EVALUATION_CASES.slice(results.length)) results.push(skippedCase(pending, "Suite cancelled before this case started."));
        break;
      }
    }
  }
  return summarize(results, Math.max(0, now() - started));
}
