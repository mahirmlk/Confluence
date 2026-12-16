"use client";

import { useEffect, useMemo, useRef, useState } from "react";
import katex from "katex";
import "katex/dist/katex.min.css";
import {
  AGENT_EVALUATION_CASES,
  AGENT_EVALUATION_SUITE_VERSION,
  agentEvaluationCsv,
  type AgentEvaluationResult,
} from "@confluence/agent-core/evaluation";
import { getWorkflowDefinition } from "@confluence/agent-core/workflow";
import { SandboxRunCoordinator } from "@confluence/compute-core/sandbox-run-coordinator";
import { ComputeEstimateNote } from "@/components/compute/ComputeEstimateNote";
import type { ComputeEstimate } from "@confluence/compute-core/experiment-engine";
import { createRunArtifactEnvelope } from "@confluence/schemas/run-artifact-envelope";
import { SaveGuestLabArtifactButton } from "@/components/workspace/SaveGuestLabArtifactButton";

const workflowTemplate = getWorkflowDefinition();

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null && !Array.isArray(value);
}

function isRate(value: unknown): value is number | null {
  return value === null || (Number.isFinite(value) && (value as number) >= 0 && (value as number) <= 1);
}

function isMean(value: unknown): value is number | null {
  return value === null || (Number.isFinite(value) && (value as number) >= 0);
}

function isAgentEvaluationResult(value: unknown): value is AgentEvaluationResult {
  if (!isRecord(value) || value.suiteVersion !== AGENT_EVALUATION_SUITE_VERSION
    || value.provenance !== "deterministic-local-fixed-suite"
    || value.timingNote !== "single local run; not a benchmark"
    || !Array.isArray(value.cases) || value.cases.length !== AGENT_EVALUATION_CASES.length
    || !isRecord(value.summary) || !Number.isFinite(value.elapsedMs) || (value.elapsedMs as number) < 0 || (value.elapsedMs as number) > 86_400_000) return false;
  const summary = value.summary;
  if (summary.totalCases !== AGENT_EVALUATION_CASES.length
    || !["completedCases", "failedCases", "cancelledCases", "skippedCases"].every((key) => Number.isInteger(summary[key]) && (summary[key] as number) >= 0 && (summary[key] as number) <= AGENT_EVALUATION_CASES.length)
    || !Number.isFinite(summary.coverage) || (summary.coverage as number) < 0 || (summary.coverage as number) > 1
    || !["taskExactMatchRate", "traceConformanceRate", "toolSelectionRate"].every((key) => isRate(summary[key]))
    || !["meanSteps", "meanTraceDepth", "meanDurationMs"].every((key) => isMean(summary[key]))) return false;
  if (Math.abs((summary.coverage as number) - (summary.completedCases as number) / AGENT_EVALUATION_CASES.length) > Number.EPSILON) return false;
  let completedCases = 0;
  const validCases = value.cases.every((item, index) => {
    if (!isRecord(item)) return false;
    const expected = AGENT_EVALUATION_CASES[index];
    if (!expected) return false;
    if (item.caseId !== expected.id || item.question !== expected.question
      || item.expectedEvidenceId !== expected.expectedEvidenceId
      || !["passed", "failed", "cancelled", "skipped"].includes(String(item.status))
      || !(item.actualEvidenceId === null || ["local-01", "local-02", "local-03"].includes(String(item.actualEvidenceId)))
      || !Array.isArray(item.actualToolCalls) || item.actualToolCalls.length > 8
      || !item.actualToolCalls.every((tool) => typeof tool === "string" && tool.length <= 128)
      || !Number.isInteger(item.stepCount) || (item.stepCount as number) < 0 || (item.stepCount as number) > 8
      || !Number.isInteger(item.maxTraceDepth) || (item.maxTraceDepth as number) < 0 || (item.maxTraceDepth as number) > 4
      || !(item.durationMs === null || (Number.isFinite(item.durationMs) && (item.durationMs as number) >= 0))
      || !Array.isArray(item.trace) || item.trace.length > workflowTemplate.length || item.trace.length !== item.stepCount
      || (item.note !== undefined && (typeof item.note !== "string" || item.note.length > 4096))) return false;
    if (item.checks !== null) {
      const checks = item.checks;
      if (!isRecord(checks) || !["workflowSucceeded", "evidenceExactMatch", "traceSequenceMatches", "toolSelectionMatches"].every((key) => typeof checks[key] === "boolean")) return false;
      completedCases += 1;
    }
    return item.trace.every((span, spanIndex) => {
      if (!isRecord(span) || !isRecord(span.attributes)) return false;
      const expectedSpan = workflowTemplate[spanIndex];
      if (!expectedSpan) return false;
      const expectedKind = expectedSpan.operation === "lookup_curated_record" ? "TOOL"
        : expectedSpan.operation === "route_on_evidence" ? "ROUTER"
          : expectedSpan.operation === "format_answer" ? "OUTPUT" : "CHAIN";
      return span.schemaVersion === 1 && span.spanId === expectedSpan.id
        && span.parentSpanId === expectedSpan.parent && span.name === expectedSpan.operation
        && span.spanKind === expectedKind
        && ["ok", "error", "cancelled"].includes(String(span.status))
        && Number.isFinite(span.startedAtMs) && Number.isFinite(span.durationMs) && (span.durationMs as number) >= 0
        && span.attributes.sequence === spanIndex + 1;
    });
  });
  return validCases && completedCases === summary.completedCases;
}

function downloadJson(filename: string, contents: string) {
  const url = URL.createObjectURL(new Blob([contents], { type: "application/json" }));
  const anchor = document.createElement("a");
  anchor.href = url;
  anchor.download = filename;
  anchor.click();
  globalThis.setTimeout(() => URL.revokeObjectURL(url), 0);
}

function downloadCsv(filename: string, contents: string) {
  const url = URL.createObjectURL(new Blob([contents], { type: "text/csv;charset=utf-8" }));
  const anchor = document.createElement("a");
  anchor.href = url;
  anchor.download = filename;
  anchor.click();
  globalThis.setTimeout(() => URL.revokeObjectURL(url), 0);
}

interface EvaluationArtifactContext {
  runId: string;
  createdAt: string;
  provenance: Record<string, unknown>;
}

const COVERAGE_TEX = "\\mathrm{coverage}=\\frac{\\mathrm{completed\\ cases}}{\\mathrm{total\\ cases}}";
const RATE_TEX = "\\mathrm{rate}=\\frac{\\#\\ \\mathrm{passed\\ checks}}{\\#\\ \\mathrm{completed\\ cases}}";

export function AgentEvaluationLab() {
  const [result, setResult] = useState<AgentEvaluationResult | null>(null);
  const [artifactContext, setArtifactContext] = useState<EvaluationArtifactContext | null>(null);
  const [running, setRunning] = useState(false);
  const [message, setMessage] = useState("");
  const [computeEstimate, setComputeEstimate] = useState<ComputeEstimate | null>(null);
  const [prediction, setPrediction] = useState<"full" | "partial" | "low" | null>(null);
  const [predictionChecked, setPredictionChecked] = useState(false);
  const [activeStatus, setActiveStatus] = useState<"passed" | "failed" | null>(null);
  const equationHtml = useMemo(() => ({
    coverage: katex.renderToString(COVERAGE_TEX, { throwOnError: false }),
    rate: katex.renderToString(RATE_TEX, { throwOnError: false }),
  }), []);
  const actualCoverageBand: "full" | "partial" | "low" | null = !result ? null
    : result.summary.coverage >= 1 ? "full" : result.summary.coverage >= 0.5 ? "partial" : "low";
  const exportPython = () => {
    if (!result) return;
    const lines = [
      "# Recompute suite coverage and check rates from the displayed cases in plain Python.",
      `cases = [${result.cases.map((item) => `{"id": "${item.caseId}", "status": "${item.status}", "checks": ${item.checks ? `[${item.checks.workflowSucceeded ? 1 : 0}, ${item.checks.evidenceExactMatch ? 1 : 0}, ${item.checks.traceSequenceMatches ? 1 : 0}, ${item.checks.toolSelectionMatches ? 1 : 0}]` : "None"}}`).join(", ")}]`,
      "completed = [c for c in cases if c['checks'] is not None]",
      "coverage = len(completed) / len(cases)",
      `print(f"coverage recomputed={coverage:.4f} lesson computed: {result.summary.coverage.toFixed(4)}")`,
      "names = ['workflow', 'exact-match', 'trace', 'tool']",
      "for j, name in enumerate(names):",
      "    rate = sum(c['checks'][j] for c in completed) / len(completed) if completed else None",
      "    print(f\"{name} rate recomputed={rate}\")",
      `print(f"lesson rates: exact={result.summary.taskExactMatchRate} conformance={result.summary.traceConformanceRate} tool={result.summary.toolSelectionRate}")`,
      "",
    ];
    const url = URL.createObjectURL(new Blob([lines.join("\n")], { type: "text/x-python;charset=utf-8" }));
    const anchor = document.createElement("a");
    anchor.href = url;
    anchor.download = "agent-evaluation-recompute.py";
    anchor.click();
    window.setTimeout(() => URL.revokeObjectURL(url), 0);
  };
  const coordinatorRef = useRef<SandboxRunCoordinator | null>(null);
  const activeRunIdRef = useRef<string | null>(null);
  const requestRef = useRef(0);

  const getCoordinator = () => coordinatorRef.current ?? (coordinatorRef.current = new SandboxRunCoordinator({
    "agent-workflow": () => new Worker(new URL("@confluence/agent-core/agent.worker", import.meta.url)),
    "agent-evaluation": () => new Worker(new URL("@confluence/agent-core/evaluation.worker", import.meta.url)),
  }));

  useEffect(() => () => {
    requestRef.current++;
    const runId = activeRunIdRef.current;
    if (runId) void coordinatorRef.current?.cancel(runId);
  }, []);

  const run = () => {
    const requestId = ++requestRef.current;
    const activeRunId = activeRunIdRef.current;
    if (activeRunId) void coordinatorRef.current?.cancel(activeRunId);
    activeRunIdRef.current = null;
    setRunning(true);
    setMessage("Starting the local evaluation worker…");
    setComputeEstimate(null);
    setResult(null);
    setArtifactContext(null);
    setPredictionChecked(false);
    const runner = getCoordinator();
    const run = runner.start<{ evaluation: unknown }>("agent-evaluation", {}, (received) => {
      if (requestId !== requestRef.current) return;
      if (received.type === "queued") {
        setMessage(received.message);
        return;
      }
      if (received.type === "started") {
        setMessage("The four authored cases are running locally.");
        return;
      }
      if (received.type === "error") {
        setMessage(received.message);
        return;
      }
    }, (estimate) => {
      if (requestId === requestRef.current) setComputeEstimate(estimate);
    });
    activeRunIdRef.current = run.runId;
    void run.promise.then(({ result: output, provenance }) => {
      if (requestId !== requestRef.current) return;
      const evaluation = output.evaluation;
      if (!isAgentEvaluationResult(evaluation)
        || provenance.algorithm !== "agent-evaluation"
        || provenance.seed !== undefined) {
        setMessage("The evaluation result did not match its fixed suite contract.");
        return;
      }
      setResult(evaluation);
      setArtifactContext({ runId: run.runId, createdAt: new Date().toISOString(), provenance });
    }).catch((error: unknown) => {
      if (requestId !== requestRef.current) return;
      setMessage(error instanceof DOMException && error.name === "AbortError"
        ? "The local evaluation was canceled by terminating its dedicated worker."
        : error instanceof Error ? error.message : "The local evaluation worker could not complete this suite.");
    }).finally(() => {
      if (requestId === requestRef.current) {
        activeRunIdRef.current = null;
        setRunning(false);
      }
    });
  };

  const cancel = () => {
    const runId = activeRunIdRef.current;
    if (runId) void coordinatorRef.current?.cancel(runId);
    activeRunIdRef.current = null;
    requestRef.current += 1;
    setRunning(false);
    setMessage("Cancelled. Worker termination stops later cases from running.");
  };

  const exportRun = async () => {
    if (!result || !artifactContext) return;
    try {
      const envelope = await createRunArtifactEnvelope({
        run_id: artifactContext.runId,
        module_id: "agent-evaluation",
        execution_mode: "deterministic-simulation",
        created_at: artifactContext.createdAt,
        engine_id: "SandboxAgentEngine",
        config_field: "config",
        provenance: artifactContext.provenance,
        payload: { config: {}, result },
      });
      downloadJson(`confluence-agent-evaluation-${artifactContext.runId}.json`, JSON.stringify(envelope, null, 2));
      setMessage("Checksummed evaluation artifact downloaded with all four outcomes and exact worker provenance.");
    } catch (error) {
      setMessage(error instanceof Error ? error.message : "The evaluation artifact could not be exported.");
    }
  };
  return (
    <main className="mx-auto w-full max-w-6xl px-5 py-10 md:px-8">
      <header className="mb-8 max-w-3xl">
        <p className="mb-3 text-xs font-semibold uppercase tracking-[0.18em] text-muted-foreground">Agents · AGENT-04 / EVAL-01</p>
        <h1 className="text-3xl font-semibold tracking-tight md:text-4xl">Evaluate a fixed workflow</h1>
        <p className="mt-3 text-base leading-7 text-muted-foreground">Run four authored cases against the same local workflow: three require a specific catalog record, and one should return no evidence. Scores come from exact evidence IDs and observed trace events.</p>
      </header>

      <div className="mb-5 flex flex-wrap items-center gap-2" aria-label="Suite provenance">
        <span className="rounded-full border border-amber-500/40 bg-amber-500/10 px-3 py-1 text-xs font-medium">Deterministic local fixed suite</span>
        <span className="rounded-full border border-border px-3 py-1 text-xs text-muted-foreground">{AGENT_EVALUATION_SUITE_VERSION} · {AGENT_EVALUATION_CASES.length} authored cases · no model/provider calls</span>
      </div>

      <section className="mb-5 rounded-lg border border-border bg-card p-5" aria-labelledby="eval-predict-title">
        <h2 id="eval-predict-title" className="text-lg font-semibold">Predict before you run the suite</h2>
        <p className="mt-1 text-sm leading-6 text-muted-foreground">
          Coverage counts completed cases over the four authored cases (cancelled or errored cases do not complete). Predict the coverage band for this run: all four complete, two to three complete, or at most one. The check grades against the measured coverage. Starting a new run resets your prediction.
        </p>
        <div className="mt-3 flex flex-wrap items-center gap-2" role="group" aria-label="Coverage prediction">
          {([["full", "all 4 complete (100%)"], ["partial", "2–3 complete"], ["low", "≤1 complete"]] as const).map(([option, label]) => (
            <button key={option} type="button" aria-pressed={prediction === option} onClick={() => { setPrediction(option); setPredictionChecked(false); }} className={`rounded-md border border-border px-3 py-1.5 text-xs font-medium hover:bg-accent ${prediction === option ? "bg-accent" : ""}`}>{label}</button>
          ))}
          <button type="button" onClick={() => setPredictionChecked(true)} disabled={!prediction || !result} className="rounded-md bg-primary px-3 py-1.5 text-xs font-semibold text-primary-foreground disabled:cursor-not-allowed disabled:opacity-50">Check prediction</button>
        </div>
        {predictionChecked && result && actualCoverageBand && (
          <p role="status" className="mt-2 text-sm">{prediction === actualCoverageBand
            ? `Correct: measured coverage is ${formatPercent(result.summary.coverage)} (${result.summary.completedCases}/${result.summary.totalCases} completed).`
            : `Not this time: measured coverage is ${formatPercent(result.summary.coverage)} (${result.summary.completedCases}/${result.summary.totalCases}). Coverage counts completion, not passing — a completed failure still counts.`}</p>
        )}
        <ol className="mt-3 grid gap-2 text-xs leading-5 text-muted-foreground sm:grid-cols-3">
          <li><strong className="text-foreground">1. Run the fixed suite</strong> — four authored cases, same local workflow.</li>
          <li><strong className="text-foreground">2. Read per-case checks</strong> — evidence match, trace sequence, tool selection.</li>
          <li><strong className="text-foreground">3. Compare rates honestly</strong> — denominators are completed cases; unavailable is not zero.</li>
        </ol>
      </section>

      <section className="rounded-lg border border-border bg-card p-5" aria-labelledby="suite-heading">
        <div className="flex flex-wrap items-start justify-between gap-4">
          <div>
            <h2 id="suite-heading" className="text-lg font-semibold">Fixed case suite</h2>
            <p className="mt-1 text-sm text-muted-foreground">The cases are versioned teaching fixtures. They test the currently implemented lookup template, not general agent quality or production reliability.</p>
          </div>
          <div className="flex gap-2">
            <button type="button" disabled={running} onClick={run} className="rounded-md bg-primary px-4 py-2 text-sm font-medium text-primary-foreground disabled:cursor-not-allowed disabled:opacity-50">{running ? "Running suite…" : "Run fixed suite"}</button>
            {running && <button type="button" onClick={cancel} className="rounded-md border border-border px-4 py-2 text-sm font-medium focus-visible:ring-2 focus-visible:ring-ring">Cancel</button>}
          </div>
        </div>

        <ol className="mt-5 divide-y divide-border rounded-md border border-border" aria-label="Evaluation cases">
          {AGENT_EVALUATION_CASES.map((evaluationCase) => {
            const caseResult = result?.cases.find((item) => item.caseId === evaluationCase.id);
            return (
              <li key={evaluationCase.id} className="grid gap-2 p-3 sm:grid-cols-[10rem_minmax(0,1fr)_8rem] sm:items-center">
                <span className="font-mono text-xs text-muted-foreground">{evaluationCase.id}</span>
                <span className="text-sm">{evaluationCase.question}</span>
                <span className={`text-xs font-medium ${caseResult?.status === "passed" ? "text-green-700 dark:text-green-400" : caseResult?.status === "failed" ? "text-red-700 dark:text-red-400" : "text-muted-foreground"}`}>
                  {caseResult?.status ?? (running ? "queued" : "not run")}
                </span>
              </li>
            );
          })}
        </ol>
        {message && <p role="status" className="mt-3 text-sm text-muted-foreground">{message}</p>}
        {computeEstimate && <div className="mt-3"><ComputeEstimateNote estimate={computeEstimate} /></div>}
      </section>

      {result && <>
        <section className="mt-5 grid gap-3 sm:grid-cols-2 lg:grid-cols-4" aria-label="Observed suite metrics">
          <Metric label="Coverage" value={`${formatPercent(result.summary.coverage)} · ${result.summary.completedCases}/${result.summary.totalCases}`} detail={`${result.summary.skippedCases} skipped · ${result.summary.failedCases} failed`} />
          <Metric label="Exact task match" value={formatPercentOrUnavailable(result.summary.taskExactMatchRate)} detail="Evidence ID or expected no-match" />
          <Metric label="Trace conformance" value={formatPercentOrUnavailable(result.summary.traceConformanceRate)} detail="Observed span sequence and status" />
          <Metric label="Tool selection" value={formatPercentOrUnavailable(result.summary.toolSelectionRate)} detail="Observed allowlisted lookup calls" />
        </section>

        <section className="mt-5 rounded-lg border border-border bg-card p-5" aria-labelledby="results-heading" aria-live="polite">
          <div className="flex flex-wrap items-baseline justify-between gap-2">
            <h2 id="results-heading" className="text-lg font-semibold">Per-case outcomes</h2>
            <div className="flex flex-wrap items-center gap-3"><span className="text-xs text-muted-foreground">{result.elapsedMs.toFixed(2)} ms total · {result.timingNote}</span><button type="button" onClick={() => void exportRun()} className="rounded-md border border-border px-3 py-2 text-xs font-medium hover:bg-accent focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring">Export checksummed evaluation JSON</button><button type="button" onClick={() => downloadCsv(`confluence-agent-evaluation-${artifactContext?.runId ?? "run"}.csv`, agentEvaluationCsv(result))} className="rounded-md border border-border px-3 py-2 text-xs font-medium hover:bg-accent focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring">Export case report CSV</button><button type="button" onClick={exportPython} className="rounded-md border border-border px-3 py-2 text-xs font-medium hover:bg-accent focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring">Export Python</button></div>
          {artifactContext && <SaveGuestLabArtifactButton buildEnvelope={() => createRunArtifactEnvelope({ run_id: artifactContext.runId, module_id: "agent-evaluation", execution_mode: "deterministic-simulation", created_at: artifactContext.createdAt, engine_id: "SandboxAgentEngine", config_field: "config", provenance: artifactContext.provenance, payload: { config: {}, result } })} title="Agent evaluation" />}
          </div>
          <p className="mt-1 text-sm text-muted-foreground">Mean trace length: {formatNumber(result.summary.meanSteps)} steps · mean depth: {formatNumber(result.summary.meanTraceDepth)} · mean case duration: {formatNumber(result.summary.meanDurationMs)} ms. Durations are a single local observation, not a performance benchmark.</p>
          <div className="mt-4 flex flex-wrap items-center gap-2 text-xs text-muted-foreground" role="group" aria-label="Case status highlighting">
            <span className="font-medium">Highlight cases:</span>
            {([["passed", "passed"], ["failed", "failed"]] as const).map(([status, label]) => (
              <button key={status} type="button" aria-pressed={activeStatus === status} onClick={() => setActiveStatus((current) => (current === status ? null : status))} className={`rounded-full border border-border px-2.5 py-1 font-medium hover:bg-accent ${activeStatus === status ? "bg-accent text-foreground" : ""}`}>{label}</button>
            ))}
          </div>
          <div className="mt-4 grid gap-3">
            {result.cases.map((item) => <article key={item.caseId} style={activeStatus !== null && item.status !== activeStatus ? { opacity: 0.35 } : undefined} className="rounded-md border border-border p-4">
              <div className="flex flex-wrap items-center justify-between gap-2">
                <h3 className="font-mono text-sm font-semibold">{item.caseId}</h3>
                <span className="rounded-full border border-border px-2 py-1 text-xs">{item.status}</span>
              </div>
              <p className="mt-2 text-sm">{item.question}</p>
              <dl className="mt-3 grid gap-2 text-xs sm:grid-cols-2 lg:grid-cols-4">
                <Value label="Expected evidence" value={item.expectedEvidenceId ?? "none"} />
                <Value label="Observed evidence" value={item.actualEvidenceId ?? "none"} />
                <Value label="Observed steps / depth" value={`${item.stepCount} / ${item.maxTraceDepth}`} />
                <Value label="Measured case duration" value={item.durationMs === null ? "unavailable" : `${item.durationMs.toFixed(3)} ms`} />
              </dl>
              {item.checks && <ul className="mt-3 flex flex-wrap gap-x-4 gap-y-1 text-xs text-muted-foreground">
                <Check label="workflow completed" passed={item.checks.workflowSucceeded} />
                <Check label="evidence exact match" passed={item.checks.evidenceExactMatch} />
                <Check label="trace sequence" passed={item.checks.traceSequenceMatches} />
                <Check label="tool selection" passed={item.checks.toolSelectionMatches} />
              </ul>}
              {item.note && <p className="mt-2 text-xs text-muted-foreground">{item.note}</p>}
              {item.trace.length > 0 && <details className="mt-3">
                <summary className="cursor-pointer text-xs font-medium">Inspect observed span names and statuses</summary>
                <ol className="mt-2 grid gap-1 font-mono text-xs text-muted-foreground">
                  {item.trace.map((span) => <li key={span.spanId}>{span.attributes.sequence}. {span.name} · {span.status} · depth {span.parentSpanId ? "nested" : "root"}</li>)}
                </ol>
              </details>}
            </article>)}
          </div>
        </section>
      </>}

      <section className="mt-5 grid gap-5 md:grid-cols-2">
        <article className="rounded-lg border border-border p-5">
          <h2 className="font-semibold">What these scores mean</h2>
          <p className="mt-2 text-sm leading-6 text-muted-foreground"><span role="math" aria-label="coverage definition" dangerouslySetInnerHTML={{ __html: equationHtml.coverage }} /> · <span role="math" aria-label="check rate definition" dangerouslySetInnerHTML={{ __html: equationHtml.rate }} />. Exact task match checks whether the observed evidence ID equals the authored expected ID; the negative case passes only when no evidence is returned. Trace conformance compares the actual span names and statuses with the fixed four-node contract. Tool selection checks the observed local lookup call.</p>
          <details className="mt-3 rounded-lg border border-border p-3 text-xs leading-5">
            <summary className="cursor-pointer font-semibold">Derivation (expandable): denominators, unavailable-vs-zero, and why four cases cannot estimate quality</summary>
            <p className="mt-2">
              Every rate divides by completed cases only: skipped, cancelled, or errored cases shrink the denominator rather than counting as failures, and when no case completes the rate is null — displayed as unavailable, never silently 0% — because a 0/0 estimate carries no information. Coverage (completed ÷ total) is reported separately precisely so a high rate on a tiny completed subset cannot masquerade as suite success. With only four authored cases, each rate moves in 25-point steps and carries enormous binomial uncertainty; these numbers verify the implemented template against its contract, they do not estimate general agent quality. That is also why durations are a single wall-clock observation: reported for transparency, meaningless as a cross-machine benchmark.
            </p>
          </details>
        </article>
        <article className="rounded-lg border border-border p-5">
          <h2 className="font-semibold">Scope and limitations</h2>
          <p className="mt-2 text-sm leading-6 text-muted-foreground">This suite has four curated cases over three synthetic records. It does not inject timeouts, malformed tools, missing tools, rate limits, retries, unauthorized actions, or multi-agent configurations. Coverage and skipped cases stay visible; unavailable scores are not counted as zero.</p>
          <p className="mt-2 text-sm leading-6 text-muted-foreground">The run is local and uses no provider, network request, token budget, or paid service. No token/cost metric applies. A single wall-clock observation is shown for transparency and should not be compared across machines.</p>
          <p className="mt-3 text-xs leading-5 text-muted-foreground">Content v1.1.0 · reviewed 13 Dec 2026 (VIS-01 pass on the evaluation subsection: KaTeX coverage/rate formulas, coverage-band prediction, step strip, expandable denominator derivation, status highlighting, Python recompute) · live computation uses only the current browser page. Next: <a className="underline underline-offset-2" href="/labs/agents/guardrails">MCP-shaped guardrails lesson</a> (follow-up audit).</p>
        </article>
      </section>
    </main>
  );
}

function Metric({ label, value, detail }: { label: string; value: string; detail: string }) {
  return <article className="rounded-lg border border-border bg-card p-4"><h2 className="text-xs font-medium text-muted-foreground">{label}</h2><p className="mt-2 font-mono text-xl font-semibold tabular-nums">{value}</p><p className="mt-1 text-xs text-muted-foreground">{detail}</p></article>;
}

function Value({ label, value }: { label: string; value: string }) {
  return <div><dt className="font-medium text-muted-foreground">{label}</dt><dd className="mt-1 break-words font-mono">{value}</dd></div>;
}

function Check({ label, passed }: { label: string; passed: boolean }) {
  return <li>{passed ? "✓" : "×"} {label}</li>;
}

function formatPercent(value: number) { return `${(value * 100).toFixed(0)}%`; }
function formatPercentOrUnavailable(value: number | null) { return value === null ? "Unavailable" : formatPercent(value); }
function formatNumber(value: number | null) { return value === null ? "unavailable" : value.toFixed(2); }
