"use client";

import { useEffect, useRef, useState } from "react";
import {
  AGENT_EVALUATION_CASES,
  AGENT_EVALUATION_SUITE_VERSION,
  type AgentEvaluationResult,
} from "@/lib/agents/evaluation";

export function AgentEvaluationLab() {
  const [result, setResult] = useState<AgentEvaluationResult | null>(null);
  const [running, setRunning] = useState(false);
  const [message, setMessage] = useState("");
  const workerRef = useRef<Worker | null>(null);
  const requestRef = useRef(0);

  useEffect(() => () => workerRef.current?.terminate(), []);

  const run = () => {
    workerRef.current?.terminate();
    const worker = new Worker(new URL("../../lib/agents/evaluation.worker.ts", import.meta.url));
    workerRef.current = worker;
    const requestId = ++requestRef.current;
    setRunning(true);
    setMessage("");
    setResult(null);
    worker.onmessage = (event: MessageEvent<{ type: string; requestId: number; result?: AgentEvaluationResult; message?: string }>) => {
      if (event.data.requestId !== requestRef.current) return;
      if (event.data.type === "result" && event.data.result) setResult(event.data.result);
      else if (event.data.type === "error") setMessage(event.data.message ?? "Evaluation suite failed safely.");
      setRunning(false);
      worker.terminate();
      workerRef.current = null;
    };
    worker.onerror = () => {
      setMessage("The local evaluation worker could not complete this suite.");
      setRunning(false);
      worker.terminate();
      workerRef.current = null;
    };
    worker.postMessage({ type: "run", requestId });
  };

  const cancel = () => {
    workerRef.current?.terminate();
    workerRef.current = null;
    requestRef.current += 1;
    setRunning(false);
    setMessage("Cancelled. Worker termination stops later cases from running.");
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
            <span className="text-xs text-muted-foreground">{result.elapsedMs.toFixed(2)} ms total · {result.timingNote}</span>
          </div>
          <p className="mt-1 text-sm text-muted-foreground">Mean trace length: {formatNumber(result.summary.meanSteps)} steps · mean depth: {formatNumber(result.summary.meanTraceDepth)} · mean case duration: {formatNumber(result.summary.meanDurationMs)} ms. Durations are a single local observation, not a performance benchmark.</p>
          <div className="mt-4 grid gap-3">
            {result.cases.map((item) => <article key={item.caseId} className="rounded-md border border-border p-4">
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
          <p className="mt-2 text-sm leading-6 text-muted-foreground">Exact task match checks whether the observed evidence ID equals the authored expected ID; the negative case passes only when no evidence is returned. Trace conformance compares the actual span names and statuses with the fixed four-node contract. Tool selection checks the observed local lookup call.</p>
        </article>
        <article className="rounded-lg border border-border p-5">
          <h2 className="font-semibold">Scope and limitations</h2>
          <p className="mt-2 text-sm leading-6 text-muted-foreground">This suite has four curated cases over three synthetic records. It does not inject timeouts, malformed tools, missing tools, rate limits, retries, unauthorized actions, or multi-agent configurations. Coverage and skipped cases stay visible; unavailable scores are not counted as zero.</p>
          <p className="mt-2 text-sm leading-6 text-muted-foreground">The run is local and uses no provider, network request, token budget, or paid service. No token/cost metric applies. A single wall-clock observation is shown for transparency and should not be compared across machines.</p>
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
