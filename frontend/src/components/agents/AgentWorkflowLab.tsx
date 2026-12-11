"use client";

import { useEffect, useRef, useState } from "react";
import Link from "next/link";
import { getWorkflowDefinition, replayAt, type TraceSpan, type WorkflowResult } from "@/lib/agents/workflow";
import { SandboxRunCoordinator } from "@/lib/compute/sandbox-run-coordinator";
import { ComputeEstimateNote } from "@/components/compute/ComputeEstimateNote";
import type { ComputeEstimate } from "@/lib/compute/experiment-engine";
import { createRunArtifactEnvelope } from "@/lib/compute/run-artifact-envelope";
import { SaveGuestLabArtifactButton } from "@/components/workspace/SaveGuestLabArtifactButton";
import { GraphBuilderSection } from "./GraphBuilderSection";

const template = getWorkflowDefinition();
const presets = ["How do workflow traces work?", "Why are tool permissions fixed?", "How do bounded workflows stop?"];

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null && !Array.isArray(value);
}

function isWorkflowResult(value: unknown, runId: string): value is WorkflowResult {
  if (!isRecord(value) || value.runId !== runId
    || !["succeeded", "failed", "cancelled"].includes(String(value.status))
    || typeof value.answer !== "string" || value.answer.length > 4096
    || !Number.isFinite(value.durationMs) || (value.durationMs as number) < 0
    || value.provenance !== "deterministic-local-simulation"
    || !Array.isArray(value.trace) || value.trace.length > template.length) return false;
  if (value.evidence !== null && (!isRecord(value.evidence)
    || typeof value.evidence.id !== "string" || typeof value.evidence.title !== "string"
    || typeof value.evidence.excerpt !== "string" || value.evidence.source !== "curated-local")) return false;
  return value.trace.every((item, index) => {
    if (!isRecord(item) || !isRecord(item.attributes)) return false;
    const expected = template[index];
    if (!expected) return false;
    const expectedKind = expected.operation === "lookup_curated_record" ? "TOOL"
      : expected.operation === "route_on_evidence" ? "ROUTER"
        : expected.operation === "format_answer" ? "OUTPUT" : "CHAIN";
    return item.schemaVersion === 1
      && item.spanId === expected.id
      && item.parentSpanId === expected.parent
      && item.name === expected.operation
      && item.spanKind === expectedKind
      && ["ok", "error", "cancelled"].includes(String(item.status))
      && Number.isFinite(item.startedAtMs) && Number.isFinite(item.durationMs) && (item.durationMs as number) >= 0
      && item.attributes.sequence === index + 1
      && (typeof item.input === "string" || isRecord(item.input));
  });
}

function downloadJson(filename: string, contents: string) {
  const url = URL.createObjectURL(new Blob([contents], { type: "application/json" }));
  const anchor = document.createElement("a");
  anchor.href = url;
  anchor.download = filename;
  anchor.click();
  globalThis.setTimeout(() => URL.revokeObjectURL(url), 0);
}

interface WorkflowArtifactContext {
  runId: string;
  createdAt: string;
  query: string;
  provenance: Record<string, unknown>;
}

export function AgentWorkflowLab() {
  const [query, setQuery] = useState(presets[0]);
  const [result, setResult] = useState<WorkflowResult | null>(null);
  const [artifactContext, setArtifactContext] = useState<WorkflowArtifactContext | null>(null);
  const [selected, setSelected] = useState(1);
  const [running, setRunning] = useState(false);
  const [message, setMessage] = useState("");
  const [computeEstimate, setComputeEstimate] = useState<ComputeEstimate | null>(null);
  const coordinatorRef = useRef<SandboxRunCoordinator | null>(null);
  const activeRunIdRef = useRef<string | null>(null);
  const requestRef = useRef(0);

  const getCoordinator = () => coordinatorRef.current ?? (coordinatorRef.current = new SandboxRunCoordinator({
    "agent-workflow": () => new Worker(new URL("../../lib/agents/agent.worker.ts", import.meta.url)),
    "agent-evaluation": () => new Worker(new URL("../../lib/agents/evaluation.worker.ts", import.meta.url)),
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
    setMessage("Starting the local worker…");
    setComputeEstimate(null);
    setResult(null);
    setArtifactContext(null);
    const runner = getCoordinator();
    const runQuery = query;
    const run = runner.start<{ workflow: unknown }>("agent-workflow", { query: runQuery }, (received) => {
      if (requestId !== requestRef.current) return;
      if (received.type === "queued") {
        setMessage(received.message);
        return;
      }
      if (received.type === "started") {
        setMessage("The fixed local workflow is running. No model or network service is used.");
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
      const workflow = output.workflow;
      if (!isWorkflowResult(workflow, run.runId)
        || provenance.algorithm !== "agent-workflow"
        || provenance.seed !== undefined) {
        setMessage("The local workflow result did not match its validated run contract.");
        return;
      }
      setResult(workflow);
      setArtifactContext({ runId: run.runId, createdAt: new Date().toISOString(), query: runQuery, provenance });
      setSelected(1);
    }).catch((error: unknown) => {
      if (requestId !== requestRef.current) return;
      setMessage(error instanceof DOMException && error.name === "AbortError"
        ? "The local workflow was canceled by terminating its dedicated worker."
        : error instanceof Error ? error.message : "The local workflow worker could not complete this run.");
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
    setMessage("Cancelled. Terminating the dedicated worker prevents any later tool calls.");
  };

  const selectedSpan: TraceSpan | null = result ? replayAt(result, selected) : null;

  const exportRun = async () => {
    if (!result || !artifactContext) return;
    try {
      const envelope = await createRunArtifactEnvelope({
        run_id: artifactContext.runId,
        module_id: "agent-workflow",
        execution_mode: "deterministic-simulation",
        created_at: artifactContext.createdAt,
        engine_id: "SandboxAgentEngine",
        config_field: "config",
        provenance: artifactContext.provenance,
        payload: { config: { query: artifactContext.query }, result },
      });
      downloadJson(`confluence-agent-workflow-${artifactContext.runId}.json`, JSON.stringify(envelope, null, 2));
      setMessage("Checksummed workflow artifact downloaded with the original query, observed trace and worker provenance.");
    } catch (error) {
      setMessage(error instanceof Error ? error.message : "The workflow artifact could not be exported.");
    }
  };
  const buildArtifact = () => createRunArtifactEnvelope({ run_id: artifactContext!.runId, module_id: "agent-workflow", execution_mode: "deterministic-simulation", created_at: artifactContext!.createdAt, engine_id: "SandboxAgentEngine", config_field: "config", provenance: artifactContext!.provenance, payload: { config: { query: artifactContext!.query }, result: result! } });

  return (
    <main className="mx-auto w-full max-w-6xl px-5 py-10 md:px-8">
      <header className="mb-8 max-w-3xl">
        <p className="mb-3 text-xs font-semibold uppercase tracking-[0.18em] text-muted-foreground">Agents · AGENT-01 / AGENT-02</p>
        <h1 className="text-3xl font-semibold tracking-tight md:text-4xl">Make a workflow inspectable</h1>
        <p className="mt-3 text-base leading-7 text-muted-foreground">Run a fixed, read-only workflow against a tiny local teaching catalog. Inspect what each step actually received and returned, then scrub the saved trace without running tools again.</p>
        <Link href="/labs/agents/guardrails" className="mt-4 inline-flex rounded-md border border-border px-3 py-2 text-sm font-medium focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring">Open MCP and guardrails lesson →</Link>
      </header>

      <div className="mb-5 flex flex-wrap items-center gap-2" aria-label="Run provenance">
        <span className="rounded-full border border-amber-500/40 bg-amber-500/10 px-3 py-1 text-xs font-medium">Deterministic local simulation</span>
        <span className="rounded-full border border-border px-3 py-1 text-xs text-muted-foreground">Synthetic catalog · no model or network calls</span>
      </div>

      <section className="grid gap-5 lg:grid-cols-[minmax(0,0.9fr)_minmax(0,1.1fr)]">
        <div className="rounded-lg border border-border bg-card p-5">
          <h2 className="text-lg font-semibold">Experiment</h2>
          <p className="mt-1 text-sm text-muted-foreground">The workflow can only read three authored records. Query text is data; it cannot add tools or permissions.</p>
          <label className="mt-5 block text-sm font-medium" htmlFor="agent-query">Question</label>
          <textarea id="agent-query" value={query} maxLength={180} onChange={(event) => setQuery(event.target.value)} rows={3} className="mt-2 w-full resize-y rounded-md border border-border bg-background px-3 py-2 text-sm outline-none focus-visible:ring-2 focus-visible:ring-ring" aria-describedby="query-limit" />
          <div id="query-limit" className="mt-1 text-xs text-muted-foreground">{query.length}/180 characters. The maximum workflow budget is 4 steps, depth 4, 1 iteration and 500 ms.</div>
          <div className="mt-3 flex flex-wrap gap-2" aria-label="Example questions">
            {presets.map((preset) => <button type="button" key={preset} onClick={() => setQuery(preset)} className="rounded-full border border-border px-3 py-1.5 text-xs hover:bg-accent focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring">{preset}</button>)}
          </div>
          <div className="mt-5 flex gap-2">
            <button type="button" disabled={running || query.trim().length === 0 || query.length > 180} onClick={run} className="rounded-md bg-primary px-4 py-2 text-sm font-medium text-primary-foreground disabled:cursor-not-allowed disabled:opacity-50">{running ? "Running…" : "Run workflow"}</button>
            {running && <button type="button" onClick={cancel} className="rounded-md border border-border px-4 py-2 text-sm font-medium focus-visible:ring-2 focus-visible:ring-ring">Cancel</button>}
          </div>
          {message && <p role="status" className="mt-3 text-sm text-muted-foreground">{message}</p>}
          {computeEstimate && <div className="mt-3"><ComputeEstimateNote estimate={computeEstimate} /></div>}
          {result && <div className="mt-5 rounded-md bg-surface p-4" aria-live="polite">
            <div className="text-xs uppercase tracking-wide text-muted-foreground">Observed output · {result.status}</div>
            <p className="mt-2 text-sm leading-6">{result.answer}</p>
            {result.evidence && <p className="mt-2 text-xs text-muted-foreground">Source: {result.evidence.title} · curated local record · {result.evidence.id}</p>}
            <button type="button" onClick={() => void exportRun()} className="mt-3 rounded-md border border-border px-3 py-2 text-xs font-medium hover:bg-accent focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring">Export checksummed trace JSON</button>
            {artifactContext && <SaveGuestLabArtifactButton buildEnvelope={buildArtifact} title="Agent workflow" />}
          </div>}
        </div>

        <div className="rounded-lg border border-border bg-card p-5">
          <div className="flex flex-wrap items-baseline justify-between gap-2">
            <h2 className="text-lg font-semibold">Workflow and execution trace</h2>
            <span className="text-xs text-muted-foreground">Fixed typed state machine</span>
          </div>
          <ol className="mt-4 grid gap-2 sm:grid-cols-2" aria-label="Curated workflow nodes">
            {template.map((node, index) => {
              const span = result?.trace.find((item) => item.spanId === node.id);
              const active = span?.attributes.sequence === selected;
              return <li key={node.id}>
                <button type="button" disabled={!span} onClick={() => span && setSelected(span.attributes.sequence)} aria-current={active ? "step" : undefined} className={`w-full rounded-md border p-3 text-left focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring ${active ? "border-primary bg-accent" : "border-border"}`}>
                  <div className="flex justify-between gap-2"><span className="text-sm font-medium">{index + 1}. {node.operation.replaceAll("_", " ")}</span><span className="text-xs text-muted-foreground">{span ? `${span.durationMs.toFixed(2)} ms` : "pending"}</span></div>
                  <div className="mt-1 text-xs text-muted-foreground">{span ? `${span.status} · ${span.spanKind}` : `Node ${node.id}`}</div>
                </button>
              </li>;
            })}
          </ol>
          {result && <>
            <div className="mt-5" role="img" aria-label={`Measured trace waterfall. ${result.trace.map((span) => `${span.name.replaceAll("_", " ")}: ${span.durationMs.toFixed(3)} milliseconds`).join("; ")}`}>
              <div className="mb-2 flex items-center justify-between text-xs text-muted-foreground"><span>Measured step duration</span><span>Relative bars · exact ms shown</span></div>
              <ol className="grid gap-2">
                {result.trace.map((span) => {
                  const maxDuration = Math.max(...result.trace.map((entry) => entry.durationMs), 0.01);
                  const width = Math.max(2, (span.durationMs / maxDuration) * 100);
                  return <li key={span.spanId} className="grid grid-cols-[7rem_1fr_4.5rem] items-center gap-2 text-xs">
                    <span className="truncate text-muted-foreground">{span.name.replaceAll("_", " ")}</span>
                    <span className="h-2 overflow-hidden rounded bg-surface"><span className="block h-full rounded bg-[var(--data-blue)]" style={{ width: `${width}%` }} /></span>
                    <span className="text-right font-mono tabular-nums">{span.durationMs.toFixed(2)} ms</span>
                  </li>;
                })}
              </ol>
            </div>
            <div className="mt-5 flex items-center justify-between gap-3">
              <label htmlFor="trace-step" className="text-sm font-medium">Replay saved trace</label>
              <span className="font-mono text-xs text-muted-foreground">{selected}/{Math.max(result.trace.length, 1)}</span>
            </div>
            <input id="trace-step" type="range" min={1} max={Math.max(result.trace.length, 1)} value={Math.min(selected, Math.max(result.trace.length, 1))} onChange={(event) => setSelected(Number(event.target.value))} className="mt-3 w-full accent-current" aria-label="Select a recorded workflow step" />
            <p className="mt-1 text-xs text-muted-foreground">Replay reads this run&apos;s stored spans. It does not execute the lookup again.</p>
          </>}
          {selectedSpan && <TraceInspector span={selectedSpan} />}
          {!result && <p className="mt-5 rounded-md bg-surface p-4 text-sm text-muted-foreground">Run the workflow to populate this view from real state transitions. No trace is preloaded.</p>}
        </div>
      </section>

      <GraphBuilderSection />

      <section className="mt-6 grid gap-5 md:grid-cols-2">
        <article className="rounded-lg border border-border p-5">
          <h2 className="font-semibold">What this experiment teaches</h2>
          <p className="mt-2 text-sm leading-6 text-muted-foreground">A tool call is an application-controlled transition with a declared schema and permission. The lookup has exactly one string argument, reads only the bundled teaching records, and has no side effects. A query cannot change that registry.</p>
          <p className="mt-2 text-sm leading-6 text-muted-foreground">The visible trace contains only observations: inputs, outputs, status and measured step durations. The deterministic local catalog is a simulation, not an LLM or a live external service.</p>
        </article>
        <article className="rounded-lg border border-border p-5">
          <h2 className="font-semibold">Evidence and limitations</h2>
          <p className="mt-2 text-sm leading-6 text-muted-foreground">The result comes from four executed nodes: query normalization, allowlisted lookup, evidence routing and output formatting. Step timing is measured by the worker clock; token use and provider cost are not applicable because no model provider runs.</p>
          <p className="mt-2 text-sm leading-6 text-muted-foreground">The fixed workflow above is a linear template; the editable graph builder below it adds templates (router, plan-execute, evaluator-retry), approval gates, and bounded retries over the same engine. It still does not implement remote tools, server-side authorization, or a hosted model — execution is a deterministic local simulation.</p>
        </article>
      </section>
    </main>
  );
}

function TraceInspector({ span }: { span: TraceSpan }) {
  return <section className="mt-4 rounded-md border border-border p-4" aria-live="polite">
    <div className="flex flex-wrap items-start justify-between gap-2">
      <div><h3 className="text-sm font-semibold">Span {span.attributes.sequence} · {span.name.replaceAll("_", " ")}</h3><p className="mt-1 text-xs text-muted-foreground">ID {span.spanId} · parent {span.parentSpanId ?? "none"} · {span.durationMs.toFixed(3)} ms</p></div>
      <span className="rounded border border-border px-2 py-1 text-xs">{span.status}</span>
    </div>
    <dl className="mt-3 grid gap-3 text-xs sm:grid-cols-2">
      <div><dt className="font-semibold">Input</dt><dd className="mt-1 break-words rounded bg-surface p-2 font-mono">{JSON.stringify(span.input)}</dd></div>
      <div><dt className="font-semibold">Output</dt><dd className="mt-1 break-words rounded bg-surface p-2 font-mono">{JSON.stringify(span.output ?? span.error)}</dd></div>
    </dl>
    {span.attributes.permission && <p className="mt-3 text-xs text-muted-foreground">Permission: {span.attributes.permission} · side effects: {span.attributes.sideEffects}</p>}
  </section>;
}
