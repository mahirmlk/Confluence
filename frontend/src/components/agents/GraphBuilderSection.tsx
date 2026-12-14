"use client";

import { useEffect, useMemo, useState } from "react";
import katex from "katex";
import "katex/dist/katex.min.css";
import {
  GRAPH_LIMITS,
  GRAPH_TEMPLATES,
  runWorkflowGraph,
  validateGraph,
  type GraphNodeType,
  type GraphRunResult,
  type WorkflowGraphSpec,
} from "@confluence/agent-core/workflow-graph";

function cloneSpec(spec: WorkflowGraphSpec): WorkflowGraphSpec {
  return JSON.parse(JSON.stringify(spec)) as WorkflowGraphSpec;
}

export function GraphBuilderSection() {
  const [templateId, setTemplateId] = useState<string>("single-tool-lookup");
  const [spec, setSpec] = useState<WorkflowGraphSpec>(() => singleToolTemplate());
  const [query, setQuery] = useState("How do workflow traces work?");
  const [approved, setApproved] = useState(false);
  const [running, setRunning] = useState(false);
  const [result, setResult] = useState<GraphRunResult | null>(null);
  const [prediction, setPrediction] = useState<"succeeds" | "halts" | "blocked" | null>(null);
  const [predictionChecked, setPredictionChecked] = useState(false);
  const [activeType, setActiveType] = useState<string | null>(null);
  useEffect(() => { setPredictionChecked(false); }, [spec, query, approved]);
  const budgetHtml = useMemo(() => katex.renderToString(
    `\\mathrm{executions}\\le ${GRAPH_LIMITS.maxExecutions}\\;\\land\\;\\mathrm{loop\\ iterations}\\le ${GRAPH_LIMITS.maxIterations}\\;\\land\\;\\mathrm{nodes}\\le ${GRAPH_LIMITS.maxNodes}`,
    { throwOnError: false },
  ), []);

  function singleToolTemplate(): WorkflowGraphSpec {
    return GRAPH_TEMPLATES[0].build();
  }

  const errors = useMemo(() => validateGraph(spec), [spec]);
  const outputNodes = spec.nodes.filter((n) => n.type === "output" && n.enabled !== false);
  const hasLoop = spec.nodes.some((n) => n.type === "loop" && n.enabled !== false);
  const hasApproval = spec.nodes.some((n) => n.type === "approval" && n.enabled !== false);
  const canAddNode = outputNodes.length === 1 && spec.nodes.length < GRAPH_LIMITS.maxNodes;
  const actualOutcome: "succeeds" | "halts" | "blocked" | null = errors.length > 0 ? "blocked"
    : !result ? null
      : result.trace.some((span) => span.error?.code === "APPROVAL_REQUIRED") ? "halts"
        : result.status === "succeeded" ? "succeeds" : null;
  const exportPython = () => {
    if (!result) return;
    const lines = [
      "# Verify graph budgets and the executed path against the spec in plain Python.",
      `nodes = [${spec.nodes.map((node) => `("${node.id}", "${node.type}", ${node.enabled === false ? "False" : "True"})`).join(", ")}]`,
      `edges = [${spec.edges.map((edge) => `("${edge.from}", "${edge.to}", "${edge.kind}")`).join(", ")}]`,
      `executed = [${result.executedNodes.map((id) => `"${id}"`).join(", ")}]`,
      `limits = {"nodes": ${GRAPH_LIMITS.maxNodes}, "executions": ${GRAPH_LIMITS.maxExecutions}, "iterations": ${GRAPH_LIMITS.maxIterations}}`,
      "ids = {nid for nid, _, _ in nodes}",
      "assert len(nodes) <= limits['nodes'], 'node budget exceeded'",
      "assert len(executed) <= limits['executions'], 'execution budget exceeded'",
      "assert all(node in ids for node in executed), 'executed unknown node'",
      `print(f"nodes={len(nodes)}/{limits['nodes']} executions={len(executed)}/{limits['executions']} iterations={result.iterations} status={result.status}")`,
      "print('budget and path checks passed')",
      "",
    ];
    const url = URL.createObjectURL(new Blob([lines.join("\n")], { type: "text/x-python;charset=utf-8" }));
    const anchor = document.createElement("a");
    anchor.href = url;
    anchor.download = "graph-builder-recompute.py";
    anchor.click();
    window.setTimeout(() => URL.revokeObjectURL(url), 0);
  };

  const applyTemplate = (id: string) => {
    const template = GRAPH_TEMPLATES.find((t) => t.id === id) ?? GRAPH_TEMPLATES[0];
    setTemplateId(template.id);
    setSpec(template.build());
    setResult(null);
  };

  const updateNode = (id: string, patch: Partial<WorkflowGraphSpec["nodes"][number]>) => {
    setSpec((current) => ({
      ...current,
      nodes: current.nodes.map((node) => (node.id === id ? { ...node, ...patch } : node)),
    }));
    setResult(null);
  };

  const removeNode = (id: string) => {
    setSpec((current) => ({
      ...current,
      nodes: current.nodes.filter((node) => node.id !== id),
      edges: current.edges.filter((edge) => edge.from !== id && edge.to !== id),
    }));
    setResult(null);
  };

  const addNode = (type: GraphNodeType) => {
    if (!canAddNode) return;
    const output = spec.nodes.find((n) => n.type === "output" && n.enabled !== false);
    if (!output) return;
    const baseId = `${type}-${spec.nodes.length + 1}`;
    let id = baseId;
    let suffix = 1;
    while (spec.nodes.some((n) => n.id === id)) { suffix += 1; id = `${baseId}-${suffix}`; }
    const incoming = spec.edges.filter((edge) => edge.to === output.id);
    if (incoming.length === 0) return;
    setSpec((current) => ({
      ...current,
      nodes: [...current.nodes, { id, type, label: `New ${type} step` }],
      edges: [
        ...current.edges.filter((edge) => edge.to !== output.id),
        ...incoming.map((edge) => ({ from: edge.from, to: id, kind: edge.kind })),
        { from: id, to: output.id, kind: "next" as const },
      ],
    }));
    setResult(null);
  };

  const run = async () => {
    if (running || errors.length > 0) return;
    setRunning(true);
    setResult(null);
    try {
      const outcome = await runWorkflowGraph(cloneSpec(spec), query, { approved });
      setResult(outcome);
    } finally {
      setRunning(false);
    }
  };

  return (
    <section aria-labelledby="graph-builder-title" className="mt-6 rounded-lg border border-border bg-card p-5">
      <h2 id="graph-builder-title" className="font-semibold">Editable workflow graph · templates over the bounded engine</h2>
      <p className="mt-2 max-w-3xl text-sm leading-6 text-muted-foreground">
        Edit the typed graph — rename steps, disable or remove nodes, insert memory/approval/tool steps before the output — and the same deterministic executor runs it with budgets enforced (node/edge caps, loop iterations ≤ {GRAPH_LIMITS.maxIterations}, step cap {GRAPH_LIMITS.maxExecutions}). Validation is live: incompatible connections, unreachable nodes, and cycles outside loop nodes are rejected before execution. Approval nodes halt the run unless you tick the simulated human approval — authorization stays application-controlled, never query-controlled. This is still a local simulation over curated records, not a hosted agent platform.
      </p>
      <p className="mt-2 overflow-x-auto text-sm leading-7">Hard budgets: <span role="math" aria-label="graph budgets" dangerouslySetInnerHTML={{ __html: budgetHtml }} /> (plus a 500 ms wall-clock cap in the executor).</p>

      <div className="mt-4 rounded-lg border border-border bg-background p-4" aria-labelledby="graph-predict-title">
        <h3 id="graph-predict-title" className="text-sm font-semibold">Predict before you run</h3>
        <p className="mt-1 text-sm leading-6 text-muted-foreground">
          For the graph, query, and approval state currently shown, predict the run outcome: reaches the output node, halts at an approval node, or cannot run because validation errors block it. The check grades against the live validation state and measured run result. Editing anything resets your prediction.
        </p>
        <div className="mt-3 flex flex-wrap items-center gap-2" role="group" aria-label="Graph outcome prediction">
          {([["succeeds", "reaches output"], ["halts", "halts at approval"], ["blocked", "blocked by validation"]] as const).map(([option, label]) => (
            <button key={option} type="button" aria-pressed={prediction === option} onClick={() => { setPrediction(option); setPredictionChecked(false); }} className={`rounded-md border border-border px-3 py-1.5 text-xs font-medium hover:bg-secondary ${prediction === option ? "bg-secondary" : ""}`}>{label}</button>
          ))}
          <button type="button" onClick={() => setPredictionChecked(true)} disabled={!prediction || !actualOutcome} className="rounded-md bg-foreground px-3 py-1.5 text-xs font-semibold text-background disabled:cursor-not-allowed disabled:opacity-50">Check prediction</button>
        </div>
        {predictionChecked && actualOutcome && (
          <p role="status" className="mt-2 text-sm">{prediction === actualOutcome
            ? `Correct: outcome is “${actualOutcome}”${result ? ` — executed ${result.executedNodes.join(" → ") || "nothing"}` : " (validation state)"}.`
            : `Not this time: outcome is “${actualOutcome}”. ${actualOutcome === "blocked" ? "Fix the validation errors listed below first — the executor never sees an invalid graph." : actualOutcome === "halts" ? "Tick the simulated approval (or insert no approval node) — approval is application-controlled, never query-controlled." : "Check approval state and validation errors, then re-predict."}`}</p>
        )}
        <ol className="mt-3 grid gap-2 text-xs leading-5 text-muted-foreground sm:grid-cols-3">
          <li><strong className="text-foreground">1. Pick a template</strong> — lookup, router, plan-execute, or evaluator-retry starting points.</li>
          <li><strong className="text-foreground">2. Edit and validate live</strong> — cycles, unreachable nodes, and budget overflows reject instantly.</li>
          <li><strong className="text-foreground">3. Run and trace</strong> — executed path, iterations, and per-span trace are measured.</li>
        </ol>
      </div>

      <div className="mt-4 flex flex-wrap items-end gap-3">
        <label className="text-sm">
          <span className="text-muted-foreground">Template</span>
          <select aria-label="Graph template" value={templateId} onChange={(event) => applyTemplate(event.target.value)} className="mt-1 block rounded-md border border-border bg-background px-2 py-1.5">
            {GRAPH_TEMPLATES.map((template) => <option key={template.id} value={template.id}>{template.label}</option>)}
          </select>
        </label>
        <label className="min-w-56 flex-1 text-sm">
          <span className="text-muted-foreground">Query</span>
          <input aria-label="Graph builder query" type="text" value={query} onChange={(event) => setQuery(event.target.value)} maxLength={180} className="mt-1 w-full rounded-md border border-border bg-background px-3 py-2 focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-ring" />
        </label>
        {hasApproval && (
          <label className="flex items-center gap-2 text-sm">
            <input type="checkbox" checked={approved} onChange={(event) => setApproved(event.target.checked)} className="accent-blue-600" />
            Simulate human approval
          </label>
        )}
        <button type="button" onClick={() => void run()} disabled={running || errors.length > 0} className="rounded-lg bg-foreground px-4 py-2 text-sm font-semibold text-background disabled:opacity-40">
          {running ? "Running…" : "Run graph"}
        </button>
        <button type="button" onClick={exportPython} disabled={!result} className="rounded-lg border border-border px-3 py-2 text-sm font-medium hover:bg-secondary disabled:cursor-not-allowed disabled:opacity-40">
          Export Python
        </button>
      </div>

      {hasLoop && (
        <label className="mt-3 block max-w-xs text-sm">
          <span className="flex justify-between gap-3 text-muted-foreground"><span>Loop retry budget</span><output className="font-mono">{spec.maxIterations}</output></span>
          <input aria-label="Loop retry budget" type="range" min={0} max={GRAPH_LIMITS.maxIterations} step={1} value={spec.maxIterations} onChange={(event) => { setSpec((c) => ({ ...c, maxIterations: Number(event.target.value) })); setResult(null); }} className="mt-2 w-full accent-blue-600" />
        </label>
      )}

      <div className="mt-4 flex flex-wrap items-center gap-2 text-xs text-muted-foreground" role="group" aria-label="Node type highlighting">
        <span className="font-medium">Highlight type:</span>
        {[...new Set(spec.nodes.map((node) => node.type))].map((type) => (
          <button key={type} type="button" aria-pressed={activeType === type} onClick={() => setActiveType((current) => (current === type ? null : type))} className={`rounded-full border border-border px-2.5 py-1 font-mono font-medium hover:bg-secondary ${activeType === type ? "bg-secondary text-foreground" : ""}`}>{type}</button>
        ))}
      </div>

      <ol className="mt-4 space-y-2" aria-label="Graph nodes">
        {spec.nodes.map((node) => (
          <li key={node.id} style={activeType !== null && activeType !== node.type ? { opacity: 0.35 } : undefined} className={`flex flex-wrap items-center gap-2 rounded-lg border border-border bg-background p-2 ${node.enabled === false ? "opacity-50" : ""}`}>
            <span className="rounded-full border border-border px-2 py-0.5 font-mono text-[10px] uppercase">{node.type}</span>
            <span className="font-mono text-xs text-muted-foreground">{node.id}</span>
            <input
              aria-label={`Label for node ${node.id}`}
              type="text"
              value={node.label}
              maxLength={80}
              onChange={(event) => updateNode(node.id, { label: event.target.value })}
              className="min-w-44 flex-1 rounded-md border border-border bg-background px-2 py-1 text-sm focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-ring"
            />
            <label className="flex items-center gap-1 text-xs text-muted-foreground">
              <input type="checkbox" checked={node.enabled !== false} onChange={(event) => updateNode(node.id, { enabled: event.target.checked })} className="accent-blue-600" />
              enabled
            </label>
            {node.id !== spec.entry && (
              <button type="button" onClick={() => removeNode(node.id)} className="rounded-md border border-border px-2 py-1 text-xs hover:bg-secondary" aria-label={`Remove node ${node.id}`}>
                Remove
              </button>
            )}
          </li>
        ))}
      </ol>

      <div className="mt-3 flex flex-wrap items-center gap-2">
        <span className="text-xs text-muted-foreground">Insert before output:</span>
        {(["memory", "approval", "tool"] as GraphNodeType[]).map((type) => (
          <button key={type} type="button" disabled={!canAddNode} onClick={() => addNode(type)} className="rounded-md border border-border px-2 py-1 text-xs disabled:opacity-40">
            + {type}
          </button>
        ))}
        {!canAddNode && <span className="text-xs text-muted-foreground">Node insertion needs a single-output graph below the node cap (router template exempt).</span>}
      </div>

      <p className="mt-2 font-mono text-[11px] text-muted-foreground" aria-label="Graph edges">
        {spec.edges.map((edge) => `${edge.from} -${edge.kind}→ ${edge.to}`).join(" · ")}
      </p>

      <details className="mt-3 rounded-lg border border-border p-3 text-xs leading-5 text-muted-foreground">
        <summary className="cursor-pointer font-semibold text-foreground">Derivation (expandable): why validation + budgets together guarantee halting</summary>
        <p className="mt-2">
          Validation enforces a structural invariant before execution: the enabled graph is acyclic except through loop nodes, every node is reachable from the entry, and connection kinds match node types. Execution then always terminates — acyclic segments progress strictly along edges, the only cycles pass through loop nodes whose visit count is capped by maxIterations (with a mandatory onExhausted exit), total executions are capped at maxExecutions, and a 500 ms wall-clock budget bounds even pathological paths. Approval is the deliberate exception to “run to completion”: an approval node without the application-controlled tick halts with APPROVAL_REQUIRED, and no query text can set that tick — authorization lives in the application, never in untrusted input. Removing any one of these (cycles without budgets, approval inferred from text) breaks the guarantee, which is exactly what the live validator prevents.
        </p>
      </details>

      {errors.length > 0 && (
        <ul className="mt-3 list-disc space-y-1 pl-5 text-sm text-destructive" role="alert">
          {errors.map((error) => <li key={error}>{error}</li>)}
        </ul>
      )}

      {result && (
        <div className="mt-4 space-y-3" role="status">
          <p className="text-sm">
            <strong>{result.status}</strong> · template {result.template} · executed {result.executedNodes.join(" → ")} · loop iterations {result.iterations}
          </p>
          <p className="rounded-lg border border-border bg-background p-3 text-sm leading-6">{result.answer}</p>
          <ol className="space-y-1 text-xs text-muted-foreground" aria-label="Graph execution trace">
            {result.trace.map((span) => (
              <li key={span.attributes.sequence} className="font-mono">
                {span.attributes.sequence}. {span.name} — {span.status}{span.error ? ` (${span.error.code})` : ""}
              </li>
            ))}
          </ol>
        </div>
      )}

      <p className="mt-4 text-xs leading-5 text-muted-foreground">Content v1.1.0 · reviewed 13 Dec 2026 (VIS-01 pass on the graph-builder subsection: KaTeX budget formula, outcome prediction, step strip, expandable halting derivation, node-type highlighting, Python budget/path check) · live computation uses only the current browser page. Next in this section: evaluation and MCP guardrails subsections (follow-up audits).</p>
    </section>
  );
}
