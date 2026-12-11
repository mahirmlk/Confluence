"use client";

import { useMemo, useState } from "react";
import {
  GRAPH_LIMITS,
  GRAPH_TEMPLATES,
  runWorkflowGraph,
  validateGraph,
  type GraphNodeType,
  type GraphRunResult,
  type WorkflowGraphSpec,
} from "@/lib/agents/workflow-graph";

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

  function singleToolTemplate(): WorkflowGraphSpec {
    return GRAPH_TEMPLATES[0].build();
  }

  const errors = useMemo(() => validateGraph(spec), [spec]);
  const outputNodes = spec.nodes.filter((n) => n.type === "output" && n.enabled !== false);
  const hasLoop = spec.nodes.some((n) => n.type === "loop" && n.enabled !== false);
  const hasApproval = spec.nodes.some((n) => n.type === "approval" && n.enabled !== false);
  const canAddNode = outputNodes.length === 1 && spec.nodes.length < GRAPH_LIMITS.maxNodes;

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
      </div>

      {hasLoop && (
        <label className="mt-3 block max-w-xs text-sm">
          <span className="flex justify-between gap-3 text-muted-foreground"><span>Loop retry budget</span><output className="font-mono">{spec.maxIterations}</output></span>
          <input aria-label="Loop retry budget" type="range" min={0} max={GRAPH_LIMITS.maxIterations} step={1} value={spec.maxIterations} onChange={(event) => { setSpec((c) => ({ ...c, maxIterations: Number(event.target.value) })); setResult(null); }} className="mt-2 w-full accent-blue-600" />
        </label>
      )}

      <ol className="mt-4 space-y-2" aria-label="Graph nodes">
        {spec.nodes.map((node) => (
          <li key={node.id} className={`flex flex-wrap items-center gap-2 rounded-lg border border-border bg-background p-2 ${node.enabled === false ? "opacity-50" : ""}`}>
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
    </section>
  );
}
