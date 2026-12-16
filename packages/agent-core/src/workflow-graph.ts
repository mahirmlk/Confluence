import {
  lookupCuratedRecord,
  validateQuery,
  WorkflowInputError,
  type Evidence,
  type TraceSpan,
  type WorkflowResult,
} from "./workflow.ts";

/**
 * Editable typed workflow graphs over the bounded local engine.
 *
 * A graph is plain data (nodes + edges) the UI can edit: labels, node
 * enable/disable, add/remove within validation limits. Execution is a
 * deterministic traversal using the same curated lookup and trace schema
 * as the fixed workflow — no model calls, no arbitrary code, budgets
 * enforced (node/edge caps, loop iteration cap, step cap, deadline).
 * Cycles are legal only through loop nodes, whose retry budget is the
 * graph's maxIterations; approval nodes halt unless explicitly approved.
 */

export const GRAPH_LIMITS = Object.freeze({
  maxNodes: 10,
  maxEdges: 14,
  maxIterations: 3,
  maxExecutions: 24,
  maxDepth: 8,
});

export type GraphNodeType = "prompt" | "tool" | "condition" | "memory" | "approval" | "loop" | "output";
export type GraphEdgeKind = "next" | "onFound" | "onMissing" | "onRetry" | "onExhausted";

export interface GraphNode {
  id: string;
  type: GraphNodeType;
  label: string;
  enabled?: boolean;
}

export interface GraphEdge {
  from: string;
  to: string;
  kind: GraphEdgeKind;
}

export interface WorkflowGraphSpec {
  template: string;
  entry: string;
  maxIterations: number;
  nodes: GraphNode[];
  edges: GraphEdge[];
}

const NODE_TYPES: readonly GraphNodeType[] = ["prompt", "tool", "condition", "memory", "approval", "loop", "output"];

/** Allowed (fromType, kind) -> toTypes transitions. Output is terminal. */
const TRANSITIONS: Record<GraphNodeType, Partial<Record<GraphEdgeKind, GraphNodeType[]>>> = {
  prompt: { next: ["tool", "memory", "condition", "output", "approval", "loop"] },
  tool: { next: ["condition", "output", "memory", "loop"] },
  condition: { onFound: ["output", "tool", "memory"], onMissing: ["output", "tool", "loop"], onRetry: ["loop"] },
  memory: { next: ["tool", "condition", "output", "approval", "prompt"] },
  approval: { next: ["tool", "output", "condition", "memory", "prompt"] },
  loop: { next: ["tool"], onExhausted: ["output"] },
  output: {},
};

export function singleToolLookupTemplate(): WorkflowGraphSpec {
  return {
    template: "single-tool-lookup",
    entry: "prompt",
    maxIterations: 1,
    nodes: [
      { id: "prompt", type: "prompt", label: "Normalize the question" },
      { id: "tool", type: "tool", label: "Lookup curated record" },
      { id: "output", type: "output", label: "Format answer" },
    ],
    edges: [
      { from: "prompt", to: "tool", kind: "next" },
      { from: "tool", to: "output", kind: "next" },
    ],
  };
}

export function routerTemplate(): WorkflowGraphSpec {
  return {
    template: "router",
    entry: "prompt",
    maxIterations: 1,
    nodes: [
      { id: "prompt", type: "prompt", label: "Normalize the question" },
      { id: "tool", type: "tool", label: "Lookup curated record" },
      { id: "condition", type: "condition", label: "Evidence found?" },
      { id: "output-found", type: "output", label: "Answer from evidence" },
      { id: "output-missing", type: "output", label: "Refuse without evidence" },
    ],
    edges: [
      { from: "prompt", to: "tool", kind: "next" },
      { from: "tool", to: "condition", kind: "next" },
      { from: "condition", to: "output-found", kind: "onFound" },
      { from: "condition", to: "output-missing", kind: "onMissing" },
    ],
  };
}

export function planExecuteTemplate(): WorkflowGraphSpec {
  return {
    template: "plan-execute",
    entry: "prompt",
    maxIterations: 1,
    nodes: [
      { id: "prompt", type: "prompt", label: "Plan: normalize + frame the question" },
      { id: "memory", type: "memory", label: "Working memory: carry the plan" },
      { id: "tool", type: "tool", label: "Lookup curated record" },
      { id: "condition", type: "condition", label: "Evidence found?" },
      { id: "output", type: "output", label: "Format answer" },
    ],
    edges: [
      { from: "prompt", to: "memory", kind: "next" },
      { from: "memory", to: "tool", kind: "next" },
      { from: "tool", to: "condition", kind: "next" },
      { from: "condition", to: "output", kind: "onFound" },
      { from: "condition", to: "output", kind: "onMissing" },
    ],
  };
}

export function evaluatorRetryTemplate(): WorkflowGraphSpec {
  return {
    template: "evaluator-retry",
    entry: "prompt",
    maxIterations: 2,
    nodes: [
      { id: "prompt", type: "prompt", label: "Normalize the question" },
      { id: "loop", type: "loop", label: "Retry loop (bounded)" },
      { id: "tool", type: "tool", label: "Lookup curated record" },
      { id: "condition", type: "condition", label: "Evidence sufficient?" },
      { id: "output", type: "output", label: "Format answer / refusal" },
    ],
    edges: [
      { from: "prompt", to: "loop", kind: "next" },
      { from: "loop", to: "tool", kind: "next" },
      { from: "tool", to: "condition", kind: "next" },
      { from: "condition", to: "loop", kind: "onRetry" },
      { from: "condition", to: "output", kind: "onFound" },
      { from: "loop", to: "output", kind: "onExhausted" },
    ],
  };
}

export const GRAPH_TEMPLATES = Object.freeze([
  { id: "single-tool-lookup", label: "Single tool lookup", build: singleToolLookupTemplate },
  { id: "router", label: "Router (found / missing)", build: routerTemplate },
  { id: "plan-execute", label: "Plan → memory → execute", build: planExecuteTemplate },
  { id: "evaluator-retry", label: "Evaluator retry loop", build: evaluatorRetryTemplate },
] as const);

function enabledNodes(spec: WorkflowGraphSpec): GraphNode[] {
  return spec.nodes.filter((node) => node.enabled !== false);
}

export function validateGraph(spec: WorkflowGraphSpec): string[] {
  const errors: string[] = [];
  if (!spec || typeof spec !== "object" || !Array.isArray(spec.nodes) || !Array.isArray(spec.edges)) {
    return ["Graph spec needs nodes and edges arrays."];
  }
  if (!Number.isInteger(spec.maxIterations) || spec.maxIterations < 0 || spec.maxIterations > GRAPH_LIMITS.maxIterations) {
    errors.push(`Loop budget must be an integer from 0 to ${GRAPH_LIMITS.maxIterations}.`);
  }
  const nodes = enabledNodes(spec);
  if (nodes.length === 0 || nodes.length > GRAPH_LIMITS.maxNodes) errors.push(`Graph needs 1-${GRAPH_LIMITS.maxNodes} enabled nodes.`);
  if (spec.edges.length > GRAPH_LIMITS.maxEdges) errors.push(`Graph exceeds its ${GRAPH_LIMITS.maxEdges}-edge budget.`);
  const byId = new Map<string, GraphNode>();
  for (const node of nodes) {
    if (!node.id || byId.has(node.id)) errors.push(`Duplicate or missing node id "${node.id}".`);
    byId.set(node.id, node);
    if (!NODE_TYPES.includes(node.type)) errors.push(`Node ${node.id} has an unknown type "${String(node.type)}".`);
    if (typeof node.label !== "string" || node.label.length === 0 || node.label.length > 80) {
      errors.push(`Node ${node.id} label must be 1-80 characters.`);
    }
  }
  const entry = byId.get(spec.entry);
  if (!entry) errors.push("Entry node must be an enabled graph node.");
  else if (entry.type === "output" || entry.type === "condition" || entry.type === "loop") {
    errors.push("Entry node must be a prompt, tool, memory, or approval node.");
  }
  if (!nodes.some((node) => node.type === "output")) errors.push("Graph needs at least one enabled output node.");

  const enabledEdges = spec.edges.filter((edge) => byId.has(edge.from) && byId.has(edge.to));
  if (enabledEdges.length !== spec.edges.filter((e) => byId.has(e.from) || byId.has(e.to)).length) {
    // Edges touching disabled nodes are ignored by execution; flag only dangling ids.
    for (const edge of spec.edges) {
      if (!spec.nodes.some((n) => n.id === edge.from) || !spec.nodes.some((n) => n.id === edge.to)) {
        errors.push(`Edge ${edge.from} -> ${edge.to} references an unknown node.`);
      }
    }
  }
  for (const edge of enabledEdges) {
    const from = byId.get(edge.from)!;
    const allowed = TRANSITIONS[from.type]?.[edge.kind] ?? [];
    if (!allowed.includes(byId.get(edge.to)!.type)) {
      errors.push(`Incompatible connection: ${from.type} -${edge.kind}-> ${byId.get(edge.to)!.type} (node ${edge.from} -> ${edge.to}).`);
    }
  }

  // Reachability from entry over enabled edges.
  if (entry) {
    const adjacency = new Map<string, string[]>();
    for (const edge of enabledEdges) adjacency.set(edge.from, [...(adjacency.get(edge.from) ?? []), edge.to]);
    const seen = new Set<string>([entry.id]);
    const stack = [entry.id];
    while (stack.length) {
      const current = stack.pop()!;
      for (const next of adjacency.get(current) ?? []) {
        if (!seen.has(next)) { seen.add(next); stack.push(next); }
      }
    }
    for (const node of nodes) if (!seen.has(node.id)) errors.push(`Node ${node.id} is unreachable from the entry.`);
    if (!nodes.some((node) => node.type === "output" && seen.has(node.id))) errors.push("No output node is reachable from the entry.");

    // Cycles are legal only through loop nodes: strip edges touching a loop
    // node on either end, then the remaining graph must be acyclic.
    const loopIds = new Set(nodes.filter((n) => n.type === "loop").map((n) => n.id));
    const dagEdges = enabledEdges.filter((e) => !loopIds.has(e.from) && !loopIds.has(e.to));
    const dagAdjacency = new Map<string, string[]>();
    for (const edge of dagEdges) dagAdjacency.set(edge.from, [...(dagAdjacency.get(edge.from) ?? []), edge.to]);
    const state = new Map<string, "visiting" | "done">();
    const visit = (id: string, depth: number): boolean => {
      if (depth > GRAPH_LIMITS.maxDepth) { errors.push("Graph depth exceeds its budget."); return false; }
      if (state.get(id) === "visiting") { errors.push("Graph contains a cycle outside a loop node."); return false; }
      if (state.get(id) === "done") return true;
      state.set(id, "visiting");
      for (const next of dagAdjacency.get(id) ?? []) visit(next, depth + 1);
      state.set(id, "done");
      return true;
    };
    visit(entry.id, 0);
  }
  return [...new Set(errors)];
}

export interface GraphRunResult extends WorkflowResult {
  template: string;
  iterations: number;
  executedNodes: string[];
}

function nextEdge(spec: WorkflowGraphSpec, fromId: string, kind: GraphEdgeKind): GraphEdge | undefined {
  const enabled = new Set(enabledNodes(spec).map((n) => n.id));
  return spec.edges.find((edge) => edge.from === fromId && edge.kind === kind && enabled.has(edge.to));
}

/**
 * Deterministic graph execution over the curated lookup. Mirrors the fixed
 * workflow's trace schema and budgets; loop retries re-query with the
 * first three query terms (broadening is recorded in the span input).
 */
export async function runWorkflowGraph(
  spec: WorkflowGraphSpec,
  rawQuery: unknown,
  options: { signal?: AbortSignal; now?: () => number; runId?: string; approved?: boolean } = {},
): Promise<GraphRunResult> {
  const now = options.now ?? (() => performance.now());
  const started = now();
  const runId = options.runId ?? `graph-${Date.now().toString(36)}`;
  const fail = (message: string, trace: TraceSpan[], evidence: Evidence | null = null): GraphRunResult => ({
    status: options.signal?.aborted ? "cancelled" : "failed",
    runId,
    answer: message,
    evidence,
    trace,
    durationMs: Math.max(0, now() - started),
    provenance: "deterministic-local-simulation",
    template: spec?.template ?? "unknown",
    iterations: 0,
    executedNodes: trace.map((s) => s.spanId),
  });

  const trace: TraceSpan[] = [];
  let sequence = 0;
  const appendSpan = (node: GraphNode, parentId: string | null, kind: TraceSpan["spanKind"], input: unknown, output: unknown, status: TraceSpan["status"] = "ok", error?: TraceSpan["error"]) => {
    sequence += 1;
    trace.push({
      schemaVersion: 1,
      spanId: node.id,
      parentSpanId: parentId,
      name: `${node.type}:${node.label}`,
      spanKind: kind,
      status,
      startedAtMs: now(),
      durationMs: 0,
      input,
      ...(output !== undefined ? { output } : {}),
      ...(error ? { error } : {}),
      attributes: { sequence, ...(node.type === "tool" ? { permission: "read-only local", sideEffects: "none" } : {}) },
    });
    if (JSON.stringify(trace).length > 24_000) throw new Error("Trace exceeded its storage budget.");
  };

  try {
    const query = validateQuery(rawQuery);
    const errors = validateGraph(spec);
    if (errors.length > 0) throw new WorkflowInputError(errors.join(" "));
    const byId = new Map(enabledNodes(spec).map((n) => [n.id, n]));
    let current = byId.get(spec.entry)!;
    let parentId: string | null = null;
    let normalized = query.toLocaleLowerCase();
    let evidence: Evidence | null = null;
    let executions = 0;
    let iterations = 0;
    const loopVisits = new Map<string, number>();

    while (current) {
      if (options.signal?.aborted) throw new DOMException("Workflow cancelled.", "AbortError");
      if (now() - started >= 500) throw new Error("Workflow reached its local time budget.");
      executions += 1;
      if (executions > GRAPH_LIMITS.maxExecutions) throw new Error("Graph exceeded its execution budget.");

      if (current.type === "loop") {
        const visits = (loopVisits.get(current.id) ?? 0) + 1;
        loopVisits.set(current.id, visits);
        iterations = Math.max(iterations, visits - 1);
        appendSpan(current, parentId, "CHAIN", { visit: visits }, { visit: visits });
        // Visit 1 is the initial pass; visits beyond 1 + maxIterations are exhausted.
        const exhausted = visits - 1 > spec.maxIterations;
        const edge = exhausted
          ? nextEdge(spec, current.id, "onExhausted")
          : nextEdge(spec, current.id, "next");
        if (!edge) throw new WorkflowInputError(exhausted ? "Loop exhausted without an onExhausted output." : "Loop has no next connection.");
        parentId = current.id;
        current = byId.get(edge.to)!;
        continue;
      }
      if (current.type === "prompt") {
        normalized = query.toLocaleLowerCase();
        appendSpan(current, parentId, "CHAIN", { query }, { normalized });
      } else if (current.type === "memory") {
        appendSpan(current, parentId, "CHAIN", { topic: normalized }, { topic: normalized });
      } else if (current.type === "approval") {
        if (!options.approved) {
          appendSpan(current, parentId, "CHAIN", { approved: false }, undefined, "error", { code: "APPROVAL_REQUIRED", message: "Human approval is required before proceeding." });
          return fail("Stopped at the approval node: human approval was not granted in this run.", trace, evidence);
        }
        appendSpan(current, parentId, "CHAIN", { approved: true }, { approved: true });
      } else if (current.type === "tool") {
        const attempt = loopVisits.size > 0 ? Math.max(0, ...[...loopVisits.values()]) - 1 : 0;
        const topic = attempt > 0 ? normalized.split(/\s+/).filter(Boolean).slice(0, 3).join(" ") : normalized;
        evidence = lookupCuratedRecord(topic);
        appendSpan(current, parentId, "TOOL", { topic, attempt }, { found: Boolean(evidence), evidenceId: evidence?.id ?? null });
      } else if (current.type === "condition") {
        appendSpan(current, parentId, "ROUTER", { found: Boolean(evidence) }, { route: evidence ? "onFound" : "onMissing" });
        // Retry templates route misses through the loop node via onRetry when
        // no direct onMissing edge exists; the loop applies the iteration budget.
        const edge = evidence
          ? nextEdge(spec, current.id, "onFound")
          : (nextEdge(spec, current.id, "onMissing") ?? nextEdge(spec, current.id, "onRetry"));
        if (!edge) throw new WorkflowInputError(`Condition has no ${evidence ? "onFound" : "onMissing"} connection.`);
        parentId = current.id;
        current = byId.get(edge.to)!;
        continue;
      } else if (current.type === "output") {
        const answer = evidence
          ? evidence.excerpt
          : "No matching item exists in the small local teaching catalog. Try asking about traces, permissions, or bounded workflows.";
        appendSpan(current, parentId, "OUTPUT", { found: Boolean(evidence) }, { answer });
        return {
          status: "succeeded",
          runId,
          answer,
          evidence,
          trace,
          durationMs: Math.max(0, now() - started),
          provenance: "deterministic-local-simulation",
          template: spec.template,
          iterations,
          executedNodes: trace.map((s) => s.spanId),
        };
      }

      const edge = nextEdge(spec, current.id, "next");
      if (!edge) throw new WorkflowInputError(`Node ${current.id} has no next connection.`);
      parentId = current.id;
      current = byId.get(edge.to)!;
    }
    throw new WorkflowInputError("Graph execution ended without reaching an output node.");
  } catch (error) {
    const message = error instanceof Error ? error.message : "Graph execution failed safely.";
    return fail(options.signal?.aborted ? "Run cancelled before any later step could execute." : message, trace);
  }
}
