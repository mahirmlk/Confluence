export const WORKFLOW_LIMITS = Object.freeze({
  maxInputChars: 180,
  maxSteps: 8,
  maxDepth: 4,
  maxIterations: 1,
  maxDurationMs: 500,
  maxTraceBytes: 24_000,
});

export type LookupArgs = { topic: string };
export type Evidence = { id: string; title: string; excerpt: string; source: "curated-local" };
export type WorkflowResult = {
  status: "succeeded" | "failed" | "cancelled";
  runId: string;
  answer: string;
  evidence: Evidence | null;
  trace: TraceSpan[];
  durationMs: number;
  provenance: "deterministic-local-simulation";
};

/** Stable internal adapter follows OpenInference/OpenTelemetry span concepts. */
export type TraceSpan = {
  schemaVersion: 1;
  spanId: string;
  parentSpanId: string | null;
  name: string;
  spanKind: "CHAIN" | "TOOL" | "ROUTER" | "OUTPUT";
  status: "ok" | "error" | "cancelled";
  startedAtMs: number;
  durationMs: number;
  input: unknown;
  output?: unknown;
  error?: { code: string; message: string };
  attributes: { permission?: string; sideEffects?: string; sequence: number };
};

type Operation = "normalize_query" | "lookup_curated_record" | "route_on_evidence" | "format_answer";
type WorkflowNode = { id: string; operation: Operation; parent: string | null; depth: number; inputSchema: "query" | "normalized-query" | "evidence-or-null" | "route"; outputSchema: "normalized-query" | "evidence-or-null" | "route" | "answer" };
const OPERATION_CONTRACTS: Record<Operation, { input: WorkflowNode["inputSchema"]; output: WorkflowNode["outputSchema"] }> = {
  normalize_query: { input: "query", output: "normalized-query" },
  lookup_curated_record: { input: "normalized-query", output: "evidence-or-null" },
  route_on_evidence: { input: "evidence-or-null", output: "route" },
  format_answer: { input: "route", output: "answer" },
};

// This data is synthetic teaching material. Query content is matched locally and never interpreted as instructions.
const RECORDS: readonly Evidence[] = [
  { id: "local-01", title: "What a workflow trace records", excerpt: "A trace records observable steps, tool inputs and outputs, timing, and status. It does not reveal hidden model reasoning.", source: "curated-local" },
  { id: "local-02", title: "Why tool permissions are fixed", excerpt: "A tool's permission is configured by the application. Text found in a query or document cannot grant additional access.", source: "curated-local" },
  { id: "local-03", title: "How bounded workflows stop", excerpt: "A workflow uses a fixed step budget, input limits, a deadline, and cancellation checks to bound local work.", source: "curated-local" },
];

const WORKFLOW: readonly WorkflowNode[] = [
  { id: "query", operation: "normalize_query", parent: null, depth: 0, inputSchema: "query", outputSchema: "normalized-query" },
  { id: "lookup", operation: "lookup_curated_record", parent: "query", depth: 1, inputSchema: "normalized-query", outputSchema: "evidence-or-null" },
  { id: "route", operation: "route_on_evidence", parent: "lookup", depth: 2, inputSchema: "evidence-or-null", outputSchema: "route" },
  { id: "answer", operation: "format_answer", parent: "route", depth: 3, inputSchema: "route", outputSchema: "answer" },
];

export class WorkflowInputError extends Error {
  readonly code = "INVALID_ARGUMENT";
  constructor(message: string) { super(message); this.name = "WorkflowInputError"; }
}

export function validateQuery(value: unknown): string {
  if (typeof value !== "string") throw new WorkflowInputError("Query must be text.");
  const query = value.trim();
  if (!query) throw new WorkflowInputError("Enter a question before running the workflow.");
  if (query.length > WORKFLOW_LIMITS.maxInputChars) throw new WorkflowInputError(`Query is limited to ${WORKFLOW_LIMITS.maxInputChars} characters.`);
  return query;
}

/** Strict JSON-like validation; rejects extra fields and excessive nesting before tool dispatch. */
export function validateLookupArgs(value: unknown): LookupArgs {
  if (!value || typeof value !== "object" || Array.isArray(value)) throw new WorkflowInputError("Lookup arguments must be an object.");
  const record = value as Record<string, unknown>;
  if (Object.keys(record).length !== 1 || typeof record.topic !== "string") throw new WorkflowInputError("Lookup accepts exactly one string field: topic.");
  if (record.topic.length > 100) throw new WorkflowInputError("Lookup topic is limited to 100 characters.");
  return { topic: record.topic };
}

export function validateWorkflow(nodes: readonly WorkflowNode[] = WORKFLOW): void {
  if (nodes.length === 0 || nodes.length > WORKFLOW_LIMITS.maxSteps) throw new WorkflowInputError("Workflow exceeds its step budget.");
  const ids = new Set<string>();
  const roots = nodes.filter((node) => node.parent === null);
  if (roots.length !== 1) throw new WorkflowInputError("Workflow must have exactly one root node.");
  for (const node of nodes) {
    if (ids.has(node.id)) throw new WorkflowInputError("Workflow node identifiers must be unique.");
    ids.add(node.id);
    if (node.depth < 0 || node.depth > WORKFLOW_LIMITS.maxDepth) throw new WorkflowInputError("Workflow exceeds its depth budget.");
    if (!(node.operation in OPERATION_CONTRACTS)) throw new WorkflowInputError("Workflow operation is not allowlisted.");
    const contract = OPERATION_CONTRACTS[node.operation];
    if (contract.input !== node.inputSchema || contract.output !== node.outputSchema) throw new WorkflowInputError("Node schemas do not match the registered operation contract.");
  }
  for (const node of nodes) {
    if (node.parent && !ids.has(node.parent)) throw new WorkflowInputError("Workflow has a missing parent.");
    if (node.parent) {
      const parent = nodes.find((candidate) => candidate.id === node.parent);
      if (parent?.outputSchema !== node.inputSchema) throw new WorkflowInputError("Workflow connection has incompatible input and output schemas.");
      if (node.depth !== parent.depth + 1) throw new WorkflowInputError("Workflow node depth does not match its parent connection.");
    }
  }
  // Each supported operation has one linear transition; parent links must form an acyclic chain.
  for (const node of nodes) {
    const visited = new Set<string>([node.id]);
    let parent = node.parent;
    while (parent) {
      if (visited.has(parent)) throw new WorkflowInputError("Workflow contains a cycle.");
      visited.add(parent);
      parent = nodes.find((candidate) => candidate.id === parent)?.parent ?? null;
    }
  }
}

/** Shared curated lookup used by both the fixed workflow and the graph builder. */
export function lookupCuratedRecord(topic: string): Evidence | null {
  const args = validateLookupArgs({ topic });
  return matchRecord(args.topic);
}

function matchRecord(query: string): Evidence | null {
  const terms = query.toLocaleLowerCase().split(/[^a-z0-9]+/).filter(Boolean);
  const scored = RECORDS.map((record) => {
    const text = `${record.title} ${record.excerpt}`.toLocaleLowerCase();
    const score = terms.reduce((sum, term) => sum + (text.includes(term) ? 1 : 0), 0);
    return { record, score };
  }).sort((a, b) => b.score - a.score || a.record.id.localeCompare(b.record.id));
  return scored[0]?.score ? scored[0].record : null;
}

export async function runAgentWorkflow(
  rawQuery: unknown,
  options: { signal?: AbortSignal; now?: () => number; onToolCall?: (toolId: string) => void; runId?: string } = {},
): Promise<WorkflowResult> {
  const started = options.now?.() ?? performance.now();
  const runId = options.runId ?? `local-${Date.now().toString(36)}`;
  const now = options.now ?? (() => performance.now());
  const query = validateQuery(rawQuery);
  validateWorkflow();
  const trace: TraceSpan[] = [];
  const append = (span: TraceSpan) => {
    trace.push(span);
    if (JSON.stringify(trace).length > WORKFLOW_LIMITS.maxTraceBytes) throw new Error("Trace exceeded its storage budget.");
  };
  const step = async <T>(node: WorkflowNode, input: unknown, execute: () => T | Promise<T>): Promise<T> => {
    if (options.signal?.aborted) throw new DOMException("Workflow cancelled.", "AbortError");
    if (now() - started >= WORKFLOW_LIMITS.maxDurationMs) throw new Error("Workflow reached its local time budget.");
    const spanStarted = now();
    try {
      const output = await execute();
      append({ schemaVersion: 1, spanId: node.id, parentSpanId: node.parent, name: node.operation, spanKind: node.operation === "lookup_curated_record" ? "TOOL" : node.operation === "route_on_evidence" ? "ROUTER" : node.operation === "format_answer" ? "OUTPUT" : "CHAIN", status: "ok", startedAtMs: spanStarted, durationMs: Math.max(0, now() - spanStarted), input, output, attributes: { sequence: trace.length + 1, ...(node.operation === "lookup_curated_record" ? { permission: "read-only local", sideEffects: "none" } : {}) } });
      return output;
    } catch (error) {
      append({ schemaVersion: 1, spanId: node.id, parentSpanId: node.parent, name: node.operation, spanKind: node.operation === "lookup_curated_record" ? "TOOL" : "CHAIN", status: options.signal?.aborted ? "cancelled" : "error", startedAtMs: spanStarted, durationMs: Math.max(0, now() - spanStarted), input, error: { code: error instanceof WorkflowInputError ? error.code : options.signal?.aborted ? "CANCELLED" : "STEP_FAILED", message: error instanceof Error ? error.message : "Step failed safely." }, attributes: { sequence: trace.length + 1, ...(node.operation === "lookup_curated_record" ? { permission: "read-only local", sideEffects: "none" } : {}) } });
      throw error;
    }
  };

  try {
    const normalized = await step(WORKFLOW[0], { query }, () => query.toLocaleLowerCase());
    const evidence = await step(WORKFLOW[1], { topic: normalized }, () => {
      options.onToolCall?.("curated-knowledge-lookup");
      return lookupCuratedRecord(normalized);
    });
    const route = await step(WORKFLOW[2], { found: Boolean(evidence) }, () => evidence ? "evidence-found" : "no-match");
    const answer = await step(WORKFLOW[3], { route }, () => evidence ? evidence.excerpt : "No matching item exists in the small local teaching catalog. Try asking about traces, permissions, or bounded workflows.");
    return { status: "succeeded", runId, answer, evidence, trace, durationMs: Math.max(0, now() - started), provenance: "deterministic-local-simulation" };
  } catch (error) {
    const cancelled = options.signal?.aborted;
    return { status: cancelled ? "cancelled" : "failed", runId, answer: cancelled ? "Run cancelled before any later step could execute." : error instanceof Error ? error.message : "Workflow failed safely.", evidence: null, trace, durationMs: Math.max(0, now() - started), provenance: "deterministic-local-simulation" };
  }
}

/** Replay only consumes the stored trace and selected index; it never invokes a tool. */
export function replayAt(result: WorkflowResult, selectedSequence: number): TraceSpan | null {
  if (!Number.isInteger(selectedSequence) || selectedSequence < 1) return null;
  return result.trace.find((span) => span.attributes.sequence === selectedSequence) ?? null;
}

export function getWorkflowDefinition(): ReadonlyArray<Pick<WorkflowNode, "id" | "operation" | "parent" | "depth">> {
  return WORKFLOW.map(({ id, operation, parent, depth }) => ({ id, operation, parent, depth }));
}
