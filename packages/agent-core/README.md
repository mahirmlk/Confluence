# @confluence/agent-core

The bounded deterministic agent engine: the fixed typed workflow
(normalize → lookup → route → format with trace/replay), the editable
workflow-graph builder and executor (templates, live validation,
approval gates, bounded retry loops), the fixed agent evaluation
suite runner, the MCP-shaped guardrail sandbox policy core, and
the strict guardrails session command/snapshot contract validators,
and the serialized guardrails session coordinator (with its worker
entrypoints).

## Boundary

- **Owns**: `src/workflow.ts`, `src/workflow-graph.ts`,
  `src/evaluation.ts`, `src/guardrails.ts`,
  `src/guardrails-contract.ts`, `src/guardrails-session.ts` — pure
  deterministic execution over curated local records. No DOM, no
  workers spawned at import, no model calls, no network.
  `guardrails-contract.ts` imports the lab registry from
  `@confluence/module-registry`; the session coordinator imports
  compute-core/schemas the same way; the sync script rewrites those
  specifiers to frontend forms on copy. The three worker
  entrypoints (`agent.worker.ts`, `evaluation.worker.ts`,
  `guardrails.worker.ts`) are synced as entrypoint sources (not
  exported package API — pages load them by URL).
- **Does not own**: UI. Wire-compatible MCP transport also remains
  future work — the guardrails core here is explicitly an in-memory
  policy sandbox, labeled as such in the lab.

## Consumption

This package is the source of truth and the only copy: the frontend
imports it via `@confluence/agent-core` workspace specifiers (pnpm
Phase 3 retired the transitional sync-copy machinery — copies,
sync scripts, and parity tests — for this package).
