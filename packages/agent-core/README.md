# @confluence/agent-core

The bounded deterministic agent engine: the fixed typed workflow
(normalize → lookup → route → format with trace/replay), the editable
workflow-graph builder and executor (templates, live validation,
approval gates, bounded retry loops), the fixed agent evaluation
suite runner, the MCP-shaped guardrail sandbox policy core, and
the strict guardrails session command/snapshot contract validators.

## Boundary

- **Owns**: `src/workflow.ts`, `src/workflow-graph.ts`,
  `src/evaluation.ts`, `src/guardrails.ts`,
  `src/guardrails-contract.ts` — pure deterministic execution over
  curated local records. No DOM, no workers, no model calls, no
  network. `guardrails-contract.ts` imports the lab registry from
  `@confluence/module-registry`; the sync script rewrites that
  specifier to the frontend shim on copy.
- **Does not own** (yet): worker entrypoints (`agent.worker.ts`,
  `evaluation.worker.ts`, `guardrails.worker.ts`), the guardrails
  session/coordinator (`guardrails-session.ts`, which depends on the
  frontend compute registry), and UI. Those stay frontend-side until
  a later extraction defines their transport boundary. Wire-compatible
  MCP transport also remains future work — the guardrails core here is
  explicitly an in-memory policy sandbox, labeled as such in the lab.

## Consumption (transition mechanism)

Same gradual pattern as `@confluence/evaluation-core` and
`@confluence/retrieval-core`: this package is the source of truth;
`scripts/sync-agent-core.cjs` copies sources into
`frontend/src/lib/agents/` (wired into frontend
`predev`/`prebuild`/`prestart`), and parity tests fail on drift.
When the pnpm workspace migration lands, imports switch to package
specifiers and the sync copies are deleted.
