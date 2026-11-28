# Agent Workflow Lab: first slice

Route: `/labs/agents`  
Status: implemented first deterministic local slice; AGENT-01 and AGENT-02 remain partially complete.

## Experiment and algorithm

The page runs one fixed, linear, typed state machine: normalize query → look up a curated local record → route on evidence → format output. The lookup catalog has three synthetic authored records. Selection uses case-insensitive token overlap, then stable record ID ordering to resolve ties. There is no language model, external network, shell, browser automation, user supplied code, or write tool.

The lookup contract accepts exactly `{ "topic": string }`, with a 100 character limit. Query input is capped at 180 characters. The engine validates graph size (8 maximum), depth (4 maximum), iteration budget (1), elapsed time (500 ms) and serialized trace size (24 KB). The currently executable curated graph contains four nodes. Each transition validates cancellation and elapsed budget before it starts. The UI runs it in a dedicated worker; cancel terminates that worker so no later transition can dispatch.

The run emits actual step spans with stable IDs, parent IDs, sequence numbers, observed input/output, measured duration, status and tool permission metadata. Schema version 1 is an internal adapter modeled on common OpenTelemetry/OpenInference span fields; no external convention package is imported. The UI replays by selecting stored spans and never calls the engine during playback. No hidden reasoning is generated or displayed. Token and provider cost fields are omitted because no model is called.

## Evidence semantics

Every result is marked **Deterministic local simulation**. “Curated local record” is synthetic teaching content bundled with the frontend, not a live corpus. Per-step time is measured locally and will vary by device; outputs and node order are deterministic. The run ID is local and ephemeral. It is not saved across page reloads.

## Security boundary and limitations

The worker provides responsiveness and cancellation; a browser worker is not an authorization sandbox. Safety here comes from a fixed operation enum and local allowlisted catalog, strict input checks, no dynamic code loading, and bounded runtime/trace limits. This first slice does not implement an editable graph, remote tools, MCP transport, human approval, retrieval, retries, persistent traces, server-side authorization, or compare/fork. It must not be described as a complete agent platform. Future external side effects require independent server-side policy enforcement and approval.

## Verification

Run from `frontend/`:

```powershell
node --experimental-strip-types --test src/lib/agents/workflow.test.mjs
npm run typecheck
```

The focused tests cover node order and provenance, malformed schema rejection, depth/schema/cycle guards, untrusted text not expanding the fixed tool permission, cancellation halting later calls, and replay not dispatching the tool. Frontend typecheck/build should be run after dependencies are installed. Browser rendering and accessibility need a browser-enabled environment; do not count this document as that evidence.
