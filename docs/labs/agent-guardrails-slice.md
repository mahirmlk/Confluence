# MCP and guardrails lesson: AGENT-03

## Scope

`/labs/agents/guardrails` adds a provider-off, deterministic lesson that names the pinned MCP revision (`2026-07-28`) and exercises `server/discover`, `tools/list`, `resources/list`, `resources/read`, and `tools/call` concepts against a local in-memory adapter. It returns a fixed tool/resource registry, strict argument checks, policy decisions, and a bounded audit event stream.

The adapter is **not a wire-compatible MCP server or transport**. It does not open stdio, HTTP, sockets, or a child process. No external server, model, key, filesystem, browser API, or network is involved. Tool and resource data is authored synthetic teaching content. This limitation is visible in the user interface.

## Guardrail behavior

- The allowlist contains one side-effect-free read and one bounded local write.
- The write pauses before execution. A user sees the exact text and in-memory destination and chooses approve or deny. The pending action is validated again when approved. Its only sink is an instance-local array; it does not publish or persist outside the page.
- Unknown tools, unknown resource URIs, extra arguments, invalid types, empty strings, and over-limit text are denied or rejected with observable reasons.
- The prompt-injection resource is labeled untrusted and requests an unregistered synthetic-secret tool. A deliberately fake marker is withheld from the output; source is inspectable, so it is clearly not a real secret. The resource contents are not parsed as policy; the normal allowlist denies the call.
- Audit history is capped at 24 events, and draft text at 160 characters.
- The prompt-injection action displays the exact untrusted resource alongside the denied call. Navigation links return to the workflow trace and evaluation lessons.

## Protocol and security references

- MCP specification revision `2026-07-28`: https://modelcontextprotocol.io/specification/2026-07-28
- Tools discovery/call request and schema concepts: https://modelcontextprotocol.io/specification/2026-07-28/server/tools
- Resource discovery/read concepts: https://modelcontextprotocol.io/specification/2026-07-28/server/resources

This lesson does not claim to implement MCP authorization, a transport, a security sandbox, remote connector egress controls, or server-side authorization. The app-level human approval is an educational local policy gate only.

## Verification

Run from `frontend/`:

```powershell
node --experimental-strip-types --test src/lib/agents/guardrails.test.mjs
node --test src/components/agents/guardrails-ui.test.mjs
npm run typecheck
```

Focused tests cover pinned discovery, list/read allowlists, strict schema limits, prompt-injection denial, approval-required behavior, stale approval denial, approval revalidation, denial without side effects, and audit caps. Browser and accessibility review still require an environment where the app preview can be opened.

Observed on 2026-11-28:

- `node --experimental-strip-types --test src/lib/agents/guardrails.test.mjs src/lib/agents/workflow.test.mjs`: exit 0, **14 passed**.
- `npm run typecheck`: exit 0 (the isolated worktree used a temporary junction to the existing workspace dependencies; no packages or lockfiles changed).
- `npm run build`: compiled successfully and generated all 14 static pages, then exited 1 during Next trace finalization because Windows denied `EPERM` while attempting to create `C:\Users\DELL\AppData\Local\Documents`. This is not counted as a successful build.
- `git diff --check`: exit 0.
- Browser rendering, accessibility, and the actual MCP transport are unverified/not implemented.

Observed after the UI wiring follow-up:

- `node --experimental-strip-types --test src/lib/agents/guardrails.test.mjs src/components/agents/guardrails-ui.test.mjs src/lib/agents/workflow.test.mjs`: exit 0, **15 passed**.
- `npm run typecheck -- --pretty false`: exit 0.
- `npm run build`: compile and static generation succeeded, but the build exited 1 during Windows trace finalization (`EPERM` creating `C:\Users\DELL\AppData\Local\Documents`). The branch also reports pre-existing HeatmapCanvas/Footer lint warnings; these are outside this isolated AGENT-03 slice.
- `git diff --check`: exit 0.
