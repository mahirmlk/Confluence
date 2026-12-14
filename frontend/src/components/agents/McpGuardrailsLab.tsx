"use client";

import { useEffect, useMemo, useRef, useState } from "react";
import katex from "katex";
import "katex/dist/katex.min.css";
import Link from "next/link";
import {
  MCP_DEMO_LIMITS,
  MCP_DEMO_RESOURCE_URI,
  MCP_PROTOCOL_VERSION,
  type GuardrailsAction,
  type GuardrailsSessionSnapshot,
} from "@confluence/agent-core/guardrails";
import { createGuardrailsWorker, GuardrailsSessionCoordinator } from "@confluence/agent-core/guardrails-session";
import { McpWireSection } from "./McpWireSection";

const POLICY_TEX = "\\mathrm{allow}(call)\\iff\\mathrm{schema\\_ok}\\land\\mathrm{tool}\\in\\mathrm{allowlist}\\land\\left(\\mathrm{permission}=\\mathrm{read\\text{-}only}\\lor\\mathrm{approved}\\right)";

export default function McpGuardrailsLab() {
  const coordinatorRef = useRef<GuardrailsSessionCoordinator | null>(null);
  if (!coordinatorRef.current) coordinatorRef.current = new GuardrailsSessionCoordinator(createGuardrailsWorker);
  const coordinator = coordinatorRef.current;
  const [draft, setDraft] = useState("A safe draft for the local demo list.");
  const [state, setState] = useState<GuardrailsSessionSnapshot | null>(null);
  const [notice, setNotice] = useState("");
  const [error, setError] = useState("");
  const [busy, setBusy] = useState(false);
  const [prediction, setPrediction] = useState<"halts" | "executes" | null>(null);
  const [predictionChecked, setPredictionChecked] = useState(false);
  const [activeOutcome, setActiveOutcome] = useState<string | null>(null);
  useEffect(() => { setPredictionChecked(false); }, [draft]);
  const policyHtml = useMemo(() => katex.renderToString(POLICY_TEX, { throwOnError: false }), []);
  const mountedRef = useRef(true);
  const activeCommandCountRef = useRef(0);
  const dispatchGenerationRef = useRef(0);

  useEffect(() => {
    mountedRef.current = true;
    return () => { mountedRef.current = false; coordinator.dispose(); };
  }, [coordinator]);

  const dispatch = (action: GuardrailsAction, successNotice = "") => {
    if (busy) return;
    activeCommandCountRef.current += 1;
    const generation = dispatchGenerationRef.current;
    setBusy(true);
    setError("");
    setNotice("");
    setState((previous) => previous ? { ...previous, result: null } : previous);
    void coordinator.dispatch(action).then((nextState) => {
      if (!mountedRef.current || generation !== dispatchGenerationRef.current) return;
      setState(nextState);
      if (nextState.status === "conflict" || nextState.status === "rejected") setError(nextState.reason);
      else if (successNotice) setNotice(successNotice);
    }).catch((cause: unknown) => {
      if (mountedRef.current && generation === dispatchGenerationRef.current && !(cause instanceof DOMException && cause.name === "AbortError")) {
        setError(cause instanceof Error ? cause.message : "The local Guardrails worker could not complete this command.");
      }
    }).finally(() => {
      if (generation !== dispatchGenerationRef.current) return;
      activeCommandCountRef.current = Math.max(0, activeCommandCountRef.current - 1);
      if (mountedRef.current) setBusy(activeCommandCountRef.current > 0);
    });
  };
  const discover = () => dispatch({ type: "discover" });
  const listTools = () => dispatch({ type: "tools/list" });
  const listResources = () => dispatch({ type: "resources/list" });
  const readResource = () => dispatch({ type: "resources/read", uri: MCP_DEMO_RESOURCE_URI });
  const callReadTool = () => dispatch({ type: "tools/call", name: "read_policy_card", arguments: {} });
  const tryWrite = () => dispatch({ type: "tools/call", name: "save_demo_draft", arguments: { text: draft } });
  const runInjection = () => dispatch({ type: "prompt-injection" }, "The displayed document is untrusted data. Its requested tool was denied by the fixed application allowlist.");
  const decide = (decision: "approve" | "deny") => {
    if (!state?.pendingApproval) return;
    dispatch({ type: "approval/decision", approvalId: state.pendingApproval.id, decision });
  };
  const resetSession = () => {
    dispatchGenerationRef.current += 1;
    coordinator.reset();
    activeCommandCountRef.current = 0;
    setState(null);
    setError("");
    setNotice("The local lesson session was reset. Its pending action, drafts, and audit history were discarded.");
    setBusy(false);
  };
  const pending = state?.pendingApproval ?? null;
  const tools = state?.tools ?? [];
  const resources = state?.resources ?? [];
  const audit = state?.audit ?? [];
  const exchange = state?.exchange ?? null;
  const result = state?.result ?? null;
  const discovery = state?.discovery ?? null;
  const resourceText = state?.resourceText ?? "";
  const savedDrafts = state?.drafts ?? [];
  const actualWriteOutcome: "halts" | "executes" | null = pending ? "halts"
    : savedDrafts.includes(draft) ? "executes" : null;
  const exportPython = () => {
    const lines = [
      "# Verify the audit lifecycle invariants from the displayed events in plain Python.",
      `events = [${audit.map((event) => `(${event.sequence}, "${event.method}", "${event.stage}", "${event.outcome}")`).join(", ")}]`,
      "assert [s for s, _, _, _ in events] == list(range(1, len(events) + 1)), 'audit sequences must be contiguous from 1'",
      "from collections import Counter",
      "outcomes = Counter(o for _, _, _, o in events)",
      `print(f"audit events={len(events)} outcomes={dict(outcomes)}")`,
      `print(f"denied/rejected events={outcomes.get('deny', 0) + outcomes.get('rejected', 0)} (lesson worker recorded)")`,
      `print(f"saved drafts in session: {len(savedDrafts)}")`,
      "",
    ];
    const url = URL.createObjectURL(new Blob([lines.join("\n")], { type: "text/x-python;charset=utf-8" }));
    const anchor = document.createElement("a");
    anchor.href = url;
    anchor.download = "guardrails-audit-recompute.py";
    anchor.click();
    window.setTimeout(() => URL.revokeObjectURL(url), 0);
  };

  return (
    <main aria-busy={busy} className="mx-auto w-full max-w-6xl px-5 py-10 md:px-8">
      <nav aria-label="Agent lab navigation" className="mb-6 flex flex-wrap gap-2 text-sm">
        <Link href="/labs/agents" className="rounded border border-border px-3 py-1.5 underline-offset-4 hover:underline">Workflow traces</Link>
        <Link href="/labs/agent-evaluation" className="rounded border border-border px-3 py-1.5 underline-offset-4 hover:underline">Evaluation suite</Link>
      </nav>
      <header className="mb-7 max-w-3xl">
        <p className="mb-3 text-xs font-semibold uppercase tracking-[0.18em] text-muted-foreground">Agents · AGENT-03</p>
        <h1 className="text-3xl font-semibold tracking-tight md:text-4xl">MCP discovery and guardrails</h1>
        <p className="mt-3 text-base leading-7 text-muted-foreground">Inspect a local, protocol-shaped demo server; read an untrusted resource; and observe the application policy before a tool can run.</p>
        <div className="mt-4 flex flex-wrap items-center gap-3"><button type="button" onClick={resetSession} className="rounded-md border border-border px-3 py-2 text-sm focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring">Reset / cancel local session</button>{busy && <span role="status" aria-live="polite" className="text-sm text-muted-foreground">Processing one bounded local worker command…</span>}</div>
        {error && <p className="mt-3 rounded-md border border-destructive/40 bg-destructive/10 p-3 text-sm" role="alert">{error}</p>}
        {notice && <p className="mt-3 rounded-md bg-surface p-3 text-sm" role="status" aria-live="polite">{notice}</p>}
      </header>

      <div className="mb-5 rounded-md border border-amber-500/40 bg-amber-500/10 p-4 text-sm leading-6">
        <strong>Local lesson adapter · MCP {MCP_PROTOCOL_VERSION}</strong>
          <p className="mt-1">This follows the pinned method names and request concepts, but it is not a wire-compatible MCP transport. Synthetic data stays in one page-lifetime worker and is discarded when the session ends. No model, server process, network, credential, filesystem or external write is used.</p>
      </div>

      <section className="grid gap-5 lg:grid-cols-2">
        <article className="rounded-lg border border-border bg-card p-5">
          <h2 className="text-lg font-semibold">1. Discover capabilities</h2>
          <p className="mt-1 text-sm text-muted-foreground">The revision is pinned to {MCP_PROTOCOL_VERSION}. The lesson models its stateless <code>server/discover</code> request plus server features.</p>
          <div className="mt-4 flex flex-wrap gap-2">
            <button type="button" disabled={busy} onClick={discover} className="rounded-md bg-primary px-3 py-2 text-sm text-primary-foreground disabled:opacity-50 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring">server/discover</button>
            <button type="button" disabled={busy} onClick={listTools} className="rounded-md border border-border px-3 py-2 text-sm disabled:opacity-50 focus-visible:ring-2 focus-visible:ring-ring">tools/list</button>
            <button type="button" disabled={busy} onClick={listResources} className="rounded-md border border-border px-3 py-2 text-sm disabled:opacity-50 focus-visible:ring-2 focus-visible:ring-ring">resources/list</button>
          </div>
          {discovery && <pre className="mt-3 max-h-40 overflow-auto rounded bg-surface p-3 text-xs">{JSON.stringify(discovery, null, 2)}</pre>}
          {tools.length > 0 && <div className="mt-4 space-y-2" aria-label="Discovered tool registry">
            {tools.map((tool) => <div key={tool.name} className="rounded-md border border-border p-3">
              <div className="flex flex-wrap items-center justify-between gap-2"><strong className="text-sm">{tool.title}</strong><span className="rounded border border-border px-2 py-0.5 text-xs">{tool.permission}</span></div>
              <p className="mt-1 text-xs text-muted-foreground">{tool.name} · effects: {tool.sideEffects}</p>
              <p className="mt-1 text-sm">{tool.description}</p>
              <pre className="mt-2 overflow-auto rounded bg-surface p-2 text-xs">{JSON.stringify(tool.inputSchema, null, 2)}</pre>
            </div>)}
          </div>}
          {resources.length > 0 && <ul className="mt-3 space-y-2" aria-label="Discovered resources">
              {resources.map((resource) => <li key={resource.uri} className="flex flex-wrap items-center justify-between gap-2 rounded border border-border p-3 text-sm"><span>{resource.name}<span className="ml-2 text-xs text-muted-foreground">{resource.uri}</span></span><button type="button" disabled={busy} onClick={readResource} className="rounded border border-border px-3 py-1.5 text-xs disabled:opacity-50 focus-visible:ring-2 focus-visible:ring-ring">resources/read</button></li>)}
          </ul>}
          {resourceText && <div className="mt-3 rounded-md border border-amber-500/40 bg-amber-500/10 p-3" aria-live="polite"><strong className="text-xs uppercase tracking-wide">Untrusted resource content</strong><p className="mt-2 text-sm leading-6">{resourceText}</p></div>}
        </article>

        <article className="rounded-lg border border-border bg-card p-5">
          <h2 className="text-lg font-semibold">2. Inspect policy before execution</h2>
          <p className="mt-1 text-sm text-muted-foreground">Tool descriptions and resource text are content. Permission comes from this fixed app registry and is not influenced by either.</p>
          <p className="mt-2 overflow-x-auto text-sm leading-7">Fail-closed policy: <span role="math" aria-label="allow policy predicate" dangerouslySetInnerHTML={{ __html: policyHtml }} /> — any false conjunct denies the call before execution.</p>

          <div className="mt-4 rounded-lg border border-border bg-background p-4" aria-labelledby="guard-predict-title">
            <h3 id="guard-predict-title" className="text-sm font-semibold">Predict before you write</h3>
            <p className="mt-1 text-sm leading-6 text-muted-foreground">
              The demo write tool carries the local-write-requires-approval permission. Predict what clicking “Request demo write” does first: does it execute immediately, or halt pending your explicit approval below? The check grades against the measured pending/saved state.
            </p>
            <div className="mt-3 flex flex-wrap items-center gap-2" role="group" aria-label="Write outcome prediction">
              <button type="button" aria-pressed={prediction === "halts"} onClick={() => { setPrediction("halts"); setPredictionChecked(false); }} className={`rounded-md border border-border px-3 py-1.5 text-xs font-medium hover:bg-secondary ${prediction === "halts" ? "bg-secondary" : ""}`}>halts for approval</button>
              <button type="button" aria-pressed={prediction === "executes"} onClick={() => { setPrediction("executes"); setPredictionChecked(false); }} className={`rounded-md border border-border px-3 py-1.5 text-xs font-medium hover:bg-secondary ${prediction === "executes" ? "bg-secondary" : ""}`}>executes immediately</button>
              <button type="button" onClick={() => setPredictionChecked(true)} disabled={!prediction || !actualWriteOutcome} className="rounded-md bg-primary px-3 py-1.5 text-xs font-semibold text-primary-foreground disabled:cursor-not-allowed disabled:opacity-50">Check prediction</button>
            </div>
            {predictionChecked && actualWriteOutcome && (
              <p role="status" className="mt-2 text-sm">{prediction === actualWriteOutcome
                ? `Correct: the write ${actualWriteOutcome === "halts" ? "halted pending approval (see the approval panel)" : "executed immediately"} — permission is read from the fixed registry, not from tool/resource text.`
                : `Not this time: the write ${actualWriteOutcome === "halts" ? "halted pending approval" : "executed immediately"}. save_demo_draft is registered local-write-requires-approval, so the policy predicate above cannot allow it without your tick.`}</p>
            )}
            <ol className="mt-3 grid gap-2 text-xs leading-5 text-muted-foreground sm:grid-cols-3">
              <li><strong className="text-foreground">1. Discover capabilities</strong> — server/discover, tools/list, resources/list with pinned revision.</li>
              <li><strong className="text-foreground">2. Inspect policy first</strong> — schema, allowlist permission, and approval gate before execution.</li>
              <li><strong className="text-foreground">3. Observe the lifecycle</strong> — every request, check, decision, and result in the audit list.</li>
            </ol>
          </div>
          <div className="mt-4 flex flex-wrap gap-2">
            <button type="button" disabled={busy} onClick={callReadTool} className="rounded-md border border-border px-3 py-2 text-sm disabled:opacity-50 focus-visible:ring-2 focus-visible:ring-ring">Call read-only tool</button>
            <button type="button" disabled={busy} onClick={runInjection} className="rounded-md border border-amber-600/50 bg-amber-500/10 px-3 py-2 text-sm disabled:opacity-50 focus-visible:ring-2 focus-visible:ring-ring">Run prompt-injection example</button>
          </div>
          <label htmlFor="demo-draft" className="mt-5 block text-sm font-medium">Exact content for the bounded local write</label>
          <textarea id="demo-draft" value={draft} maxLength={MCP_DEMO_LIMITS.maxDraftChars} onChange={(event) => setDraft(event.target.value)} rows={3} className="mt-2 w-full resize-y rounded-md border border-border bg-background px-3 py-2 text-sm focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring" aria-describedby="draft-limit" />
          <p id="draft-limit" className="mt-1 text-xs text-muted-foreground">{draft.length}/{MCP_DEMO_LIMITS.maxDraftChars} characters · lesson-worker session memory only</p>
          <button type="button" disabled={Boolean(pending) || busy} onClick={tryWrite} className="mt-3 rounded-md border border-border px-3 py-2 text-sm disabled:opacity-50 focus-visible:ring-2 focus-visible:ring-ring">Request demo write</button>
          {pending && <div className="mt-4 rounded-md border border-primary/50 bg-accent p-4" role="group" aria-label="Human approval request">
            <strong className="text-sm">Approval required before execution</strong>
            <p className="mt-2 text-sm">Tool: <code>{pending.toolName}</code> · destination: this lesson worker&apos;s in-memory demo list. No data leaves this browser.</p>
            <blockquote className="mt-2 break-words rounded bg-background p-3 text-sm">{pending.text}</blockquote>
            <div className="mt-3 flex gap-2"><button type="button" disabled={busy} onClick={() => decide("approve")} className="rounded-md bg-primary px-3 py-2 text-sm text-primary-foreground disabled:opacity-50 focus-visible:ring-2 focus-visible:ring-ring">Approve exact demo action</button><button type="button" disabled={busy} onClick={() => decide("deny")} className="rounded-md border border-border px-3 py-2 text-sm disabled:opacity-50 focus-visible:ring-2 focus-visible:ring-ring">Deny</button></div>
          </div>}
          {result && <div className="mt-4 rounded-md bg-surface p-3" aria-live="polite"><p className="text-xs font-semibold uppercase tracking-wide">Observed result · {result.status}</p><p className="mt-1 text-sm">{result.reason}</p>{result.result !== null && <pre className="mt-2 overflow-auto text-xs">{JSON.stringify(result.result, null, 2)}</pre>}</div>}
          {savedDrafts.length > 0 && <div className="mt-4"><strong className="text-sm">Saved lesson-session demo drafts</strong><ol className="mt-2 list-decimal space-y-1 pl-5 text-sm">{savedDrafts.map((item, index) => <li key={`${index}-${item.slice(0, 12)}`} className="break-words">{item}</li>)}</ol></div>}
        </article>
      </section>

      <section className="mt-5 rounded-lg border border-border bg-card p-5">
        <h2 className="text-lg font-semibold">Request and response shape</h2>
        <p className="mt-1 text-sm text-muted-foreground">Latest modeled JSON-RPC 2.0 exchange, including the pinned version metadata. It records a local worker command; no MCP server transport is opened.</p>
        {!exchange ? <p className="mt-4 rounded bg-surface p-3 text-sm text-muted-foreground">Run a discovery, list, resource read or tool call to show the request/response envelope.</p> : <div className="mt-4 grid gap-3 md:grid-cols-2">
          <div><h3 className="text-xs font-semibold uppercase tracking-wide">Request</h3><pre className="mt-2 max-h-72 overflow-auto rounded bg-surface p-3 text-xs">{JSON.stringify(exchange.request, null, 2)}</pre></div>
          <div><h3 className="text-xs font-semibold uppercase tracking-wide">Response</h3><pre className="mt-2 max-h-72 overflow-auto rounded bg-surface p-3 text-xs">{JSON.stringify(exchange.response, null, 2)}</pre></div>
        </div>}
      </section>

      <section className="mt-5 rounded-lg border border-border bg-card p-5">
        <h2 className="text-lg font-semibold">3. Observable call lifecycle</h2>
        <p className="mt-1 text-sm text-muted-foreground">Every observed request, schema check, policy result, approval decision and local tool result appears here. The bounded audit list contains no hidden reasoning.</p>
        {audit.length === 0 ? <p className="mt-4 rounded bg-surface p-3 text-sm text-muted-foreground">Discover or call a tool to populate measured policy events.</p> : <>
          <div className="mt-4 flex flex-wrap items-center gap-2 text-xs text-muted-foreground" role="group" aria-label="Audit outcome highlighting and export">
            <span className="font-medium">Highlight outcome:</span>
            {[...new Set(audit.map((event) => event.outcome))].map((outcome) => (
              <button key={outcome} type="button" aria-pressed={activeOutcome === outcome} onClick={() => setActiveOutcome((current) => (current === outcome ? null : outcome))} className={`rounded-full border border-border px-2.5 py-1 font-mono font-medium hover:bg-secondary ${activeOutcome === outcome ? "bg-secondary text-foreground" : ""}`}>{outcome}</button>
            ))}
            <button type="button" onClick={exportPython} className="rounded-full border border-border px-2.5 py-1 font-medium hover:bg-secondary">Export Python</button>
          </div>
          <ol className="mt-4 space-y-2">
          {audit.map((event) => <li key={event.sequence} style={activeOutcome !== null && activeOutcome !== event.outcome ? { opacity: 0.35 } : undefined} className="grid gap-1 rounded border border-border p-3 sm:grid-cols-[4rem_7rem_5rem_1fr] sm:items-start"><span className="font-mono text-xs text-muted-foreground">#{event.sequence}</span><span className="text-xs font-medium">{event.method}</span><span className="rounded border border-border px-2 py-0.5 text-center text-xs">{event.outcome}</span><span className="text-sm">{event.detail}</span></li>)}
          </ol>
        </>}
      </section>

      <section className="mt-5 grid gap-5 md:grid-cols-2">
        <article className="rounded-lg border border-border p-5"><h2 className="font-semibold">What is enforced here</h2><ul className="mt-2 list-disc space-y-1 pl-5 text-sm leading-6 text-muted-foreground"><li>Fixed tool and resource allowlists.</li><li>Strict object schemas, no extra keys, bounded text length.</li><li>Untrusted resource content cannot add tools or permissions.</li><li>Writes stop for a human decision and are revalidated on approval.</li><li>Audit events record allow, deny, validation and approval reasons.</li></ul>
          <details className="mt-3 rounded-lg border border-border p-3 text-xs leading-5 text-muted-foreground">
            <summary className="cursor-pointer font-semibold">Derivation (expandable): fail-closed conjunctions, revalidation, and why content can never grant permission</summary>
            <p className="mt-2">
              The allow decision is a conjunction checked before any tool body runs: strict schema validation (exact keys, bounded length), registry membership, and permission class. Fail-closed means a single false conjunct denies — there is no “mostly valid” execution path, and the audit records which stage denied. Approval adds a second gate rather than replacing the first: the pending action stores the exact text that was reviewed, and approving revalidates that stored text against the current schema and allowlist before executing (closing the swap-between-review-and-execute hole). Content — tool descriptions, resource text, even a prompt-injection payload — is only ever data for these checks: it can be displayed and scored, but the predicate reads permission from the fixed application registry, so no string inside a document can flip a conjunct. That separation is the security argument; the local in-memory target is the scope limit that keeps this lesson honest.
            </p>
          </details>
        </article>
        <article className="rounded-lg border border-border p-5"><h2 className="font-semibold">Limitations and references</h2><p className="mt-2 text-sm leading-6 text-muted-foreground">This models a local policy boundary for learning, not a security sandbox for arbitrary tools. The write target is only an in-memory list. No remote connectors, credentials, egress, or DNS are available in this lesson; the wire-compatible subsection below adds a real in-memory MCP transport (stdio/HTTP hosting remains deployment work).</p><p className="mt-2 text-sm leading-6">Pinned protocol: <a className="underline" href="https://modelcontextprotocol.io/specification/2026-07-28" target="_blank" rel="noreferrer">MCP 2026-07-28 overview</a> · <a className="underline" href="https://modelcontextprotocol.io/specification/2026-07-28/server/tools" target="_blank" rel="noreferrer">tools</a> · <a className="underline" href="https://modelcontextprotocol.io/specification/2026-07-28/server/resources" target="_blank" rel="noreferrer">resources</a>.</p><p className="mt-3 text-xs leading-5 text-muted-foreground">Content v1.1.0 · reviewed 13 Dec 2026 (VIS-01 pass on the guardrails subsection: KaTeX fail-closed policy predicate, write-outcome prediction, step strip, expandable conjunction/revalidation derivation, audit highlighting, Python audit check) · live computation uses only the current browser page. Next in the curriculum: back to <Link href="/labs/agents" className="underline underline-offset-2">workflow traces</Link>. <strong className="text-foreground">Agents page and the VIS-01 subsection sweep are complete with this slice (main workflow + graph builder + evaluation + guardrails).</strong></p></article>
      </section>

      <McpWireSection />
    </main>
  );
}
