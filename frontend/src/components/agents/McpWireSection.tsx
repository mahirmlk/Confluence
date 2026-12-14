"use client";

import { useEffect, useMemo, useRef, useState } from "react";
import katex from "katex";
import "katex/dist/katex.min.css";
import { MCP_PROTOCOL_VERSION } from "@confluence/agent-core/guardrails";
import {
  MCP_WIRE_SUPPORTED_VERSIONS,
  McpProtocolError,
  McpWireClient,
  connectWireServer,
  createInMemoryWirePair,
  createMcpWireServer,
  tapTransport,
} from "@confluence/agent-core/mcp-wire";

const VERSION_TEX = "\\mathrm{supported}(v)\\iff v\\in\\{2026\\text{-}07\\text{-}28,\\ 2025\\text{-}11\\text{-}25\\}";

type FrameKind = "request" | "result" | "error";
type TranscriptFrame = { direction: "client" | "server"; kind: FrameKind; text: string };
type OutcomeKind = "result-ok" | "result-tool-error" | "protocol-error";

const VERSION_OPTIONS = [
  { value: "2026-07-28", label: "2026-07-28 (supported)" },
  { value: "2025-11-25", label: "2025-11-25 (supported)" },
  { value: "1900-01-01", label: "1900-01-01 (unsupported)" },
];

const OUTCOME_OPTIONS: Array<{ value: OutcomeKind; label: string }> = [
  { value: "result-ok", label: "A result with isError=false" },
  { value: "result-tool-error", label: "A result with isError=true (tool error)" },
  { value: "protocol-error", label: "A JSON-RPC protocol error" },
];

function classifyFrame(text: string): FrameKind {
  try {
    const parsed = JSON.parse(text) as { error?: unknown; result?: unknown };
    if (parsed && typeof parsed === "object" && "error" in parsed) return "error";
    if (parsed && typeof parsed === "object" && "result" in parsed) return "result";
  } catch {
    return "error";
  }
  return "request";
}

export function McpWireSection() {
  const [protocolVersion, setProtocolVersion] = useState<string>(MCP_PROTOCOL_VERSION);
  const [toolName, setToolName] = useState("read_policy_card");
  const [argsText, setArgsText] = useState("{}");
  const [tools, setTools] = useState<string[]>(["read_policy_card", "save_demo_draft"]);
  const [transcript, setTranscript] = useState<TranscriptFrame[]>([]);
  const [prediction, setPrediction] = useState("");
  const [predictionChecked, setPredictionChecked] = useState(false);
  const [outcome, setOutcome] = useState<{ kind: OutcomeKind; detail: string } | null>(null);
  const [activeKind, setActiveKind] = useState<FrameKind | null>(null);
  const [busy, setBusy] = useState(false);
  const wireRef = useRef<{ client: McpWireClient; disconnect: () => void } | null>(null);
  const svgRef = useRef<SVGSVGElement | null>(null);

  const equationHtml = useMemo(() => katex.renderToString(VERSION_TEX, { throwOnError: false }), []);

  // Fresh server+client per selected protocol version (own sandbox instance,
  // independent of the guardrails lesson above).
  useEffect(() => {
    wireRef.current?.disconnect();
    const [clientEnd, serverEnd] = createInMemoryWirePair();
    const tapped = tapTransport(clientEnd, (direction, text) => {
      setTranscript((previous) => [...previous.slice(-39), {
        direction: direction === "out" ? "client" : "server",
        kind: classifyFrame(text),
        text,
      }]);
    });
    const disconnect = connectWireServer(createMcpWireServer(), serverEnd);
    const client = new McpWireClient(tapped, { protocolVersion });
    wireRef.current = { client, disconnect };
    setTranscript([]);
    setOutcome(null);
    setPredictionChecked(false);
    return () => { disconnect(); wireRef.current = null; };
  }, [protocolVersion]);

  useEffect(() => { setPredictionChecked(false); setOutcome(null); }, [toolName, argsText]);

  const runListTools = async () => {
    const wire = wireRef.current;
    if (!wire || busy) return;
    setBusy(true);
    try {
      const result = await wire.client.listTools();
      const listed = Array.isArray(result.tools)
        ? result.tools.map((t) => (t as { name?: unknown }).name).filter((n): n is string => typeof n === "string")
        : [];
      if (listed.length > 0) setTools(listed);
    } catch {
      // The transcript + outcome line carry the protocol detail.
    } finally {
      setBusy(false);
    }
  };

  const runCall = async () => {
    const wire = wireRef.current;
    if (!wire || busy) return;
    let args: Record<string, unknown>;
    try {
      const parsed: unknown = JSON.parse(argsText);
      if (!parsed || typeof parsed !== "object" || Array.isArray(parsed)) throw new Error("Arguments must be a JSON object.");
      args = parsed as Record<string, unknown>;
    } catch (error) {
      setOutcome({ kind: "protocol-error", detail: `Not sent: ${error instanceof Error ? error.message : "invalid arguments JSON"}` });
      return;
    }
    setBusy(true);
    try {
      const result = await wire.client.callTool(toolName, args);
      if (result.isError === true) {
        setOutcome({ kind: "result-tool-error", detail: `Tool-execution error result (isError=true) from ${toolName}.` });
      } else {
        setOutcome({ kind: "result-ok", detail: `Successful result from ${toolName} (isError=false).` });
      }
    } catch (error) {
      if (error instanceof McpProtocolError) {
        setOutcome({ kind: "protocol-error", detail: `Protocol error ${error.code}: ${error.message}` });
      } else {
        setOutcome({ kind: "protocol-error", detail: error instanceof Error ? error.message : "Unknown transport failure." });
      }
    } finally {
      setBusy(false);
    }
  };

  const exportTranscript = () => {
    const url = URL.createObjectURL(new Blob([JSON.stringify(transcript.map((f) => ({ direction: f.direction, kind: f.kind, frame: JSON.parse(f.text) })), null, 2)], { type: "application/json;charset=utf-8" }));
    const anchor = document.createElement("a");
    anchor.href = url;
    anchor.download = "mcp-wire-transcript.json";
    anchor.click();
    window.setTimeout(() => URL.revokeObjectURL(url), 0);
  };

  const exportFigureSvg = () => {
    const node = svgRef.current;
    if (!node) return;
    const clone = node.cloneNode(true) as SVGSVGElement;
    clone.setAttribute("xmlns", "http://www.w3.org/2000/svg");
    clone.setAttribute("width", "560");
    clone.setAttribute("height", String(48 + transcript.length * 26));
    const text = new XMLSerializer().serializeToString(clone);
    const url = URL.createObjectURL(new Blob([text], { type: "image/svg+xml;charset=utf-8" }));
    const anchor = document.createElement("a");
    anchor.href = url;
    anchor.download = "mcp-wire-sequence.svg";
    anchor.click();
    window.setTimeout(() => URL.revokeObjectURL(url), 0);
  };

  const exportPython = () => {
    const lines = [
      "# Replay the outcome classification over the exported wire transcript.",
      "import json",
      `frames = json.loads(${JSON.stringify(JSON.stringify(transcript.map((f) => JSON.parse(f.text))))})`,
      "def classify(frame):",
      "    if 'error' in frame: return 'protocol-error'",
      "    result = frame.get('result', {})",
      "    return 'result-tool-error' if result.get('isError') else 'result-ok'",
      "for frame in frames:",
      "    if 'result' in frame or 'error' in frame:",
      "        print(classify(frame))",
    ];
    const url = URL.createObjectURL(new Blob([lines.join("\n")], { type: "text/x-python;charset=utf-8" }));
    const anchor = document.createElement("a");
    anchor.href = url;
    anchor.download = "mcp-wire-replay.py";
    anchor.click();
    window.setTimeout(() => URL.revokeObjectURL(url), 0);
  };

  const actualOutcome = outcome?.kind ?? null;

  return (
    <section className="mt-8 border-t border-border pt-6" aria-labelledby="mcp-wire-title">
      <h2 id="mcp-wire-title" className="text-lg font-semibold">Wire-compatible MCP · real JSON-RPC frames over an in-memory transport</h2>
      <p className="mt-2 max-w-3xl text-sm leading-6 text-muted-foreground">
        The lesson above simulates exchanges inside the sandbox. This subsection puts the same sandbox behind an actual
        MCP <span className="font-mono">2026-07-28</span> wire: stateless JSON-RPC 2.0 frames with the protocol version
        stamped in <code>params._meta</code> on every request, carried over an in-memory transport pair in this page
        (stdio/HTTP hosting is deployment work, not included). Supported versions: {MCP_WIRE_SUPPORTED_VERSIONS.join(", ")} —
        pick the unsupported one to watch the server answer <span className="font-mono">-32022</span> with both lists.
      </p>

      <section className="mt-4 rounded-lg border border-border bg-card p-4" aria-labelledby="mcp-wire-predict-title">
        <h3 id="mcp-wire-predict-title" className="text-sm font-semibold">Predict the wire outcome</h3>
        <p className="mt-1 text-sm leading-6 text-muted-foreground">
          Before calling a tool, predict which channel answers: a clean result, a tool-execution error result, or a JSON-RPC protocol error.
          Changing the tool or its arguments resets your prediction.
        </p>
        <div className="mt-3 flex flex-wrap items-center gap-2" role="group" aria-label="Wire outcome prediction">
          <label className="text-sm text-muted-foreground" htmlFor="mcp-wire-prediction">The call will return
            <select id="mcp-wire-prediction" value={prediction} onChange={(event) => { setPrediction(event.target.value); setPredictionChecked(false); }} className="ml-2 rounded-md border border-border bg-background px-2 py-1.5 text-foreground">
              <option value="">Choose an outcome</option>
              {OUTCOME_OPTIONS.map((option) => <option key={option.value} value={option.value}>{option.label}</option>)}
            </select>
          </label>
          <button type="button" onClick={() => setPredictionChecked(true)} disabled={!prediction || !actualOutcome} className="rounded-md bg-foreground px-3 py-1.5 text-xs font-semibold text-background disabled:cursor-not-allowed disabled:opacity-50">Check prediction</button>
        </div>
        {predictionChecked && actualOutcome && (
          <p role="status" className="mt-2 text-sm">{prediction === actualOutcome
            ? `Correct: ${outcome?.detail}`
            : `Not this time: ${outcome?.detail} The derivation below explains which channel each failure mode uses.`}</p>
        )}
        <ol className="mt-3 grid gap-2 text-xs leading-5 text-muted-foreground sm:grid-cols-3">
          <li><strong className="text-foreground">1. Stamp the version</strong> — every request carries protocolVersion in _meta.</li>
          <li><strong className="text-foreground">2. Send one JSON-RPC frame</strong> — request out, response back, ids matched.</li>
          <li><strong className="text-foreground">3. Classify the reply</strong> — result vs tool-error result vs protocol error.</li>
        </ol>
      </section>

      <div className="mt-4 flex flex-wrap items-end gap-4">
        <label className="text-sm">
          <span className="text-muted-foreground">Client protocolVersion</span>
          <select aria-label="Client protocol version" value={protocolVersion} onChange={(event) => setProtocolVersion(event.target.value)} className="mt-1 block rounded-md border border-border bg-background px-2 py-1.5">
            {VERSION_OPTIONS.map((option) => <option key={option.value} value={option.value}>{option.label}</option>)}
          </select>
        </label>
        <button type="button" onClick={runListTools} disabled={busy} className="rounded-md bg-foreground px-3 py-1.5 text-xs font-semibold text-background disabled:cursor-not-allowed disabled:opacity-50">tools/list</button>
      </div>

      <div className="mt-4 flex flex-wrap items-end gap-4">
        <label className="text-sm">
          <span className="text-muted-foreground">Tool</span>
          <select aria-label="MCP tool" value={toolName} onChange={(event) => setToolName(event.target.value)} className="mt-1 block rounded-md border border-border bg-background px-2 py-1.5">
            {tools.map((name) => <option key={name} value={name}>{name}</option>)}
          </select>
        </label>
        <label className="flex-1 text-sm">
          <span className="text-muted-foreground">Arguments (JSON object)</span>
          <input aria-label="MCP tool arguments JSON" type="text" value={argsText} onChange={(event) => setArgsText(event.target.value)} className="mt-1 block w-full rounded-md border border-border bg-background px-2 py-1.5 font-mono text-xs" />
        </label>
        <button type="button" onClick={runCall} disabled={busy} className="rounded-md bg-foreground px-3 py-1.5 text-xs font-semibold text-background disabled:cursor-not-allowed disabled:opacity-50">tools/call</button>
      </div>

      {outcome && (
        <p role="status" className="mt-3 rounded-md border border-border bg-card p-3 text-sm">{outcome.detail}</p>
      )}

      <div className="mt-4 rounded-lg border border-border bg-background p-3 text-xs leading-5 text-muted-foreground">
        <p><span role="math" aria-label="supported protocol versions" dangerouslySetInnerHTML={{ __html: equationHtml }} /></p>
        <details className="mt-3 rounded-md border border-border p-3">
          <summary className="cursor-pointer font-semibold text-foreground">Derivation (expandable): stateless versioning and the two error channels</summary>
          <p className="mt-2">
            Revision 2026-07-28 removed the initialize handshake: every request self-describes with
            <code> _meta[&quot;io.modelcontextprotocol/protocolVersion&quot;]</code>, so any request can be routed and version-checked
            independently — which is what makes the wire stateless. A mismatch is a protocol error (-32022) whose data lists both the
            server&apos;s supported versions and the requested one, so the client can retry with a mutually supported revision.
            Failures then split by recoverability: request-structure problems a model cannot fix (unknown tool, malformed params,
            unsupported version) return JSON-RPC errors, while tool-execution failures (schema denial, policy refusal) return
            results with <code>isError: true</code> carrying actionable text. The approval gate for demo writes is neither: it is a
            successful result whose text says approval is required, because the call itself was well-formed and executed up to the
            policy boundary. Notifications (no id) are never answered, by JSON-RPC construction.
          </p>
        </details>
      </div>

      <figure className="mt-5" aria-labelledby="mcp-wire-transcript-caption">
        <svg ref={svgRef} viewBox={`0 0 560 ${48 + transcript.length * 26}`} className="h-auto w-full rounded-lg border border-border bg-card" role="img" aria-labelledby="mcp-wire-seq-title mcp-wire-seq-desc">
          <title id="mcp-wire-seq-title">MCP wire sequence over the in-memory transport</title>
          <desc id="mcp-wire-seq-desc">Client-to-server request frames and server-to-client responses recorded from the live run above, in order.</desc>
          <line x1={140} y1={8} x2={140} y2={40 + transcript.length * 26} stroke="currentColor" strokeOpacity={0.25} />
          <line x1={420} y1={8} x2={420} y2={40 + transcript.length * 26} stroke="currentColor" strokeOpacity={0.25} />
          <text x={140} y={14} textAnchor="middle" fontSize="11" className="fill-foreground">client</text>
          <text x={420} y={14} textAnchor="middle" fontSize="11" className="fill-foreground">server + sandbox</text>
          {transcript.map((frame, index) => {
            const y = 36 + index * 26;
            const fromClient = frame.direction === "client";
            return (
              <g key={index} opacity={activeKind === null || activeKind === frame.kind ? 1 : 0.15}>
                <line x1={fromClient ? 140 : 420} y1={y} x2={fromClient ? 420 : 140} y2={y} stroke={frame.kind === "error" ? "#dc2626" : "#2563eb"} strokeWidth={1.5} />
                <polygon points={fromClient ? `420,${y} 412,${y - 4} 412,${y + 4}` : `140,${y} 148,${y - 4} 148,${y + 4}`} fill={frame.kind === "error" ? "#dc2626" : "#2563eb"} />
                <text x={280} y={y - 4} textAnchor="middle" fontSize="10" className="fill-foreground">{frame.kind}</text>
              </g>
            );
          })}
        </svg>
        <figcaption id="mcp-wire-transcript-caption" className="mt-2 flex flex-wrap items-center gap-x-4 gap-y-1 text-xs text-muted-foreground">
          <button type="button" aria-pressed={activeKind === "request"} onClick={() => setActiveKind((current) => (current === "request" ? null : "request"))} className={`inline-flex items-center rounded px-1 ${activeKind === "request" ? "bg-secondary text-foreground" : ""}`}><span className="mr-1 inline-block h-2.5 w-2.5 rounded-full bg-blue-600" />requests</button>
          <button type="button" aria-pressed={activeKind === "result"} onClick={() => setActiveKind((current) => (current === "result" ? null : "result"))} className={`inline-flex items-center rounded px-1 ${activeKind === "result" ? "bg-secondary text-foreground" : ""}`}><span className="mr-1 inline-block h-2.5 w-2.5 rounded-full bg-blue-600" />results</button>
          <button type="button" aria-pressed={activeKind === "error"} onClick={() => setActiveKind((current) => (current === "error" ? null : "error"))} className={`inline-flex items-center rounded px-1 ${activeKind === "error" ? "bg-secondary text-foreground" : ""}`}><span className="mr-1 inline-block h-2.5 w-2.5 rounded-full bg-red-600" />errors</button>
          <span>{transcript.length} frames this session</span>
          <button type="button" onClick={exportFigureSvg} disabled={transcript.length === 0} className="rounded border border-border px-2 py-1 hover:bg-secondary disabled:opacity-50">Export sequence SVG</button>
          <button type="button" onClick={exportTranscript} disabled={transcript.length === 0} className="rounded border border-border px-2 py-1 hover:bg-secondary disabled:opacity-50">Export transcript JSON</button>
          <button type="button" onClick={exportPython} disabled={transcript.length === 0} className="rounded border border-border px-2 py-1 hover:bg-secondary disabled:opacity-50">Export Python</button>
        </figcaption>
      </figure>

      {transcript.length > 0 && (
        <ol className="mt-3 space-y-2" aria-label="Wire transcript">
          {transcript.map((frame, index) => (
            <li key={index} style={activeKind !== null && activeKind !== frame.kind ? { opacity: 0.15 } : undefined} className="rounded border border-border bg-card p-3">
              <p className="font-mono text-xs text-muted-foreground">{frame.direction} · {frame.kind}</p>
              <pre className="mt-1 max-h-40 overflow-auto font-mono text-xs">{JSON.stringify(JSON.parse(frame.text), null, 2)}</pre>
            </li>
          ))}
        </ol>
      )}

      <p className="mt-4 text-xs leading-5 text-muted-foreground">Content v1.1.0 · reviewed 13 Dec 2026 (VIS-01 pass on the MCP wire subsection: KaTeX version gate, wire-outcome prediction, step strip, expandable stateless-versioning/two-error-channel derivation, frame highlighting, sequence SVG + transcript/Python exports) · frames travel over an in-memory transport in this page; stdio/HTTP hosting is deployment work. Next in the curriculum: back to <a className="underline underline-offset-2" href="/labs/agents">workflow traces</a>.</p>
    </section>
  );
}
