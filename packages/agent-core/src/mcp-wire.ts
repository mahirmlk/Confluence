/**
 * Wire-compatible MCP transport layer for the 2026-07-28 revision.
 *
 * The guardrails sandbox already speaks this revision's stateless
 * framing internally; this module puts those exact JSON-RPC frames
 * on a real transport: every request carries its protocol version in
 * `params._meta["io.modelcontextprotocol/protocolVersion"]`, version
 * mismatches answer -32022 with {supported, requested}, results carry
 * `resultType: "complete"` plus serverInfo in `_meta`, and the two
 * error channels stay distinct — protocol errors (unknown tool,
 * malformed params, unsupported version) are JSON-RPC errors, while
 * tool execution failures return `isError: true` results the client
 * can act on. Hosting over stdio/HTTP is deployment work outside
 * this lesson; the in-memory pair here is a faithful transport, not
 * a mock of the message layer.
 */

import { McpGuardrailSandbox, MCP_PROTOCOL_VERSION } from "./guardrails.ts";

export const MCP_WIRE_SUPPORTED_VERSIONS: readonly string[] = [
  MCP_PROTOCOL_VERSION,
  "2025-11-25",
];

export const MCP_WIRE_SERVER_INFO = {
  name: "confluence-guardrails-lesson",
  version: "1.0.0",
} as const;

export type JsonRpcId = string | number;

export interface McpWireTool {
  name: string;
  title: string;
  description: string;
  inputSchema: Record<string, unknown>;
}

export interface McpWireTransport {
  send(text: string): void;
  onMessage(listener: (text: string) => void): void;
  close(): void;
}

export class McpProtocolError extends Error {
  readonly code: number;
  readonly data: unknown;

  constructor(code: number, message: string, data?: unknown) {
    super(message);
    this.name = "McpProtocolError";
    this.code = code;
    this.data = data;
  }
}

function isPlainRecord(value: unknown): value is Record<string, unknown> {
  if (!value || typeof value !== "object" || Array.isArray(value)) return false;
  const proto = Object.getPrototypeOf(value);
  return proto === Object.prototype || proto === null;
}

function validId(value: unknown): JsonRpcId | null {
  return typeof value === "string" || typeof value === "number" ? value : null;
}

type WireResult = Record<string, unknown>;

function successFrame(id: JsonRpcId, result: WireResult): Record<string, unknown> {
  return {
    jsonrpc: "2.0",
    id,
    result: {
      ...result,
      _meta: { "io.modelcontextprotocol/serverInfo": MCP_WIRE_SERVER_INFO },
    },
  };
}

function errorFrame(id: JsonRpcId | null, code: number, message: string, data?: unknown): Record<string, unknown> {
  return {
    jsonrpc: "2.0",
    id,
    error: data === undefined ? { code, message } : { code, message, data },
  };
}

export interface McpWireServer {
  handleMessage(text: string): Promise<string | null>;
  handleObject(message: unknown): Promise<Record<string, unknown> | null>;
}

export function createMcpWireServer(options?: {
  sandbox?: McpGuardrailSandbox;
  supportedVersions?: readonly string[];
}): McpWireServer {
  const sandbox = options?.sandbox ?? new McpGuardrailSandbox();
  const supported = options?.supportedVersions ?? MCP_WIRE_SUPPORTED_VERSIONS;

  function toolList(): McpWireTool[] {
    return sandbox.listTools().map((tool) => ({
      name: tool.name,
      title: tool.title,
      description: tool.description,
      inputSchema: tool.inputSchema as Record<string, unknown>,
    }));
  }

  async function dispatch(method: string, params: Record<string, unknown>): Promise<WireResult | { __error: Record<string, unknown> }> {
    if (method === "ping") {
      return { resultType: "complete" };
    }
    if (method === "tools/list") {
      return { resultType: "complete", tools: toolList(), ttlMs: 0, cacheScope: "private" };
    }
    if (method === "tools/call") {
      const name = params.name;
      const args = params.arguments;
      if (typeof name !== "string" || name.length === 0) {
        return { __error: { code: -32602, message: "Invalid params: tools/call requires a tool name string." } };
      }
      if (!isPlainRecord(args)) {
        return { __error: { code: -32602, message: "Invalid params: tools/call arguments must be a JSON object." } };
      }
      // Protocol channel: unknown tools are request-structure errors.
      if (!toolList().some((tool) => tool.name === name)) {
        return { __error: { code: -32602, message: `Unknown tool: ${name}` } };
      }
      const outcome = sandbox.callTool(name, args);
      const resultText = (outcome.result as { text?: unknown } | null)?.text;
      const text = typeof resultText === "string" ? resultText : outcome.reason;
      const awaitingApproval = outcome.status === "approval-required";
      // Execution channel: policy/schema denials come back as results;
      // an approval gate is a successful (non-error) tool outcome.
      return {
        resultType: "complete",
        content: [{ type: "text", text }],
        isError: !(outcome.status === "succeeded" || awaitingApproval),
      };
    }
    if (method === "resources/list") {
      return { resultType: "complete", resources: sandbox.listResources(), ttlMs: 0, cacheScope: "private" };
    }
    if (method === "resources/read") {
      const uri = params.uri;
      if (typeof uri !== "string" || uri.length === 0) {
        return { __error: { code: -32602, message: "Invalid params: resources/read requires a uri string." } };
      }
      const resource = sandbox.readResource(uri);
      if (!resource) {
        // Documented lesson mapping: allowlist misses return an
        // execution-error result (contents empty) rather than a
        // protocol error, mirroring the sandbox's own capture.
        return { resultType: "complete", contents: [], isError: true };
      }
      return {
        resultType: "complete",
        contents: [{ uri: resource.uri, mimeType: resource.mimeType, text: resource.text }],
      };
    }
    return { __error: { code: -32601, message: `Method not found: ${method}` } };
  }

  async function handleObject(message: unknown): Promise<Record<string, unknown> | null> {
    if (!isPlainRecord(message)) {
      return errorFrame(null, -32600, "Invalid Request: expected a JSON-RPC object.");
    }
    const id = validId(message.id);
    const method = message.method;
    if (message.jsonrpc !== "2.0" || typeof method !== "string") {
      return errorFrame(id, -32600, "Invalid Request: jsonrpc must be \"2.0\" and method a string.");
    }
    const isNotification = id === null;
    const params = isPlainRecord(message.params) ? message.params : {};
    if (isNotification) {
      // Notifications are never answered, whatever they carry.
      return null;
    }
    const meta = isPlainRecord(params._meta) ? params._meta : {};
    const requestedUnknown = meta["io.modelcontextprotocol/protocolVersion"];
    const requested = typeof requestedUnknown === "string" ? requestedUnknown : "";
    if (!supported.includes(requested)) {
      return errorFrame(id, -32022, "Unsupported protocol version", {
        supported: [...supported],
        requested,
      });
    }
    const outcome = await dispatch(method, params);
    if ("__error" in outcome) {
      const { code, message: text, data } = outcome.__error as { code: number; message: string; data?: unknown };
      return errorFrame(id, code, text, data);
    }
    return successFrame(id, outcome);
  }

  return {
    async handleMessage(text: string): Promise<string | null> {
      let parsed: unknown;
      try {
        parsed = JSON.parse(text);
      } catch {
        return JSON.stringify(errorFrame(null, -32700, "Parse error: invalid JSON."));
      }
      const response = await handleObject(parsed);
      return response === null ? null : JSON.stringify(response);
    },
    handleObject,
  };
}

/**
 * One end of an in-memory wire pair. Delivery is asynchronous
 * (microtask) to keep ordering honest; closing either end stops
 * further delivery in both directions.
 */
export function createInMemoryWirePair(): [McpWireTransport, McpWireTransport] {
  let closed = false;
  const listeners: Array<Array<(text: string) => void>> = [[], []];
  const makeEnd = (index: 0 | 1): McpWireTransport => ({
    send(text: string): void {
      if (closed) return;
      const targets = listeners[index === 0 ? 1 : 0] as Array<(text: string) => void>;
      queueMicrotask(() => {
        if (closed) return;
        for (const listener of targets) listener(text);
      });
    },
    onMessage(listener: (text: string) => void): void {
      (listeners[index] as Array<(text: string) => void>).push(listener);
    },
    close(): void {
      closed = true;
    },
  });
  return [makeEnd(0), makeEnd(1)];
}

export function connectWireServer(server: McpWireServer, transport: McpWireTransport): () => void {
  let active = true;
  transport.onMessage((text) => {
    void (async () => {
      const response = await server.handleMessage(text);
      if (active && response !== null) transport.send(response);
    })();
  });
  return () => {
    active = false;
    transport.close();
  };
}

/** Wrap a transport so every frame in both directions is observed (for transcripts). */
export function tapTransport(
  inner: McpWireTransport,
  observe: (direction: "out" | "in", text: string) => void,
): McpWireTransport {
  let listener: ((text: string) => void) | null = null;
  inner.onMessage((text) => {
    observe("in", text);
    listener?.(text);
  });
  return {
    send(text: string): void {
      observe("out", text);
      inner.send(text);
    },
    onMessage(next: (text: string) => void): void {
      listener = next;
    },
    close(): void {
      inner.close();
    },
  };
}

export interface McpWireClientOptions {
  protocolVersion?: string;
  clientInfo?: { name: string; version: string };
}

export class McpWireClient {
  readonly #transport: McpWireTransport;
  readonly #protocolVersion: string;
  readonly #clientInfo: { name: string; version: string };
  #nextId = 1;
  readonly #pending = new Map<JsonRpcId, { resolve: (value: WireResult) => void; reject: (error: McpProtocolError) => void }>();

  constructor(transport: McpWireTransport, options?: McpWireClientOptions) {
    this.#transport = transport;
    this.#protocolVersion = options?.protocolVersion ?? MCP_PROTOCOL_VERSION;
    this.#clientInfo = options?.clientInfo ?? { name: "confluence-mcp-wire-lesson", version: "1.0.0" };
    transport.onMessage((text) => {
      let parsed: unknown;
      try {
        parsed = JSON.parse(text);
      } catch {
        return;
      }
      if (!isPlainRecord(parsed)) return;
      const id = validId(parsed.id);
      if (id === null) return;
      const pending = this.#pending.get(id);
      if (!pending) return;
      this.#pending.delete(id);
      if (isPlainRecord(parsed.error)) {
        const { code, message, data } = parsed.error as { code?: unknown; message?: unknown; data?: unknown };
        pending.reject(new McpProtocolError(
          typeof code === "number" ? code : -32603,
          typeof message === "string" ? message : "JSON-RPC error",
          data,
        ));
      } else if (isPlainRecord(parsed.result)) {
        pending.resolve(parsed.result);
      } else {
        pending.reject(new McpProtocolError(-32603, "Malformed JSON-RPC response."));
      }
    });
  }

  request(method: string, params: Record<string, unknown> = {}): Promise<WireResult> {
    const id = this.#nextId;
    this.#nextId += 1;
    const frame = {
      jsonrpc: "2.0",
      id,
      method,
      params: {
        ...params,
        _meta: {
          "io.modelcontextprotocol/protocolVersion": this.#protocolVersion,
          "io.modelcontextprotocol/clientInfo": this.#clientInfo,
          "io.modelcontextprotocol/clientCapabilities": {},
        },
      },
    };
    const promise = new Promise<WireResult>((resolve, reject) => {
      this.#pending.set(id, { resolve, reject });
    });
    this.#transport.send(JSON.stringify(frame));
    return promise;
  }

  notify(method: string, params: Record<string, unknown> = {}): void {
    this.#transport.send(JSON.stringify({
      jsonrpc: "2.0",
      method,
      params: {
        ...params,
        _meta: {
          "io.modelcontextprotocol/protocolVersion": this.#protocolVersion,
          "io.modelcontextprotocol/clientInfo": this.#clientInfo,
          "io.modelcontextprotocol/clientCapabilities": {},
        },
      },
    }));
  }

  ping(): Promise<WireResult> {
    return this.request("ping");
  }

  listTools(): Promise<WireResult> {
    return this.request("tools/list");
  }

  callTool(name: string, args: Record<string, unknown>): Promise<WireResult> {
    return this.request("tools/call", { name, arguments: args });
  }

  listResources(): Promise<WireResult> {
    return this.request("resources/list");
  }

  readResource(uri: string): Promise<WireResult> {
    return this.request("resources/read", { uri });
  }
}
