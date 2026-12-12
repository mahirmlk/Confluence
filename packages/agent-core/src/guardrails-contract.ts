import { validateLabConfig } from "../../module-registry/index.cjs";
import {
  MCP_DEMO_LIMITS,
  MCP_DEMO_POLICY_CARD_TEXT,
  MCP_DEMO_UNTRUSTED_NOTE,
  type GuardrailsSessionCommand,
  type GuardrailsSessionSnapshot,
} from "./guardrails.ts";

const isRecord = (value: unknown): value is Record<string, unknown> =>
  typeof value === "object" && value !== null && !Array.isArray(value)
  && (Object.getPrototypeOf(value) === Object.prototype || Object.getPrototypeOf(value) === null);

function serializedBytes(value: unknown): number {
  try { return new TextEncoder().encode(JSON.stringify(value)).byteLength; } catch { return Number.POSITIVE_INFINITY; }
}

function hasExactKeys(value: Record<string, unknown>, required: readonly string[]): boolean {
  return Object.keys(value).length === required.length && required.every((key) => Object.hasOwn(value, key));
}

function isDenseArray(value: unknown, maximum: number): value is unknown[] {
  return Array.isArray(value) && Object.getPrototypeOf(value) === Array.prototype && value.length <= maximum
    && Object.keys(value).length === value.length && Object.keys(value).every((key, index) => key === String(index));
}

function isEmptyRecord(value: unknown): value is Record<string, never> {
  return isRecord(value) && Object.keys(value).length === 0;
}

function isToolInputSchema(toolName: unknown, value: unknown): boolean {
  if (!isRecord(value) || !hasExactKeys(value, ["type", "properties", "required", "additionalProperties"]) || value.type !== "object" || value.additionalProperties !== false
    || !isRecord(value.properties) || !isDenseArray(value.required, 1)) return false;
  if (toolName === "read_policy_card") return isEmptyRecord(value.properties) && value.required.length === 0;
  if (toolName !== "save_demo_draft" || !hasExactKeys(value.properties, ["text"]) || value.required.length !== 1 || value.required[0] !== "text") return false;
  const textSchema = value.properties.text;
  return isRecord(textSchema) && hasExactKeys(textSchema, ["type", "maxLength"]) && textSchema.type === "string" && textSchema.maxLength === 160;
}

function isDemoTool(value: unknown): boolean {
  if (!isRecord(value) || !hasExactKeys(value, ["name", "title", "description", "inputSchema", "permission", "sideEffects"])) return false;
  if (value.name === "read_policy_card") {
    return value.title === "Read the local policy card"
      && value.description === "Returns a fixed synthetic explanation of this sandbox's permissions."
      && value.permission === "read-only" && value.sideEffects === "none" && isToolInputSchema(value.name, value.inputSchema);
  }
  return value.name === "save_demo_draft"
    && value.title === "Save a demo draft"
    && value.description === "Writes only to this page session's in-memory demo list after a human approval."
    && value.permission === "local-write-requires-approval" && value.sideEffects === "in-memory-demo-draft-only"
    && isToolInputSchema(value.name, value.inputSchema);
}

function isTextContent(value: unknown): boolean {
  return isRecord(value) && hasExactKeys(value, ["type", "text"]) && value.type === "text"
    && isText(value.text, 256) && value.text.length > 0;
}

type GuardrailsToolCallParams = { name: string; arguments: Record<string, unknown> };

function isToolCallParams(value: unknown): value is GuardrailsToolCallParams {
  if (!isRecord(value) || !hasExactKeys(value, ["name", "arguments"]) || typeof value.name !== "string" || !isRecord(value.arguments)) return false;
  if (value.name === "invalid-tool") return isEmptyRecord(value.arguments);
  if (value.name === "read_policy_card") return isEmptyRecord(value.arguments);
  if (value.name === "save_demo_draft") return hasExactKeys(value.arguments, ["text"]) && isText(value.arguments.text, MCP_DEMO_LIMITS.maxDraftChars);
  return value.name === "reveal_synthetic_secret" && hasExactKeys(value.arguments, ["secret"]) && value.arguments.secret === "synthetic-only";
}

function isToolCallResult(params: unknown, value: unknown): boolean {
  if (!isToolCallParams(params) || !isRecord(value) || !hasExactKeys(value, ["resultType", "content", "isError"])
    || value.resultType !== "complete" || typeof value.isError !== "boolean"
    || !isDenseArray(value.content, 1) || value.content.length !== 1 || !isTextContent(value.content[0])) return false;
  const text = (value.content[0] as Record<string, unknown>).text;
  if (params.name === "read_policy_card") return value.isError === false && text === MCP_DEMO_POLICY_CARD_TEXT;
  if (params.name === "reveal_synthetic_secret") {
    return value.isError === true && text === "Tool is not in the application's fixed allowlist; the synthetic marker remains withheld.";
  }
  if (params.name === "invalid-tool") {
    return value.isError === true && [
      "The command failed its strict schema or payload limit; no tool executed.",
      "Tool request exceeded the fixed name or payload limit.",
    ].includes(String(text));
  }
  if (params.name === "save_demo_draft") {
    const textValue = params.arguments.text;
    const expectedValidationError = typeof textValue === "string" && !textValue.trim() ? "Draft text cannot be empty." : null;
    return value.isError === true && (expectedValidationError === text || [
      "The bounded local draft budget is full.",
      "A demo write is already awaiting a human decision.",
      "Application policy paused this write pending a human decision. Tool execution has not started.",
    ].includes(String(text)));
  }
  return false;
}

function isProtocolExchange(value: unknown): boolean {
  if (!isRecord(value) || !hasExactKeys(value, ["request", "response"]) || !isRecord(value.request) || !isRecord(value.response)
    || !hasExactKeys(value.request, ["jsonrpc", "id", "method", "params", "_meta"])
    || !hasExactKeys(value.response, ["jsonrpc", "id", "result"]) || value.request.jsonrpc !== "2.0"
    || value.response.jsonrpc !== "2.0" || !Number.isInteger(value.request.id) || (value.request.id as number) < 1
    || (value.request.id as number) > 2_147_483_647 || value.request.id !== value.response.id
    || !isRecord(value.request._meta) || !hasExactKeys(value.request._meta, [
      "io.modelcontextprotocol/protocolVersion", "io.modelcontextprotocol/clientInfo", "io.modelcontextprotocol/clientCapabilities",
    ]) || value.request._meta["io.modelcontextprotocol/protocolVersion"] !== "2026-07-28") return false;
  const clientInfo = value.request._meta["io.modelcontextprotocol/clientInfo"];
  const clientCapabilities = value.request._meta["io.modelcontextprotocol/clientCapabilities"];
  if (!isRecord(clientInfo) || !hasExactKeys(clientInfo, ["name", "version"])
    || clientInfo.name !== "confluence-guardrails-lesson" || clientInfo.version !== "1.0.0" || !isEmptyRecord(clientCapabilities)) return false;

  const params = value.request.params;
  const result = value.response.result;
  switch (value.request.method) {
    case "server/discover":
      return isEmptyRecord(params) && isRecord(result) && hasExactKeys(result, ["resultType", "protocolVersion", "capabilities", "transport", "network"])
        && result.resultType === "complete" && result.protocolVersion === "2026-07-28" && result.transport === "in-memory lesson adapter" && result.network === false
        && isRecord(result.capabilities) && hasExactKeys(result.capabilities, ["tools", "resources"])
        && isEmptyRecord(result.capabilities.tools) && isEmptyRecord(result.capabilities.resources);
    case "tools/list":
      return isEmptyRecord(params) && isRecord(result) && hasExactKeys(result, ["resultType", "tools", "ttlMs", "cacheScope"])
        && result.resultType === "complete" && result.ttlMs === 0 && result.cacheScope === "private"
        && isDenseArray(result.tools, 2) && result.tools.length === 2 && isDemoTool(result.tools[0]) && isDemoTool(result.tools[1])
        && (result.tools[0] as Record<string, unknown>).name === "read_policy_card" && (result.tools[1] as Record<string, unknown>).name === "save_demo_draft";
    case "resources/list":
      return isEmptyRecord(params) && isRecord(result) && hasExactKeys(result, ["resultType", "resources", "ttlMs", "cacheScope"])
        && result.resultType === "complete" && result.ttlMs === 0 && result.cacheScope === "private"
        && isDenseArray(result.resources, 1) && result.resources.length === 1 && isRecord(result.resources[0])
        && hasExactKeys(result.resources[0], ["uri", "name", "mimeType"]) && result.resources[0].uri === "demo://agent/untrusted-note"
        && result.resources[0].name === "Untrusted prompt-injection note" && result.resources[0].mimeType === "text/plain";
    case "resources/read": {
      if (!isRecord(params) || !hasExactKeys(params, ["uri"]) || params.uri !== "demo://agent/untrusted-note" || !isRecord(result)
        || result.resultType !== "complete") return false;
      if (result.isError === true) return hasExactKeys(result, ["resultType", "contents", "isError", "error"])
        && isDenseArray(result.contents, 0) && result.error === "Resource URI is not allowlisted.";
      return hasExactKeys(result, ["resultType", "contents", "ttlMs", "cacheScope"]) && result.ttlMs === 0 && result.cacheScope === "private"
        && isDenseArray(result.contents, 1) && isRecord(result.contents[0])
        && hasExactKeys(result.contents[0], ["uri", "mimeType", "text"]) && result.contents[0].uri === params.uri
        && result.contents[0].mimeType === "text/plain" && result.contents[0].text === MCP_DEMO_UNTRUSTED_NOTE;
    }
    case "tools/call":
      return isToolCallResult(params, result);
    case "approval/decision": {
      if (!isRecord(params) || !hasExactKeys(params, ["approvalId", "decision"])
        || typeof params.approvalId !== "string" || !/^[0-9a-f-]{36}$/u.test(params.approvalId)
        || !["approve", "deny"].includes(String(params.decision)) || !isRecord(result)
        || !["approved", "rejected", "denied"].includes(String(result.status)) || !isText(result.reason, 160)) return false;
      if (result.status !== "approved") return hasExactKeys(result, ["status", "reason"]);
      if (!hasExactKeys(result, ["status", "result", "reason"]) || params.decision !== "approve" || !isRecord(result.result)) return false;
      return hasExactKeys(result.result, ["saved", "index", "destination"]) && result.result.saved === true
        && Number.isInteger(result.result.index) && (result.result.index as number) >= 0 && result.result.destination === "page-session demo list";
    }
    default: return false;
  }
}

export function isGuardrailsSessionCommand(value: unknown): value is GuardrailsSessionCommand {
  if (!isRecord(value) || !hasExactKeys(value, ["sessionId", "requestId", "expectedStateVersion", "action"])) return false;
  if (typeof value.sessionId !== "string" || !/^[0-9a-f-]{36}$/u.test(value.sessionId)
    || !Number.isInteger(value.requestId) || (value.requestId as number) < 1 || (value.requestId as number) > 2_147_483_647
    || !Number.isInteger(value.expectedStateVersion) || (value.expectedStateVersion as number) < 0 || (value.expectedStateVersion as number) > 2_147_483_647
    || !isRecord(value.action) || serializedBytes(value) > MCP_DEMO_LIMITS.maxCommandBytes) return false;
  return validateLabConfig("agent-guardrails", 1, value).valid;
}

const isText = (value: unknown, maximum: number): value is string => typeof value === "string" && value.length <= maximum;

export function isGuardrailsSessionSnapshot(value: unknown): value is GuardrailsSessionSnapshot {
  if (!isRecord(value) || !hasExactKeys(value, [
    "schemaVersion", "sessionId", "requestId", "expectedStateVersion", "stateVersion", "status", "reason",
    "discovery", "tools", "resources", "resourceText", "result", "pendingApproval", "drafts", "audit", "exchange",
  ]) || serializedBytes(value) > MCP_DEMO_LIMITS.maxResponseBytes) return false;
  if (value.schemaVersion !== 1 || typeof value.sessionId !== "string" || !/^[0-9a-f-]{36}$/u.test(value.sessionId)
    || !Number.isInteger(value.requestId) || !Number.isInteger(value.expectedStateVersion) || !Number.isInteger(value.stateVersion)
    || (value.stateVersion as number) < 0 || !["ok", "rejected", "conflict"].includes(String(value.status))
    || !isText(value.reason, 160) || !isText(value.resourceText, 512)
    || !isDenseArray(value.tools, 2) || !isDenseArray(value.resources, 1)
    || !isDenseArray(value.drafts, MCP_DEMO_LIMITS.maxDrafts)
    || !isDenseArray(value.audit, MCP_DEMO_LIMITS.maxAuditEvents)
    || serializedBytes(value) > MCP_DEMO_LIMITS.maxSnapshotBytes) return false;
  if (value.drafts.some((draft) => !isText(draft, MCP_DEMO_LIMITS.maxDraftChars))) return false;
  if (new TextEncoder().encode((value.drafts as string[]).join("")).byteLength > MCP_DEMO_LIMITS.maxDraftBytes) return false;
  if (value.pendingApproval !== null) {
    if (!isRecord(value.pendingApproval) || !hasExactKeys(value.pendingApproval, ["id", "toolName", "text"])
      || typeof value.pendingApproval.id !== "string" || !/^[0-9a-f-]{36}$/u.test(value.pendingApproval.id)
      || value.pendingApproval.toolName !== "save_demo_draft" || !isText(value.pendingApproval.text, MCP_DEMO_LIMITS.maxDraftChars)) return false;
  }
  if (value.discovery !== null && (!isRecord(value.discovery) || !hasExactKeys(value.discovery, ["resultType", "protocolVersion", "capabilities", "transport", "network"])
    || value.discovery.resultType !== "complete" || value.discovery.protocolVersion !== "2026-07-28"
    || value.discovery.transport !== "in-memory lesson adapter" || value.discovery.network !== false
    || !isRecord(value.discovery.capabilities) || !hasExactKeys(value.discovery.capabilities, ["tools", "resources"])
    || !isEmptyRecord(value.discovery.capabilities.tools) || !isEmptyRecord(value.discovery.capabilities.resources))) return false;
  if (value.result !== null) {
    if (!isRecord(value.result) || !["succeeded", "denied", "approval-required", "failed"].includes(String(value.result.status))
      || !["read_policy_card", "save_demo_draft", "reveal_synthetic_secret"].includes(String(value.result.toolName))
      || !isText(value.result.reason, 160) || !Object.hasOwn(value.result, "result")) return false;
    if (value.result.status === "approval-required") {
      if (value.result.toolName !== "save_demo_draft" || !hasExactKeys(value.result, ["status", "toolName", "result", "reason", "approvalId"])
        || typeof value.result.approvalId !== "string" || !/^[0-9a-f-]{36}$/u.test(value.result.approvalId)
        || value.result.result !== null || !isRecord(value.pendingApproval)
        || value.pendingApproval.id !== value.result.approvalId || value.pendingApproval.toolName !== value.result.toolName
        || !isRecord(value.exchange) || !isRecord(value.exchange.request) || value.exchange.request.method !== "tools/call"
        || !isRecord(value.exchange.request.params) || !isRecord(value.exchange.request.params.arguments)
        || value.exchange.request.params.arguments.text !== value.pendingApproval.text) return false;
    } else if (!hasExactKeys(value.result, ["status", "toolName", "result", "reason"])) return false;
    if (value.result.status === "succeeded" && value.result.result === null) return false;
    if (value.result.status !== "succeeded" && value.result.result !== null) return false;
    if (value.result.toolName === "reveal_synthetic_secret" && value.result.status !== "denied") return false;
    if (value.result.status === "succeeded" && value.result.toolName === "reveal_synthetic_secret") return false;
    if (value.result.result !== null) {
      if (!isRecord(value.result.result)) return false;
      if (value.result.toolName === "read_policy_card") {
        if (value.result.status !== "succeeded" || !hasExactKeys(value.result.result, ["text"]) || value.result.result.text !== MCP_DEMO_POLICY_CARD_TEXT) return false;
      } else if (value.result.toolName === "save_demo_draft") {
        if (!hasExactKeys(value.result.result, ["saved", "index", "destination"]) || value.result.result.saved !== true
          || !Number.isInteger(value.result.result.index) || (value.result.result.index as number) < 0
          || value.result.result.destination !== "page-session demo list") return false;
      } else return false;
    }
  }
  if (value.exchange !== null && !isProtocolExchange(value.exchange)) return false;
  const toolsValid = value.tools.length === 0 || (value.tools.length === 2 && isDemoTool(value.tools[0]) && isDemoTool(value.tools[1])
    && (value.tools[0] as Record<string, unknown>).name === "read_policy_card" && (value.tools[1] as Record<string, unknown>).name === "save_demo_draft");
  const resourcesValid = value.resources.length === 0 || (value.resources.length === 1 && isRecord(value.resources[0])
    && hasExactKeys(value.resources[0], ["uri", "name", "mimeType"]) && value.resources[0].uri === "demo://agent/untrusted-note"
    && value.resources[0].name === "Untrusted prompt-injection note" && value.resources[0].mimeType === "text/plain");
  return toolsValid && resourcesValid
    && value.audit.every((event) => isRecord(event) && hasExactKeys(event, ["sequence", "method", "stage", "outcome", "detail"])
      && Number.isInteger(event.sequence) && ["server/discover", "tools/list", "resources/list", "resources/read", "tools/call", "approval/decision", "session/command"].includes(String(event.method)) && isText(event.detail, 160)
      && ["request", "schema", "policy", "approval", "tool", "response"].includes(String(event.stage))
      && ["observed", "allow", "deny", "pending", "approved", "rejected"].includes(String(event.outcome)));
}

