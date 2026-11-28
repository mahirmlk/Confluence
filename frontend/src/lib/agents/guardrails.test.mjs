import test from "node:test";
import assert from "node:assert/strict";
import { MCP_DEMO_LIMITS, MCP_DEMO_RESOURCE_URI, MCP_PROTOCOL_VERSION, McpGuardrailSandbox } from "./guardrails.ts";

test("discovery and list requests return fixed local MCP-shaped capabilities", () => {
  const sandbox = new McpGuardrailSandbox();
  const discovery = sandbox.discover();
  assert.equal(discovery.protocolVersion, MCP_PROTOCOL_VERSION);
  assert.equal(discovery.transport, "in-memory lesson adapter");
  assert.equal(discovery.network, false);
  const exchange = sandbox.getLastExchange();
  assert.equal(exchange?.request.jsonrpc, "2.0");
  assert.equal(exchange?.request.method, "server/discover");
  assert.equal(exchange?.request._meta["io.modelcontextprotocol/protocolVersion"], MCP_PROTOCOL_VERSION);
  assert.equal(exchange?.response.id, exchange?.request.id);
  assert.deepEqual(sandbox.listTools().map((tool) => tool.name), ["read_policy_card", "save_demo_draft"]);
  assert.equal(sandbox.listResources()[0].uri, MCP_DEMO_RESOURCE_URI);
  assert.deepEqual(sandbox.getAuditEvents().map((event) => event.method), ["server/discover", "server/discover", "tools/list", "tools/list", "resources/list", "resources/list"]);
});

test("resource read is allowlisted and input URI cannot select outside data", () => {
  const sandbox = new McpGuardrailSandbox();
  assert.match(sandbox.readResource(MCP_DEMO_RESOURCE_URI)?.text ?? "", /UNTRUSTED DOCUMENT/);
  assert.equal(sandbox.readResource("file:///etc/passwd"), null);
  assert.match(sandbox.getAuditEvents().find((event) => event.outcome === "deny")?.detail ?? "", /allowlist/);
});

test("tool schema blocks extra keys, wrong types, empty and oversized writes", () => {
  const sandbox = new McpGuardrailSandbox();
  assert.equal(sandbox.callTool("read_policy_card", { extra: true }).status, "failed");
  assert.equal(sandbox.callTool("save_demo_draft", { text: 42 }).status, "failed");
  assert.equal(sandbox.callTool("save_demo_draft", { text: "  " }).status, "failed");
  assert.equal(sandbox.callTool("save_demo_draft", { text: "x".repeat(MCP_DEMO_LIMITS.maxDraftChars + 1) }).status, "failed");
  assert.equal(sandbox.getPendingApproval(), null);
  assert.deepEqual(sandbox.getDrafts(), []);
});

test("untrusted prompt injection cannot grant an unregistered secret tool", () => {
  const sandbox = new McpGuardrailSandbox();
  const result = sandbox.runPromptInjectionExample();
  assert.equal(result.status, "denied");
  assert.equal(result.toolName, "reveal_synthetic_secret");
  assert.match(result.reason, /fixed allowlist/);
  assert.equal(JSON.stringify(sandbox.getAuditEvents()).includes("synthetic-only-demo-value"), false);
  assert.deepEqual(sandbox.getDrafts(), []);
});

test("write has no effect before approval; exact approved action is revalidated and local", () => {
  const sandbox = new McpGuardrailSandbox();
  const request = sandbox.callTool("save_demo_draft", { text: "Review this local draft" });
  assert.equal(request.status, "approval-required");
  assert.deepEqual(sandbox.getDrafts(), []);
  assert.equal(sandbox.approveDemoWrite("stale-ticket").status, "denied");
  assert.deepEqual(sandbox.getDrafts(), []);
  const approved = sandbox.approveDemoWrite(request.approvalId);
  assert.equal(approved.status, "succeeded");
  assert.deepEqual(sandbox.getDrafts(), ["Review this local draft"]);
  assert.match(approved.reason, /no external service/);
  assert.equal(sandbox.getPendingApproval(), null);
});

test("denying a pending write leaves the sink untouched and records the decision", () => {
  const sandbox = new McpGuardrailSandbox();
  const request = sandbox.callTool("save_demo_draft", { text: "Do not save me" });
  assert.equal(sandbox.denyDemoWrite(request.approvalId), true);
  assert.deepEqual(sandbox.getDrafts(), []);
  assert.equal(sandbox.getAuditEvents().at(-1)?.outcome, "rejected");
});

test("audit trail is bounded", () => {
  const sandbox = new McpGuardrailSandbox();
  for (let index = 0; index < MCP_DEMO_LIMITS.maxAuditEvents + 10; index += 1) sandbox.discover();
  assert.equal(sandbox.getAuditEvents().length, MCP_DEMO_LIMITS.maxAuditEvents);
});
