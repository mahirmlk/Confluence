import test from "node:test";
import assert from "node:assert/strict";
import { MCP_DEMO_LIMITS, MCP_DEMO_RESOURCE_URI, MCP_PROTOCOL_VERSION, McpGuardrailSandbox } from "@confluence/agent-core/guardrails";
import { isGuardrailsSessionSnapshot } from "@confluence/agent-core/guardrails-contract";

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
  assert.equal(sandbox.getLastExchange()?.request.method, "approval/decision");
  assert.equal(sandbox.getLastExchange()?.request.params.decision, "approve");
});

test("denying a pending write leaves the sink untouched and records the decision", () => {
  const sandbox = new McpGuardrailSandbox();
  const request = sandbox.callTool("save_demo_draft", { text: "Do not save me" });
  assert.equal(sandbox.denyDemoWrite(request.approvalId), true);
  assert.deepEqual(sandbox.getDrafts(), []);
  assert.equal(sandbox.getAuditEvents().at(-1)?.outcome, "rejected");
  assert.equal(sandbox.getLastExchange()?.request.method, "approval/decision");
});

test("only one approval can be pending and repeated approvals cannot exceed the draft count or byte budget", () => {
  const sandbox = new McpGuardrailSandbox();
  const first = sandbox.callTool("save_demo_draft", { text: "first" });
  assert.equal(first.status, "approval-required");
  assert.equal(sandbox.callTool("save_demo_draft", { text: "replacement" }).status, "denied");
  assert.equal(sandbox.getPendingApproval()?.id, first.approvalId);
  assert.equal(sandbox.approveDemoWrite(first.approvalId).status, "succeeded");
  for (let index = 1; index < MCP_DEMO_LIMITS.maxDrafts; index += 1) {
    const request = sandbox.callTool("save_demo_draft", { text: "x".repeat(MCP_DEMO_LIMITS.maxDraftChars) });
    assert.equal(request.status, "approval-required");
    assert.equal(sandbox.approveDemoWrite(request.approvalId).status, "succeeded");
  }
  assert.equal(sandbox.getDrafts().length, MCP_DEMO_LIMITS.maxDrafts);
  assert.equal(sandbox.callTool("save_demo_draft", { text: "ninth" }).status, "denied");
  assert.equal(new TextEncoder().encode(sandbox.getDrafts().join("")).byteLength <= MCP_DEMO_LIMITS.maxDraftBytes, true);
});

test("oversized or malformed tool payloads are rejected without retaining their raw request", () => {
  const sandbox = new McpGuardrailSandbox();
  const rawMarker = `raw-request-${"x".repeat(MCP_DEMO_LIMITS.maxCommandBytes + 1)}`;
  const result = sandbox.callTool("unknown-" + "x".repeat(80), { payload: rawMarker });
  assert.equal(result.status, "failed");
  assert.equal(JSON.stringify(sandbox.getLastExchange()).includes(rawMarker), false);
  assert.deepEqual(sandbox.getDrafts(), []);
});

test("audit trail is bounded", () => {
  const sandbox = new McpGuardrailSandbox();
  for (let index = 0; index < MCP_DEMO_LIMITS.maxAuditEvents + 10; index += 1) sandbox.discover();
  assert.equal(sandbox.getAuditEvents().length, MCP_DEMO_LIMITS.maxAuditEvents);
});

test("a non-approval command clears stale result state, preserves a pending approval, and advances the session", () => {
  const sandbox = new McpGuardrailSandbox();
  const sessionId = "00000000-0000-4000-8000-000000000001";
  const pending = sandbox.apply({
    sessionId, requestId: 1, expectedStateVersion: 0,
    action: { type: "tools/call", name: "save_demo_draft", arguments: { text: "Keep this pending draft." } },
  });
  assert.equal(pending.result?.status, "approval-required");
  assert.ok(pending.pendingApproval);
  assert.equal(isGuardrailsSessionSnapshot(pending), true);

  const listed = sandbox.apply({ sessionId, requestId: 2, expectedStateVersion: 1, action: { type: "tools/list" } });
  assert.equal(listed.stateVersion, 2);
  assert.equal(listed.result, null);
  assert.deepEqual(listed.pendingApproval, pending.pendingApproval);
  assert.equal(listed.exchange?.request.method, "tools/list");
  assert.equal(isGuardrailsSessionSnapshot(listed), true);

  const approved = sandbox.apply({
    sessionId, requestId: 3, expectedStateVersion: 2,
    action: { type: "approval/decision", approvalId: pending.pendingApproval.id, decision: "approve" },
  });
  assert.equal(approved.stateVersion, 3);
  assert.deepEqual(approved.drafts, ["Keep this pending draft."]);
  assert.equal(isGuardrailsSessionSnapshot(approved), true);
});
