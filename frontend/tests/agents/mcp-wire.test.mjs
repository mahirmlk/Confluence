import assert from "node:assert/strict";
import test from "node:test";
import {
  MCP_WIRE_SUPPORTED_VERSIONS,
  McpProtocolError,
  McpWireClient,
  connectWireServer,
  createInMemoryWirePair,
  createMcpWireServer,
} from "@confluence/agent-core/mcp-wire";
import { MCP_PROTOCOL_VERSION } from "@confluence/agent-core/guardrails";

function wire(clientOptions) {
  const [clientEnd, serverEnd] = createInMemoryWirePair();
  const server = createMcpWireServer();
  const disconnect = connectWireServer(server, serverEnd);
  const client = new McpWireClient(clientEnd, clientOptions);
  return { client, server, disconnect, clientEnd, serverEnd };
}

test("supported versions pin the stateless 2026-07-28 revision first", () => {
  assert.equal(MCP_WIRE_SUPPORTED_VERSIONS[0], MCP_PROTOCOL_VERSION);
  assert.equal(MCP_PROTOCOL_VERSION, "2026-07-28");
  assert.ok(MCP_WIRE_SUPPORTED_VERSIONS.includes("2025-11-25"));
});

test("ping returns resultType complete with serverInfo in _meta", async () => {
  const { client, disconnect } = wire();
  const result = await client.ping();
  assert.equal(result.resultType, "complete");
  assert.equal(result._meta["io.modelcontextprotocol/serverInfo"].name, "confluence-guardrails-lesson");
  disconnect();
});

test("tools/list returns the sandbox registry in MCP tool shape", async () => {
  const { client, disconnect } = wire();
  const result = await client.listTools();
  const names = result.tools.map((t) => t.name);
  assert.deepEqual(names.sort(), ["read_policy_card", "save_demo_draft"]);
  const save = result.tools.find((t) => t.name === "save_demo_draft");
  assert.equal(save.inputSchema.type, "object");
  assert.deepEqual(save.inputSchema.required, ["text"]);
  disconnect();
});

test("tools/call success returns a non-error text result", async () => {
  const { client, disconnect } = wire();
  const result = await client.callTool("read_policy_card", {});
  assert.equal(result.resultType, "complete");
  assert.equal(result.isError, false);
  assert.equal(result.content[0].type, "text");
  assert.match(result.content[0].text, /policy|permission/i);
  disconnect();
});

test("unknown tool is a protocol error -32602, not a tool result", async () => {
  const { client, disconnect } = wire();
  await assert.rejects(client.callTool("no_such_tool", {}), (error) => {
    assert.ok(error instanceof McpProtocolError);
    assert.equal(error.code, -32602);
    assert.match(error.message, /Unknown tool: no_such_tool/u);
    return true;
  });
  disconnect();
});

test("schema denial is an execution-error result (isError true), not a protocol error", async () => {
  const { client, disconnect } = wire();
  const result = await client.callTool("save_demo_draft", { text: "x".repeat(500) });
  assert.equal(result.resultType, "complete");
  assert.equal(result.isError, true);
  assert.match(result.content[0].text, /limited to/u);
  disconnect();
});

test("write tool stops at the approval gate as a non-error result", async () => {
  const { client, disconnect } = wire();
  const result = await client.callTool("save_demo_draft", { text: "a short draft" });
  assert.equal(result.isError, false);
  assert.match(result.content[0].text, /approval/u);
  disconnect();
});

test("unsupported protocol version answers -32022 with supported + requested data", async () => {
  const { client, disconnect } = wire({ protocolVersion: "1900-01-01" });
  await assert.rejects(client.ping(), (error) => {
    assert.ok(error instanceof McpProtocolError);
    assert.equal(error.code, -32022);
    assert.deepEqual(error.data.supported, [...MCP_WIRE_SUPPORTED_VERSIONS]);
    assert.equal(error.data.requested, "1900-01-01");
    return true;
  });
  disconnect();
});

test("missing protocol version is also -32022 with empty requested", async () => {
  const server = createMcpWireServer();
  const response = await server.handleObject({ jsonrpc: "2.0", id: 9, method: "ping", params: {} });
  assert.equal(response.error.code, -32022);
  assert.equal(response.error.data.requested, "");
  assert.deepEqual(response.error.data.supported, [...MCP_WIRE_SUPPORTED_VERSIONS]);
});

test("malformed JSON answers -32700 with id null; wrong jsonrpc answers -32600", async () => {
  const server = createMcpWireServer();
  const parseError = JSON.parse(await server.handleMessage("{not json"));
  assert.equal(parseError.jsonrpc, "2.0");
  assert.equal(parseError.id, null);
  assert.equal(parseError.error.code, -32700);
  const invalid = await server.handleObject({ jsonrpc: "1.0", id: 3, method: "ping", params: {} });
  assert.equal(invalid.error.code, -32600);
  assert.equal(invalid.id, 3);
});

test("unknown method answers -32601; notifications are never answered", async () => {
  const { client, server, disconnect } = wire();
  await assert.rejects(client.request("tools/nope"), (error) => {
    assert.equal(error.code, -32601);
    return true;
  });
  const notification = await server.handleObject({
    jsonrpc: "2.0",
    method: "notifications/cancelled",
    params: { _meta: { "io.modelcontextprotocol/protocolVersion": MCP_PROTOCOL_VERSION } },
  });
  assert.equal(notification, null);
  disconnect();
});

test("resources/list and resources/read delegate to the sandbox allowlist", async () => {
  const { client, disconnect } = wire();
  const listed = await client.listResources();
  assert.equal(listed.resources.length, 1);
  const ok = await client.readResource(listed.resources[0].uri);
  assert.equal(ok.isError, undefined);
  assert.equal(ok.contents[0].mimeType, "text/plain");
  const denied = await client.readResource("file:///etc/passwd");
  assert.equal(denied.isError, true);
  assert.deepEqual(denied.contents, []);
  disconnect();
});

test("tools/call with non-object arguments is -32602 before any tool runs", async () => {
  const { client, disconnect } = wire();
  await assert.rejects(client.request("tools/call", { name: "read_policy_card", arguments: "nope" }), (error) => {
    assert.equal(error.code, -32602);
    return true;
  });
  disconnect();
});
