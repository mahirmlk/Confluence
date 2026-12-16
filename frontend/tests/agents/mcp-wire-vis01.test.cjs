const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const test = require("node:test");

const root = path.resolve(__dirname, "../../..");
const read = (file) => fs.readFileSync(path.join(root, file), "utf8").replace(/\r\n/gu, "\n");

test("MCP wire subsection meets VIS-01 items: KaTeX math, prediction, steps, derivation, highlighting, exports", () => {
  const section = read("frontend/src/components/agents/McpWireSection.tsx");

  // §4.1.5 math rendered with KaTeX (version gate)
  assert.match(section, /from "katex"/u);
  assert.match(section, /katex\.renderToString\(VERSION_TEX/u);
  assert.match(section, /role="math"/u);
  assert.match(section, /const VERSION_TEX = .*2026/u);

  // §4.1.3 wire-outcome prediction graded vs measured classification (resets on tool/args edits)
  assert.match(section, /Predict the wire outcome/u);
  assert.match(section, /The call will return/u);
  assert.match(section, /Check prediction/u);
  assert.match(section, /actualOutcome/u);
  assert.match(section, /prediction === actualOutcome/u);
  assert.match(section, /\}, \[toolName, argsText\]/u);

  // §4.1.4 step-by-step strip
  assert.match(section, /Stamp the version/u);
  assert.match(section, /Send one JSON-RPC frame/u);
  assert.match(section, /Classify the reply/u);

  // §4.1.5 expandable derivation (stateless versioning + two error channels)
  assert.match(section, /Derivation \(expandable\): stateless versioning and the two error channels/u);
  assert.match(section, /removed the initialize handshake/u);
  assert.match(section, /Notifications \(no id\) are never answered/u);

  // §4.1.5 frame-kind highlighting with dimming
  assert.match(section, /aria-pressed=\{activeKind === "request"\}/u);
  assert.match(section, /activeKind === null \|\| activeKind === frame\.kind \? 1 : 0\.15/u);

  // §4.1.8/9 exports + next + version; honest transport scoping retained
  assert.match(section, /Export transcript JSON/u);
  assert.match(section, /mcp-wire-transcript\.json/u);
  assert.match(section, /Export sequence SVG/u);
  assert.match(section, /mcp-wire-sequence\.svg/u);
  assert.match(section, /Export Python/u);
  assert.match(section, /mcp-wire-replay\.py/u);
  assert.match(section, /href="\/labs\/agents"/u);
  assert.match(section, /Content v1\.1\.0 · reviewed 13 Dec 2026/u);
  assert.match(section, /in-memory transport pair in this page/u);
  assert.match(section, /stdio\/HTTP hosting is deployment work, not included/u);
});

test("wire core contract: stateless _meta versioning, -32022 gate, resultType results, two error channels, notifications unanswered", () => {
  const wire = read("packages/agent-core/src/mcp-wire.ts");

  assert.match(wire, /io\.modelcontextprotocol\/protocolVersion/u);
  assert.match(wire, /-32022/u);
  assert.match(wire, /supported: \[\.\.\.supported\]/u);
  assert.match(wire, /resultType: "complete"/u);
  assert.match(wire, /io\.modelcontextprotocol\/serverInfo/u);
  assert.match(wire, /Unknown tool:/u);
  assert.match(wire, /-32602/u);
  assert.match(wire, /-32601/u);
  assert.match(wire, /-32600/u);
  assert.match(wire, /-32700/u);
  assert.match(wire, /isError: true/u);
  assert.match(wire, /approval-required/u);
  assert.match(wire, /Notifications are never answered/u);
  assert.match(wire, /createInMemoryWirePair/u);
  assert.match(wire, /McpGuardrailSandbox/u);

  // The guardrails lab mounts the wire section and no longer claims no transport exists.
  const lab = read("frontend/src/components/agents/McpGuardrailsLab.tsx");
  assert.match(lab, /<McpWireSection \/>/u);
  assert.doesNotMatch(lab, /MCP wire transport are available/u);
  assert.match(lab, /wire-compatible subsection below adds a real in-memory MCP transport/u);
});
