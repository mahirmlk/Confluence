import test from "node:test";
import assert from "node:assert/strict";
import { readFile } from "node:fs/promises";
import { dirname, resolve } from "node:path";
import { fileURLToPath } from "node:url";

const here = dirname(fileURLToPath(import.meta.url));

test("guardrails session is catalogued with executable command schema and hard resource ceilings", async () => {
  const catalog = await readFile(resolve(here, "../../../packages/module-registry/index.cjs"), "utf8");
  const schema = await readFile(resolve(here, "../../../packages/module-registry/config-schemas.cjs"), "utf8");
  assert.match(catalog, /id: "agent-guardrails"[\s\S]*?engineId: "GuardrailsSessionEngine"/u);
  assert.match(catalog, /commandBytes: \{ max: 1024 \}[\s\S]*?responseBytes: \{ max: 8192 \}[\s\S]*?drafts: \{ max: 8 \}[\s\S]*?aggregateDraftBytes: \{ max: 1280 \}/u);
  assert.match(schema, /"agent-guardrails": Object\.freeze\(\{[\s\S]*?action: alternatives\([\s\S]*?approval\/decision/u);
  assert.match(schema, /additionalProperties: false/u);
});

test("page-session worker correlates commands, replays idempotently, bounds state and never opens a transport", async () => {
  const worker = await readFile(resolve(here, "../../../packages/agent-core/src/guardrails.worker.ts"), "utf8");
  const engine = await readFile(resolve(here, "../../../packages/agent-core/src/guardrails-session.ts"), "utf8");
  const core = await readFile(resolve(here, "../../../packages/agent-core/src/guardrails.ts"), "utf8");
  assert.match(worker, /typedCommand\.requestId !== message\.request_id/u);
  assert.match(worker, /Object\.keys\(value\)\.length !== 5[\s\S]*?\["type", "request_id", "run_id", "attempt_id", "command"\]/u);
  assert.match(worker, /typedCommand\.expectedStateVersion !== stateVersion/u);
  assert.match(worker, /replay\.get\(typedCommand\.requestId\)/u);
  assert.match(worker, /maxIdempotencyEntries/u);
  assert.ok(worker.indexOf("const cached = replay.get") < worker.indexOf("typedCommand.expectedStateVersion !== stateVersion"), "an exact retry replays before checking the now-advanced state version");
  assert.match(worker, /sessionId !== sessionId/u);
  assert.match(engine, /terminateOnTerminal: false/u);
  assert.match(engine, /const command = this\.makeCommand\(action\)/u);
  assert.match(engine, /disposeSession\(sessionId: string\)/u);
  assert.match(engine, /new URL\("\.\/guardrails\.worker\.ts", import\.meta\.url\)/u);
  const contract = await readFile(resolve(here, "../../../packages/agent-core/src/guardrails-contract.ts"), "utf8");
  assert.match(contract, /function isDenseArray\(/u);
  assert.match(contract, /function isToolInputSchema\(/u);
  assert.match(contract, /function isProtocolExchange\(/u);
  assert.match(contract, /case "server\/discover"[\s\S]*?case "tools\/list"[\s\S]*?case "resources\/list"[\s\S]*?case "resources\/read"[\s\S]*?case "tools\/call"[\s\S]*?case "approval\/decision"/u);
  assert.match(contract, /isEmptyRecord\(result\.capabilities\.tools\) && isEmptyRecord\(result\.capabilities\.resources\)/u);
  assert.match(contract, /result\.contents\[0\]\.text === MCP_DEMO_UNTRUSTED_NOTE/u);
  assert.match(contract, /params\.name === "read_policy_card"\) return value\.isError === false && text === MCP_DEMO_POLICY_CARD_TEXT/u);
  assert.match(contract, /params\.name === "save_demo_draft"\)[\s\S]*?value\.isError === true/u);
  assert.match(core, /this\.result = null;[\s\S]*?switch \(action\.type\)/u);
  assert.doesNotMatch(worker, /fetch\(|WebSocket\(|XMLHttpRequest|process\.env/u);
  assert.match(core, /maxDrafts: 8/u);
  assert.match(core, /maxDraftBytes: 1280/u);
  assert.match(core, /maxAuditEvents: 24/u);
  assert.match(core, /hasBoundedJson\(result, MCP_DEMO_LIMITS\.maxResponseBytes\)[\s\S]*?\{ resultType: "complete", isError: true, error: "Output exceeded the lesson payload limit\." \}/u);
  assert.match(core, /this\.drafts = previous\.drafts;[\s\S]*?this\.result = previous\.result;[\s\S]*?this\.stateVersion = previous\.stateVersion/u,
    "an oversized response restores drafts, prior result, and session version");
  assert.match(core, /The response exceeded the output limit; the command was rolled back\./u);
});

