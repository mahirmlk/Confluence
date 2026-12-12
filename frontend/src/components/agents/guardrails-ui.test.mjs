import test from "node:test";
import assert from "node:assert/strict";
import { readFile } from "node:fs/promises";
import { dirname, resolve } from "node:path";
import { fileURLToPath } from "node:url";

const here = dirname(fileURLToPath(import.meta.url));

test("guardrails route binds visible controls to the persistent bounded local worker session", async () => {
  const component = await readFile(resolve(here, "McpGuardrailsLab.tsx"), "utf8");
  const route = await readFile(resolve(here, "../../app/labs/agents/guardrails/page.tsx"), "utf8");

  assert.match(route, /McpGuardrailsLab/u);
  assert.match(component, /new GuardrailsSessionCoordinator\(createGuardrailsWorker\)/u);
  assert.match(component, /coordinator\.dispose\(\)/u);
  assert.match(component, /coordinator\.reset\(\)/u);
  assert.match(component, /dispatchGenerationRef\.current/u);
  assert.match(component, /setState\(\(previous\) => previous \? \{ \.\.\.previous, result: null \} : previous\)/u);
  assert.match(component, /role="alert"/u);
  assert.match(component, /aria-busy=\{busy\}/u);
  assert.match(component, /onClick=\{runInjection\}/u);
  assert.match(component, /onClick=\{tryWrite\}/u);
  assert.match(component, /onClick=\{\(\) => decide\("approve"\)\}/u);
  assert.match(component, /onClick=\{\(\) => decide\("deny"\)\}/u);
  assert.match(component, /const resourceText = state\?\.resourceText \?\? ""/u);
  assert.match(component, /<strong className="text-xs uppercase tracking-wide">Untrusted resource content<\/strong>/u);
  assert.match(component, /not a wire-compatible MCP transport/u);
  assert.match(component, /No model, server process, network, credential, filesystem or external write/u);
  assert.match(component, /page-lifetime worker/u);
});
