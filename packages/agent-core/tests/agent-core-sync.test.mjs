import assert from "node:assert/strict";
import { createHash } from "node:crypto";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import test from "node:test";

const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");
const FILES = ["workflow.ts", "workflow-graph.ts", "evaluation.ts", "guardrails.ts", "guardrails-contract.ts"];
const normalize = (text) => text
  .replace(/\r\n/gu, "\n")
  .replaceAll("../../module-registry/index.cjs", "LABREGISTRY")
  .replaceAll("../compute/lab-registry.cjs", "LABREGISTRY");
const hash = (buf) => createHash("sha256").update(normalize(buf.toString("utf8"))).digest("hex");

test("every synced file is byte-identical (EOL-normalized) between package and frontend copy", () => {
  for (const file of FILES) {
    const source = fs.readFileSync(path.join(root, "src", file));
    const copy = fs.readFileSync(path.resolve(root, "../../frontend/src/lib/agents", file));
    assert.equal(hash(copy), hash(source), file);
  }
});

test("package metadata declares exports and sync entry point", () => {
  const pkg = JSON.parse(fs.readFileSync(path.join(root, "package.json"), "utf8"));
  assert.equal(pkg.name, "@confluence/agent-core");
  assert.equal(pkg.private, true);
  for (const sub of ["workflow", "workflow-graph", "evaluation", "guardrails", "guardrails-contract"]) {
    assert.ok(pkg.exports[`./${sub}`], `missing export ./${sub}`);
  }
  assert.match(pkg.scripts.sync, /sync-agent-core/u);
});

test("package sources execute standalone (fixed workflow + graph template)", async () => {
  const workflow = await import("../src/workflow.ts");
  const graph = await import("../src/workflow-graph.ts");
  const fixed = await workflow.runAgentWorkflow("How do workflow traces work?");
  assert.equal(fixed.status, "succeeded");
  assert.equal(fixed.evidence?.id, "local-01");
  const templated = await graph.runWorkflowGraph(graph.routerTemplate(), "How do workflow traces work?");
  assert.equal(templated.status, "succeeded");
  assert.equal(templated.evidence?.id, "local-01");
  assert.deepEqual(graph.validateGraph(graph.evaluatorRetryTemplate()), []);
});

test("guardrails contract validators run standalone (strict session shapes)", async () => {
  const contract = await import("../src/guardrails-contract.ts");
  const valid = {
    sessionId: "00000000-0000-4000-8000-000000000001",
    requestId: 1,
    expectedStateVersion: 0,
    action: { type: "tools/call", name: "save_demo_draft", arguments: { text: "Keep this pending draft." } },
  };
  assert.equal(contract.isGuardrailsSessionCommand(valid), true);
  assert.equal(contract.isGuardrailsSessionCommand(null), false);
  assert.equal(contract.isGuardrailsSessionCommand([]), false);
  assert.equal(contract.isGuardrailsSessionCommand({ ...valid, sessionId: "nope" }), false);
  assert.equal(contract.isGuardrailsSessionCommand({ ...valid, requestId: 0 }), false);
  assert.equal(contract.isGuardrailsSessionCommand({ ...valid, extra: 1 }), false, "exact-key rule rejects extras");
  assert.equal(contract.isGuardrailsSessionCommand({ ...valid, action: { type: "nope" } }), false);
  assert.equal(contract.isGuardrailsSessionSnapshot(null), false);
  assert.equal(contract.isGuardrailsSessionSnapshot({}), false);
});
