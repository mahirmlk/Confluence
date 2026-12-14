import assert from "node:assert/strict";
import { createHash } from "node:crypto";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import test from "node:test";

const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");
const FILES = [
  "workflow.ts", "workflow-graph.ts", "evaluation.ts", "guardrails.ts",
  "guardrails-contract.ts", "guardrails-session.ts",
  "agent.worker.ts", "evaluation.worker.ts", "guardrails.worker.ts",
];
const SPECIFIER_PAIRS = [
  ["../../module-registry/index.cjs", "../compute/lab-registry.cjs"],
  ["../../compute-core/src/dedicated-worker-events.ts", "../compute/dedicated-worker-events"],
  ["../../compute-core/src/experiment-engine.ts", "../compute/experiment-engine"],
  ["../../compute-core/src/lab-route-capability.ts", "../compute/lab-route-capability"],
  ["@confluence/schemas/worker-contract", "../compute/worker-contract"],
  ["./guardrails-contract.ts", "./guardrails-contract"],
  ["./guardrails.ts", "./guardrails"],
  ["./evaluation.ts", "./evaluation"],
  ["./workflow.ts", "./workflow"],
];
const normalize = (text) => SPECIFIER_PAIRS.reduce(
  (acc, [pkg, front], index) => acc.replaceAll(pkg, `SPEC${index}`).replaceAll(front, `SPEC${index}`),
  text.replace(/\r\n/gu, "\n"),
);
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
  for (const sub of ["workflow", "workflow-graph", "evaluation", "guardrails", "guardrails-contract", "guardrails-session"]) {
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

test("guardrails session coordinator runs standalone (fail-closed without browser capabilities)", async () => {
  const session = await import("../src/guardrails-session.ts");
  let spawned = 0;
  const coordinator = new session.GuardrailsSessionCoordinator(() => {
    spawned += 1;
    throw new Error("must not spawn");
  });
  await assert.rejects(coordinator.dispatch({ type: "tools/list" }), /JavaScript is unavailable in this browser context/u);
  assert.equal(spawned, 0, "no worker is spawned when route readiness fails");
  coordinator.reset();
  coordinator.dispose();
  assert.throws(() => session.createGuardrailsWorker(), /Web Workers are unavailable/u);
  assert.equal(session.MCP_DEMO_LIMITS.maxDraftChars, 160);
});
