import assert from "node:assert/strict";
import { createHash } from "node:crypto";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import test from "node:test";

const here = path.dirname(fileURLToPath(import.meta.url));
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
  ["../../schemas/src/worker-contract", "../compute/worker-contract"],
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

test("frontend agent copies match the agent-core package sources", () => {
  for (const file of FILES) {
    const source = fs.readFileSync(path.resolve(here, "../../../packages/agent-core/src", file));
    const copy = fs.readFileSync(path.resolve(here, "../../src/lib/agents", file));
    assert.equal(hash(copy), hash(source), file);
  }
});

test("frontend lifecycle hooks run all three syncs", () => {
  const pkg = JSON.parse(fs.readFileSync(path.resolve(here, "../../package.json"), "utf8"));
  for (const hook of ["predev", "prebuild", "prestart"]) {
    assert.match(pkg.scripts[hook], /sync-agent-core\.cjs/u, hook);
    assert.match(pkg.scripts[hook], /sync-retrieval-core\.cjs/u, hook);
    assert.match(pkg.scripts[hook], /sync-evaluation-core\.cjs/u, hook);
    assert.match(pkg.scripts[hook], /sync-classical-ml-workspace-validator\.cjs/u, hook);
  }
});
