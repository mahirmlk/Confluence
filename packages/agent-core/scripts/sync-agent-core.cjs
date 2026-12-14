"use strict";

/**
 * Sync agent-core sources into the frontend lib copies.
 * Same pattern as evaluation-core / retrieval-core: the package holds
 * canonical sources; frontend copies are generated artifacts until the
 * pnpm-workspace migration lands. EOLs normalized to LF on write.
 * guardrails-contract imports the lab registry: package source uses
 * the module-registry package path, rewritten to the frontend shim
 * specifier on copy (parity tests normalize it). The session
 * coordinator and worker entrypoints import compute-core/schemas
 * the same way; their extensionless same-package frontend imports
 * gain explicit .ts extensions in package source (reversed
 * file-scoped on copy, since guardrails-contract itself keeps its
 * .ts-suffixed guardrails import in both locations).
 */

const fs = require("node:fs");
const path = require("node:path");

const FILES = [
  "workflow.ts", "workflow-graph.ts", "evaluation.ts", "guardrails.ts",
  "guardrails-contract.ts", "guardrails-session.ts",
  "agent.worker.ts", "evaluation.worker.ts", "guardrails.worker.ts",
];

const SPECIFIER_REWRITES = [
  ["../../module-registry/index.cjs", "../compute/lab-registry.cjs"],
  ["../../compute-core/src/dedicated-worker-events.ts", "../compute/dedicated-worker-events"],
  ["../../compute-core/src/experiment-engine.ts", "../compute/experiment-engine"],
  ["../../compute-core/src/lab-route-capability.ts", "../compute/lab-route-capability"],
  ["@confluence/schemas/worker-contract", "../compute/worker-contract"],
];
const REWRITTEN_FILES = new Set([
  "guardrails-contract.ts", "guardrails-session.ts",
  "agent.worker.ts", "evaluation.worker.ts", "guardrails.worker.ts",
]);
const FILE_SCOPED_REWRITES = {
  "guardrails-session.ts": [
    ["./guardrails-contract.ts", "./guardrails-contract"],
    ["./guardrails.ts", "./guardrails"],
  ],
  "guardrails.worker.ts": [
    ["./guardrails-contract.ts", "./guardrails-contract"],
    ["./guardrails.ts", "./guardrails"],
  ],
  "evaluation.worker.ts": [
    ["./evaluation.ts", "./evaluation"],
    ["./workflow.ts", "./workflow"],
  ],
  "agent.worker.ts": [["./workflow.ts", "./workflow"]],
};

const sourceDir = path.resolve(__dirname, "../src");
const targetDir = path.resolve(__dirname, "../../../frontend/src/lib/agents");

for (const file of FILES) {
  const source = path.join(sourceDir, file);
  const target = path.join(targetDir, file);
  if (!fs.existsSync(source)) throw new Error(`agent-core source missing: ${file}`);
  let contents = fs.readFileSync(source, "utf8").replace(/\r\n/gu, "\n");
  if (REWRITTEN_FILES.has(file)) {
    for (const [from, to] of SPECIFIER_REWRITES) contents = contents.replaceAll(from, to);
    for (const [from, to] of FILE_SCOPED_REWRITES[file] ?? []) contents = contents.replaceAll(from, to);
  }
  fs.writeFileSync(target, contents);
}
console.log(`agent-core synced (${FILES.length} files) -> ${path.relative(process.cwd(), targetDir)}`);
