import assert from "node:assert/strict";
import { createHash } from "node:crypto";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import test from "node:test";

const here = path.dirname(fileURLToPath(import.meta.url));
const FILES = [
  "fairness-metrics.ts",
  "robustness-metrics.ts",
  "local-result-cache.ts",
  "local-runtime-probe.ts",
  "runtime-asset-cache.ts",
  "dedicated-worker-events.ts",
  "local-classifier-capabilities.ts",
  "local-dataset-capabilities.ts",
  "pipeline-evaluation.ts",
];
const normalize = (text) => text
  .replace(/\r\n/gu, "\n")
  .replaceAll("../../schemas/src/worker-contract.ts", "WORKERCONTRACT")
  .replaceAll("./worker-contract.ts", "WORKERCONTRACT");
const hash = (buf) => createHash("sha256").update(normalize(buf.toString("utf8"))).digest("hex");

test("frontend compute copies match the compute-core package sources", () => {
  for (const file of FILES) {
    const source = fs.readFileSync(path.resolve(here, "../../../packages/compute-core/src", file));
    const copy = fs.readFileSync(path.resolve(here, "../../src/lib/compute", file));
    assert.equal(hash(copy), hash(source), file);
  }
});

test("frontend lifecycle hooks run all nine syncs", () => {
  const pkg = JSON.parse(fs.readFileSync(path.resolve(here, "../../package.json"), "utf8"));
  for (const hook of ["predev", "prebuild", "prestart"]) {
    assert.match(pkg.scripts[hook], /sync-compute-core\.cjs/u, hook);
    assert.match(pkg.scripts[hook], /sync-schemas\.cjs/u, hook);
    assert.match(pkg.scripts[hook], /sync-learn-core\.cjs/u, hook);
    assert.match(pkg.scripts[hook], /sync-vision-core\.cjs/u, hook);
    assert.match(pkg.scripts[hook], /sync-generative-core\.cjs/u, hook);
    assert.match(pkg.scripts[hook], /sync-forecast-core\.cjs/u, hook);
    assert.match(pkg.scripts[hook], /sync-agent-core\.cjs/u, hook);
    assert.match(pkg.scripts[hook], /sync-retrieval-core\.cjs/u, hook);
    assert.match(pkg.scripts[hook], /sync-evaluation-core\.cjs/u, hook);
    assert.match(pkg.scripts[hook], /sync-classical-ml-workspace-validator\.cjs/u, hook);
  }
});
