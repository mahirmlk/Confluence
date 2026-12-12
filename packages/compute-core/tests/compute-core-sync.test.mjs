import assert from "node:assert/strict";
import { createHash } from "node:crypto";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import test from "node:test";

const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");
const FILES = [
  "fairness-metrics.ts",
  "robustness-metrics.ts",
  "local-result-cache.ts",
  "local-runtime-probe.ts",
  "runtime-asset-cache.ts",
  "dedicated-worker-events.ts",
];
const normalize = (text) => text
  .replace(/\r\n/gu, "\n")
  .replaceAll("../../schemas/src/worker-contract.ts", "WORKERCONTRACT")
  .replaceAll("./worker-contract.ts", "WORKERCONTRACT");
const hash = (buf) => createHash("sha256").update(normalize(buf.toString("utf8"))).digest("hex");

test("every synced file matches its frontend copy (EOL + contract-specifier normalized)", () => {
  for (const file of FILES) {
    const source = fs.readFileSync(path.join(root, "src", file));
    const copy = fs.readFileSync(path.resolve(root, "../../frontend/src/lib/compute", file));
    assert.equal(hash(copy), hash(source), file);
  }
});

test("package metadata declares exports and sync entry point", () => {
  const pkg = JSON.parse(fs.readFileSync(path.join(root, "package.json"), "utf8"));
  assert.equal(pkg.name, "@confluence/compute-core");
  assert.equal(pkg.private, true);
  for (const sub of ["dedicated-worker-events", "runtime-asset-cache", "local-runtime-probe", "local-result-cache", "fairness-metrics", "robustness-metrics"]) {
    assert.ok(pkg.exports[`./${sub}`], `missing export ./${sub}`);
  }
  assert.match(pkg.scripts.sync, /sync-compute-core/u);
});

test("package sources run standalone (wilson interval + cache revision)", async () => {
  const fairness = await import("../src/fairness-metrics.ts");
  const interval = fairness.wilson95(40, 100);
  assert.ok(interval.lower > 0.3 && interval.upper < 0.55, `wilson95 ${JSON.stringify(interval)}`);
  assert.equal(fairness.wilson95(0, 0), null);
  const cache = await import("../src/local-result-cache.ts");
  assert.match(cache.LOCAL_RESULT_CACHE_REVISION, /^worker-ml-core-/u);
  const events = await import("../src/dedicated-worker-events.ts");
  assert.equal(typeof events.bindDedicatedWorkerEvents, "function");
});
