import test from "node:test";
import assert from "node:assert/strict";
import fs from "node:fs";
import { LOCAL_RESULT_CACHE_LIMITS, LOCAL_RESULT_CACHE_REVISION, LocalResultCache, localResultCacheKey } from "@confluence/compute-core/local-result-cache";

const localClientSource = fs.readFileSync(new URL("../../../packages/compute-core/src/local-ml.ts", import.meta.url), "utf8");
const workerSource = fs.readFileSync(new URL("../../public/workers/ml-core.worker.js", import.meta.url), "utf8");
const appSource = ["ExperimentView", "LabShell", "CompareView", "NotebookView", "SetupFolder", "LabSession"]
  .map((name) => fs.readFileSync(new URL(`../../src/components/lab/${name}.tsx`, import.meta.url), "utf8"))
  .join("\n");

test("content addresses canonicalize object key order and include the complete request and scope", async () => {
  const first = await localResultCacheKey({ algorithm: "pca", hyperparameters: { n_components: 2, whiten: 0 }, seed: 42 }, LOCAL_RESULT_CACHE_REVISION);
  const reordered = await localResultCacheKey({ seed: 42, hyperparameters: { whiten: 0, n_components: 2 }, algorithm: "pca" }, LOCAL_RESULT_CACHE_REVISION);
  const changedSeed = await localResultCacheKey({ seed: 43, hyperparameters: { whiten: 0, n_components: 2 }, algorithm: "pca" }, LOCAL_RESULT_CACHE_REVISION);
  const changedScope = await localResultCacheKey({ algorithm: "pca", hyperparameters: { n_components: 2, whiten: 0 }, seed: 42 }, `${LOCAL_RESULT_CACHE_REVISION}:new-core`);
  assert.equal(first, reordered);
  assert.notEqual(first, changedSeed);
  assert.notEqual(first, changedScope);
  assert.match(first, /:([a-f0-9]{64})$/u);
});

test("session cache returns isolated copies and promotes reads in the LRU order", () => {
  const cache = new LocalResultCache();
  const original = { result: { cache_hit: false, grid: [[0, 1]] } };
  assert.equal(cache.set("first", original), true);
  original.result.grid[0][0] = 99;
  const cached = cache.get("first");
  assert.deepEqual(cached, { result: { cache_hit: false, grid: [[0, 1]] } });
  cached.result.grid[0][0] = 77;
  assert.deepEqual(cache.get("first"), { result: { cache_hit: false, grid: [[0, 1]] } });
  for (let index = 1; index < LOCAL_RESULT_CACHE_LIMITS.entries; index++) assert.equal(cache.set(`entry-${index}`, { value: index }), true);
  assert.ok(cache.get("first"));
  assert.equal(cache.set("newest", { value: "new" }), true);
  assert.ok(cache.get("first"), "recently read entry stays resident");
  assert.equal(cache.get("entry-1"), null, "least recently used entry is evicted first");
});

test("cache rejects oversized entries and clear releases all entries", () => {
  const cache = new LocalResultCache();
  assert.equal(cache.set("large", { payload: "x".repeat(LOCAL_RESULT_CACHE_LIMITS.entryBytes) }), false);
  assert.equal(cache.get("large"), null);
  assert.equal(cache.set("valid", { result: { cache_hit: false } }), true);
  cache.clear();
  assert.equal(cache.get("valid"), null);
});

test("Pyodide integration keys by pinned core, reuses only exact run outputs, and records the hit", () => {
  assert.match(localClientSource, /localResultCacheKey\(request, LOCAL_RESULT_CACHE_SCOPE\)/u);
  assert.match(localClientSource, /pyodide-0\.27\.7:ml-core-522c4948b27199bfcdf3b7d374f6e292373fd016afeebd3bff3040bb20813c4c/u);
  assert.match(workerSource, /CORE_WHEEL_SHA256 = "522c4948b27199bfcdf3b7d374f6e292373fd016afeebd3bff3040bb20813c4c"/u);
  assert.match(localClientSource, /cached\.result\.cache_hit === false/u);
  assert.match(localClientSource, /const replayResult = \{ \.\.\.cached\.result, cache_hit: true \}/u);
  assert.match(localClientSource, /const replayRuntimeProvenance = \{ \.\.\.cached\.provenance, cache_hit: true \}/u);
  assert.match(localClientSource, /message\.result\.cache_hit === false/u);
  assert.match(localClientSource, /this\.resultCache\.clear\(\)/u);
  assert.match(appSource, /reused deterministic local result/u);
  assert.match(appSource, /original cached computation/u);
  assert.doesNotMatch(localClientSource, /localStorage|sessionStorage|indexedDB|sendBeacon|XMLHttpRequest/u);
});
