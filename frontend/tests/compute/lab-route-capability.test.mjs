import assert from "node:assert/strict";
import test from "node:test";
import { resolveLabRouteReadiness } from "../../src/lib/compute/lab-route-capability.ts";

const available = { javascript: true, worker: true, webAssembly: true, pyodideProbePassed: false };

test("uses verified JavaScript capability without relying on device fingerprints", () => {
  assert.equal(resolveLabRouteReadiness("javascript", available).status, "ready");
  assert.equal(resolveLabRouteReadiness("sandbox", available).status, "ready");
  assert.equal(resolveLabRouteReadiness("javascript", { ...available, javascript: false }).status, "unavailable");
  assert.equal(resolveLabRouteReadiness("sandbox", { ...available, worker: false }).status, "unavailable");
});

test("Pyodide is unavailable when required browser primitives are absent", () => {
  assert.equal(resolveLabRouteReadiness("pyodide", { ...available, worker: false }).status, "unavailable");
  assert.equal(resolveLabRouteReadiness("pyodide", { ...available, webAssembly: false }).status, "unavailable");
});

test("Pyodide remains unverified until its canary passes and fails closed on a failed canary", () => {
  assert.equal(resolveLabRouteReadiness("pyodide", available).status, "unverified");
  assert.equal(resolveLabRouteReadiness("pyodide", { ...available, pyodideProbePassed: true }).status, "ready");
  assert.equal(resolveLabRouteReadiness("pyodide", { ...available, pyodideProbeFailed: true }).status, "unavailable");
});

test("does not claim TensorFlow.js compatibility from worker availability alone", () => {
  const route = resolveLabRouteReadiness("tensorflow-worker", available);
  assert.equal(route.status, "unverified");
  assert.match(route.reason, /have not been checked/u);
  assert.equal(resolveLabRouteReadiness("tensorflow-worker", { ...available, tensorflowProbePassed: true }).status, "ready");
  assert.equal(resolveLabRouteReadiness("tensorflow-worker", { ...available, tensorflowProbeFailed: true }).status, "unavailable");
});
