import assert from "node:assert/strict";
import test from "node:test";
import { bindDedicatedWorkerEvents } from "../../src/lib/compute/dedicated-worker-events.ts";
import { EXPERIMENT_EVENT_SCHEMA_VERSION, LOCAL_COMPUTE_PROTOCOL_VERSION } from "../../src/lib/compute/worker-contract.ts";

class FakeWorker {
  onmessage = null;
  onerror = null;
  onmessageerror = null;
  terminated = 0;
  terminate() { this.terminated += 1; }
  send(data) { this.onmessage?.({ data }); }
}

const identity = { source: "JavaScript Web Worker", runId: "run-1", attemptId: "attempt-1", requestId: 1 };
function event(sequence, type, fields = {}) {
  return {
    schema_version: EXPERIMENT_EVENT_SCHEMA_VERSION,
    protocol_version: LOCAL_COMPUTE_PROTOCOL_VERSION,
    run_id: identity.runId,
    attempt_id: identity.attemptId,
    request_id: identity.requestId,
    sequence,
    timestamp: "2026-12-04T00:00:00.000Z",
    source: identity.source,
    type,
    ...fields,
  };
}

test("accepts only a correlated, contiguous dedicated-worker lifecycle and disposes at terminal output", () => {
  const worker = new FakeWorker();
  const seen = [];
  const failures = [];
  bindDedicatedWorkerEvents(worker, identity, (value) => seen.push(value.type), (failure) => failures.push(failure));
  worker.send(event(1, "queued", { message: "accepted" }));
  worker.send(event(2, "started"));
  worker.send(event(3, "result", {
    result: { value: 42 },
    provenance: { engine: "JavaScript Web Worker", algorithm: "test-fixture", worker_elapsed_ms: 2 },
  }));
  assert.deepEqual(seen, ["queued", "started", "result"]);
  assert.deepEqual(failures, []);
  assert.equal(worker.terminated, 1);
  assert.equal(worker.onmessage, null);
});

test("can detach a completed command without terminating a page-lifetime session worker", () => {
  const worker = new FakeWorker();
  const seen = [];
  const firstIdentity = { ...identity, requestId: 1 };
  bindDedicatedWorkerEvents(worker, firstIdentity, (value) => seen.push(value.type), () => {}, { terminateOnTerminal: false });
  worker.send({ ...event(1, "queued", { message: "accepted" }), request_id: 1 });
  worker.send({ ...event(2, "started"), request_id: 1 });
  worker.send({ ...event(3, "result", { result: { value: 1 }, provenance: { engine: "JavaScript Web Worker", algorithm: "test-fixture" } }), request_id: 1 });
  assert.equal(worker.terminated, 0);
  assert.equal(worker.onmessage, null);

  const secondIdentity = { ...identity, requestId: 2 };
  bindDedicatedWorkerEvents(worker, secondIdentity, (value) => seen.push(value.type), () => {}, { terminateOnTerminal: false });
  worker.send({ ...event(1, "queued", { message: "accepted" }), request_id: 2 });
  worker.send({ ...event(2, "started"), request_id: 2 });
  worker.send({ ...event(3, "result", { result: { value: 2 }, provenance: { engine: "JavaScript Web Worker", algorithm: "test-fixture" } }), request_id: 2 });
  assert.deepEqual(seen, ["queued", "started", "result", "queued", "started", "result"]);
  assert.equal(worker.terminated, 0);
  worker.terminate();
  assert.equal(worker.terminated, 1);
});

test("rejects stale identities, sequence gaps, and impossible transitions", () => {
  for (const malformed of [
    { ...event(1, "queued", { message: "accepted" }), attempt_id: "old-attempt" },
    event(2, "started"),
    event(1, "result", { result: {}, provenance: { engine: "JavaScript Web Worker", algorithm: "test", seed: 1 } }),
  ]) {
    const worker = new FakeWorker();
    const failures = [];
    bindDedicatedWorkerEvents(worker, identity, () => {}, (failure) => failures.push(failure));
    worker.send(malformed);
    assert.deepEqual(failures, ["invalid-event"]);
    assert.equal(worker.terminated, 1);
  }
});

test("recovers from worker errors, unreadable messages, and consumer exceptions", () => {
  for (const trigger of ["worker-error", "message-error"]) {
    const worker = new FakeWorker();
    const failures = [];
    bindDedicatedWorkerEvents(worker, identity, () => {}, (failure) => failures.push(failure));
    worker[trigger === "worker-error" ? "onerror" : "onmessageerror"]?.({});
    assert.deepEqual(failures, [trigger]);
    assert.equal(worker.terminated, 1);
  }

  const worker = new FakeWorker();
  const failures = [];
  bindDedicatedWorkerEvents(worker, identity, () => { throw new Error("consumer failed"); }, (failure) => failures.push(failure));
  worker.send(event(1, "queued", { message: "accepted" }));
  assert.deepEqual(failures, ["event-handler-error"]);
  assert.equal(worker.terminated, 1);
});

test("explicit disposal terminates without fabricating a cooperative cancellation event", () => {
  const worker = new FakeWorker();
  const seen = [];
  const failures = [];
  const dispose = bindDedicatedWorkerEvents(worker, identity, (value) => seen.push(value.type), (failure) => failures.push(failure));
  dispose();
  worker.send(event(1, "queued", { message: "accepted" }));
  assert.deepEqual(seen, []);
  assert.deepEqual(failures, []);
  assert.equal(worker.terminated, 1);
});
