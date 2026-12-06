import test from "node:test";
import assert from "node:assert/strict";
import { LocalMlWorkerClient, LOCAL_WORKER_PROTOCOL_VERSION } from "../../src/lib/compute/local-ml.ts";

const clients = [];
const workers = [];

class FakeWorker {
  onmessage = null;
  onerror = null;
  onmessageerror = null;
  terminated = false;
  messages = [];

  constructor(_url, options) {
    this.name = options?.name;
    workers.push(this);
  }

  postMessage(message) { this.messages.push(message); }
  terminate() { this.terminated = true; }
  emit(requestId, identity, sequence, type, payload = {}) {
    this.onmessage?.({ data: {
      schema_version: 1,
      protocol_version: LOCAL_WORKER_PROTOCOL_VERSION,
      run_id: identity.runId,
      attempt_id: identity.attemptId,
      request_id: requestId,
      sequence,
      timestamp: "2026-12-04T00:00:00.000Z",
      source: "Pyodide Web Worker",
      type,
      ...payload,
    } });
  }
}

globalThis.Worker = FakeWorker;

function addPending(client, requestId, phase) {
  let resolve;
  let reject;
  const promise = new Promise((res, rej) => { resolve = res; reject = rej; });
  const pending = {
    resolve, reject, onProgress() {}, lastSequence: 0, lastEventType: null, cacheKey: null,
    runId: `run-${requestId}`, attemptId: `attempt-${requestId}`, phase, cancelRequested: false,
  };
  client.pending.set(requestId, pending);
  return { promise, pending, identity: { runId: pending.runId, attemptId: pending.attemptId } };
}

test("canceling during preparation rejects only that run and does not create or stop a worker", async () => {
  const client = new LocalMlWorkerClient();
  clients.push(client);
  const { requestId, promise } = client.run({ algorithm: "kmeans" }, () => {});
  client.cancel(requestId);
  await assert.rejects(promise, { name: "AbortError" });
  assert.equal(workers.length, 0);
  assert.equal(client.pending.size, 0);
});

test("canceling queued work keeps the shared worker and waits for its correlated acknowledgment", async () => {
  const client = new LocalMlWorkerClient();
  clients.push(client);
  const worker = client.getWorker();
  const { promise, identity, pending } = addPending(client, 41, "queued");
  pending.lastSequence = 1;
  pending.lastEventType = "queued";

  client.cancel(41);
  assert.equal(worker.terminated, false);
  assert.equal(worker.messages.at(-1).type, "cancel");
  assert.equal(worker.messages.at(-1).run_id, identity.runId);
  assert.equal(client.pending.has(41), true);

  worker.emit(41, identity, 2, "cancel_requested");
  worker.emit(41, identity, 3, "canceled");
  await assert.rejects(promise, { name: "AbortError" });
  assert.equal(client.pending.has(41), false);
  assert.equal(worker.terminated, false);
});

test("canceling running synchronous work terminates the shared worker and rejects its pending queue", async () => {
  const client = new LocalMlWorkerClient();
  clients.push(client);
  const worker = client.getWorker();
  const target = addPending(client, 51, "running");
  const queued = addPending(client, 52, "queued");

  client.cancel(51);
  await assert.rejects(target.promise, { name: "AbortError" });
  await assert.rejects(queued.promise, { name: "AbortError" });
  assert.equal(worker.terminated, true);
  assert.equal(client.pending.size, 0);
  assert.equal(client.worker, null);
});

test("a terminal event cannot skip the queued and started lifecycle states", async () => {
  const client = new LocalMlWorkerClient();
  clients.push(client);
  const worker = client.getWorker();
  const { promise, identity } = addPending(client, 61, "submitted");

  worker.emit(61, identity, 1, "canceled");
  await assert.rejects(promise, /invalid initial → canceled transition/);
  assert.equal(worker.terminated, true);
  assert.equal(client.pending.size, 0);
});

test("an unreadable structured-clone message fails pending work and resets the worker", async () => {
  const client = new LocalMlWorkerClient();
  clients.push(client);
  const worker = client.getWorker();
  const { promise } = addPending(client, 71, "running");

  worker.onmessageerror?.({});
  await assert.rejects(promise, /unreadable structured-clone message/);
  assert.equal(worker.terminated, true);
  assert.equal(client.worker, null);
  assert.equal(client.pending.size, 0);
});

test.after(() => {
  for (const client of clients) client.dispose();
  delete globalThis.Worker;
  workers.length = 0;
});
