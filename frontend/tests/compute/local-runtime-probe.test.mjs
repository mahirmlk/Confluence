import assert from "node:assert/strict";
import { after, test } from "node:test";
import { probeLocalRuntime } from "../../src/lib/compute/local-runtime-probe.ts";

let probeMode = "missing-wasm";
const workers = [];

class FakeWorker {
  onmessage = null;
  onerror = null;
  onmessageerror = null;
  terminated = false;

  constructor(url, options) {
    this.url = url;
    this.options = options;
    workers.push(this);
  }

  postMessage(message) {
    this.request = message;
    queueMicrotask(() => this.onmessage?.({ data: {
      type: "capability-probe-result",
      probe_id: message.probe_id,
      workerReady: true,
      webassemblyReady: probeMode !== "missing-wasm",
      checksum: probeMode === "bad-checksum" ? 123 : 1_150_424_344,
      elapsedMs: 2,
    } }));
  }

  terminate() { this.terminated = true; }
}

test("the Pyodide worker route checks WebAssembly and retries a failed capability probe", async () => {
  const originalWorker = globalThis.Worker;
  try {
    globalThis.Worker = FakeWorker;
    await assert.rejects(probeLocalRuntime(), /WebAssembly is unavailable/u);
    assert.equal(workers[0].terminated, true);

    probeMode = "bad-checksum";
    await assert.rejects(probeLocalRuntime(), /unexpected canary result/u);
    assert.equal(workers[1].terminated, true);

    probeMode = "ready";
    const [first, shared] = await Promise.all([probeLocalRuntime(), probeLocalRuntime()]);
    assert.deepEqual(first, { workerReady: true, webassemblyReady: true, elapsedMs: 2 });
    assert.strictEqual(shared, first);
    assert.equal(workers.length, 3);
    assert.equal(workers[2].url, "/workers/ml-core.worker.js");
    assert.equal(workers[2].options.name, "confluence-runtime-probe");
    assert.deepEqual(Object.keys(workers[2].request).sort(), ["probe_id", "type"]);
    assert.equal(workers[2].terminated, true);
  } finally {
    if (originalWorker === undefined) delete globalThis.Worker;
    else globalThis.Worker = originalWorker;
  }
});

after(() => { probeMode = "missing-wasm"; });
