import assert from "node:assert/strict";
import test from "node:test";
import { createRunArtifactEnvelope, unwrapRunArtifactEnvelope } from "../../src/lib/compute/run-artifact-envelope.ts";

const metadata = {
  run_id: "run-42",
  module_id: "generative-diffusion",
  execution_mode: "deterministic-simulation",
  created_at: "2026-12-04T00:00:00.000Z",
  engine_id: "JavaScriptEngine",
  provenance: { engine: "JavaScript Web Worker", algorithm: "generative-diffusion", seed: 42, worker_elapsed_ms: 12 },
  config_field: "configuration",
};

test("round-trips one run-specific payload through a checksummed common envelope", async () => {
  const payload = { schemaVersion: 1, configuration: { seed: 42 }, run: { runId: "run-42" }, result: { samples: [[0.2, -0.1]] } };
  const envelope = await createRunArtifactEnvelope({ ...metadata, payload });
  const decoded = await unwrapRunArtifactEnvelope(envelope);
  assert.deepEqual(decoded.payload, payload);
  assert.equal(decoded.envelope.run_id, metadata.run_id);
  assert.equal(decoded.envelope.execution_mode, metadata.execution_mode);
  assert.equal(envelope.payload_bytes, Buffer.byteLength(JSON.stringify(payload)));
});

test("round-trips a bounded live TensorFlow checkpoint with exact runtime provenance", async () => {
  const tensorflow = await createRunArtifactEnvelope({
    run_id: "neural-run-42",
    module_id: "neural-network",
    execution_mode: "live-local",
    created_at: "2026-12-04T00:00:00.000Z",
    engine_id: "TensorFlowEngine",
    config_field: "config",
    provenance: {
      engine: "TensorFlow.js", mode: "live-local", version: "4.22.0", backend: "cpu",
      started_at: "2026-12-03T23:59:00.000Z", seed: 42, worker_elapsed_ms: 600,
    },
    payload: { config: { seed: 42, epochs: 20 }, checkpoint: { epoch: 20, weights: [{ name: "hidden", weights: [] }] } },
  });
  const decoded = await unwrapRunArtifactEnvelope(tensorflow);
  assert.equal(decoded.envelope.engine_id, "TensorFlowEngine");
  assert.equal(decoded.payload.checkpoint.epoch, 20);
  await assert.rejects(createRunArtifactEnvelope({
    ...tensorflow,
    provenance: { ...tensorflow.provenance, backend: "webgpu" },
  }), /provenance does not match/u);
  await assert.rejects(createRunArtifactEnvelope({
    ...tensorflow,
    provenance: { ...tensorflow.provenance, version: "4.23.0" },
  }), /provenance does not match/u);
});

test("round-trips a cached Pyodide replay without relabeling it as a live fit", async () => {
  const replay = await createRunArtifactEnvelope({
    run_id: "replay-run-42",
    module_id: "classical-ml-workspace",
    execution_mode: "recorded-replay",
    created_at: "2026-12-06T00:00:00.000Z",
    engine_id: "ReplayEngine",
    config_field: "config",
    provenance: {
      engine: "ReplayEngine",
      source_engine: "Pyodide Web Worker",
      source_run_id: "source-run-41",
      replayed_at: "2026-12-06T00:00:00.000Z",
      source_provenance: {
        engine: "Pyodide Web Worker", pyodide_version: "0.27.7", python_version: "3.12.7",
        scikit_learn_version: "1.6.1", scikit_image_version: null, numpy_version: "2.2.2",
        seed: 42, ml_core_sha256: "a".repeat(64), worker_elapsed_ms: 2100, cache_hit: false,
      },
    },
    payload: { config: { operation: "benchmark-suite", algorithms: ["knn"] }, result: { accuracy: 0.9 } },
  });
  const decoded = await unwrapRunArtifactEnvelope(replay);
  assert.equal(decoded.envelope.engine_id, "ReplayEngine");
  assert.equal(decoded.envelope.execution_mode, "recorded-replay");
  assert.equal(decoded.envelope.provenance.source_run_id, "source-run-41");
  await assert.rejects(createRunArtifactEnvelope({ ...replay, execution_mode: "live-local" }), /execution mode does not match/u);
  await assert.rejects(createRunArtifactEnvelope({
    ...replay,
    provenance: { ...replay.provenance, source_provenance: { ...replay.provenance.source_provenance, cache_hit: true } },
  }), /provenance does not match/u);
});

test("round-trips an agent trace and evaluation with module-bound sandbox provenance", async () => {
  const workflow = await createRunArtifactEnvelope({
    run_id: "workflow-run-42",
    module_id: "agent-workflow",
    execution_mode: "deterministic-simulation",
    created_at: "2026-12-06T00:00:00.000Z",
    engine_id: "SandboxAgentEngine",
    config_field: "config",
    provenance: { engine: "JavaScript Web Worker", algorithm: "agent-workflow", worker_elapsed_ms: 8 },
    payload: { config: { query: "How do workflow traces work?" }, result: { trace: [{ spanId: "normalize" }] } },
  });
  const decodedWorkflow = await unwrapRunArtifactEnvelope(workflow);
  assert.equal(decodedWorkflow.envelope.engine_id, "SandboxAgentEngine");
  assert.equal(decodedWorkflow.payload.config.query, "How do workflow traces work?");

  const evaluation = await createRunArtifactEnvelope({
    run_id: "evaluation-run-42",
    module_id: "agent-evaluation",
    execution_mode: "deterministic-simulation",
    created_at: "2026-12-06T00:00:00.000Z",
    engine_id: "SandboxAgentEngine",
    config_field: "config",
    provenance: { engine: "JavaScript Web Worker", algorithm: "agent-evaluation", worker_elapsed_ms: 31 },
    payload: { config: {}, result: { suiteVersion: "agent-workflow-fixed-v1", cases: [] } },
  });
  assert.equal((await unwrapRunArtifactEnvelope(evaluation)).payload.result.suiteVersion, "agent-workflow-fixed-v1");
  await assert.rejects(createRunArtifactEnvelope({
    ...workflow,
    module_id: "agent-evaluation",
  }), /module and engine/u);
  await assert.rejects(createRunArtifactEnvelope({
    ...workflow,
    provenance: { ...workflow.provenance, algorithm: "agent-evaluation" },
  }), /module and engine/u);
});

test("rejects tampered payloads and malformed run metadata", async () => {
  const envelope = await createRunArtifactEnvelope({ ...metadata, payload: { configuration: { seed: 42 }, result: [1, 2, 3] } });
  await assert.rejects(unwrapRunArtifactEnvelope({ ...envelope, payload: { result: [1, 2, 4] } }), /checksum or payload size/u);
  await assert.rejects(unwrapRunArtifactEnvelope({ ...envelope, config_sha256: "0".repeat(64) }), /configuration checksum/u);
  await assert.rejects(createRunArtifactEnvelope({ ...metadata, run_id: "bad id", payload: {} }), /metadata is invalid/u);
  await assert.rejects(createRunArtifactEnvelope({ ...metadata, execution_mode: "live-ish", payload: {} }), /metadata is invalid/u);
  await assert.rejects(createRunArtifactEnvelope({ ...metadata, provenance: { engine: "JavaScript Web Worker", algorithm: "", seed: 42 }, payload: { configuration: {} } }), /provenance does not match/u);
  await assert.rejects(createRunArtifactEnvelope({ ...metadata, module_id: "forecasting", payload: { configuration: {} } }), /module and engine/u);
  await assert.rejects(createRunArtifactEnvelope({ ...metadata, provenance: { ...metadata.provenance, extra: "untrusted" }, payload: { configuration: {} } }), /provenance does not match/u);
});

test("rejects oversized payloads before export or import", async () => {
  const payload = { configuration: {}, text: Array.from({ length: 366 }, () => "\u0800".repeat(4096)) };
  await assert.rejects(createRunArtifactEnvelope({ ...metadata, payload }), /4 MiB export limit/u);
  await assert.rejects(createRunArtifactEnvelope({ ...metadata, payload: { configuration: {}, value: Number.NaN } }), /finite numeric values/u);
});
