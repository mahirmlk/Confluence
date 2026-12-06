import test from "node:test";
import assert from "node:assert/strict";
import { EXPERIMENT_EVENT_SCHEMA_VERSION, isValidExperimentEventTransition, LOCAL_COMPUTE_PROTOCOL_VERSION, parseExperimentEvent } from "../../src/lib/compute/worker-contract.ts";

const provenance = {
  engine: "Pyodide Web Worker",
  pyodide_version: "0.27.7",
  python_version: "3.12.1",
  scikit_learn_version: "1.6.1",
  scikit_image_version: null,
  numpy_version: "2.2.2",
  seed: 42,
  ml_core_sha256: "a".repeat(64),
  worker_elapsed_ms: 1250,
};

test("accepts a versioned result only with bounded runtime provenance", () => {
  const event = parseExperimentEvent({
    schema_version: EXPERIMENT_EVENT_SCHEMA_VERSION,
    protocol_version: LOCAL_COMPUTE_PROTOCOL_VERSION,
    run_id: "run-test",
    attempt_id: "attempt-test",
    request_id: 1,
    sequence: 1,
    timestamp: "2026-12-04T00:00:00.000Z",
    source: "Pyodide Web Worker",
    type: "result",
    result: { grid: [[0, 1]] },
    provenance,
  });
  assert.equal(event?.type, "result");
  assert.equal(event?.provenance.ml_core_sha256, provenance.ml_core_sha256);
});

test("labels exact cached outputs as replay events with their original runtime provenance", () => {
  const replay = parseExperimentEvent({
    schema_version: EXPERIMENT_EVENT_SCHEMA_VERSION,
    protocol_version: LOCAL_COMPUTE_PROTOCOL_VERSION,
    run_id: "run-replay",
    attempt_id: "attempt-replay",
    request_id: 9,
    sequence: 1,
    timestamp: "2026-12-04T00:00:00.000Z",
    source: "ReplayEngine",
    type: "result",
    result: { score: 0.9, cache_hit: true },
    provenance: {
      engine: "ReplayEngine",
      source_engine: "Pyodide Web Worker",
      source_run_id: "run-original",
      replayed_at: "2026-12-04T00:00:00.000Z",
      source_provenance: provenance,
    },
  });
  assert.equal(replay?.source, "ReplayEngine");
  assert.equal(replay?.type, "result");
  assert.equal(replay?.provenance.source_run_id, "run-original");
  assert.equal(parseExperimentEvent({ ...replay, type: "started" }), null);
  assert.equal(isValidExperimentEventTransition(null, "result", "ReplayEngine"), true);
  assert.equal(isValidExperimentEventTransition(null, "result", "Pyodide Web Worker"), false);
});

test("bounds worker events and permits diagnostic errors up to 4 KiB", () => {
  const base = {
    schema_version: EXPERIMENT_EVENT_SCHEMA_VERSION,
    protocol_version: LOCAL_COMPUTE_PROTOCOL_VERSION,
    run_id: "run-test", attempt_id: "attempt-test", request_id: 1, sequence: 1,
    timestamp: "2026-12-04T00:00:00.000Z", source: "Pyodide Web Worker",
  };
  assert.equal(parseExperimentEvent({ ...base, protocol_version: 1, type: "canceled" }), null);
  assert.equal(parseExperimentEvent({ ...base, sequence: 0, type: "canceled" }), null);
  assert.equal(parseExperimentEvent({ ...base, sequence: 2147483648, type: "started" }), null);
  assert.equal(parseExperimentEvent({ ...base, request_id: 2147483648, type: "started" }), null);
  assert.equal(parseExperimentEvent({ ...base, type: "progress", message: "x".repeat(513) }), null);
  assert.equal(parseExperimentEvent({ ...base, type: "error", message: "x".repeat(1000) })?.type, "error");
  assert.equal(parseExperimentEvent({ ...base, type: "error", message: "x".repeat(4097) }), null);
  assert.equal(parseExperimentEvent({ ...base, type: "result", result: {}, provenance: { ...provenance, worker_elapsed_ms: 86_400_001 } }), null);
  assert.equal(parseExperimentEvent({ ...base, type: "result", result: {}, provenance: { ...provenance, cache_hit: "yes" } }), null);
  assert.equal(parseExperimentEvent({ ...base, type: "started", debug_payload: "unbounded extra data" }), null);
  assert.equal(parseExperimentEvent({ ...base, type: "progress", message: "work", hidden: { unbounded: true } }), null);
  assert.equal(parseExperimentEvent({ ...base, type: "result", result: {}, provenance: { ...provenance, provider_key: "unexpected" } }), null);
  assert.deepEqual(
    ["queued", "started", "cancel_requested", "canceled"].map((type) => parseExperimentEvent({ ...base, type, ...(type === "queued" ? { message: "queued" } : {}) })?.type),
    ["queued", "started", "cancel_requested", "canceled"],
  );
  assert.equal(parseExperimentEvent({ ...base, timestamp: "yesterday", type: "started" }), null);
  assert.equal(parseExperimentEvent({ ...base, run_id: "bad id", type: "started" }), null);
  assert.equal(parseExperimentEvent({ ...base, source: "server", type: "started" }), null);
});

test("rejects incomplete results and invalid provenance digests", () => {
  const base = {
    schema_version: EXPERIMENT_EVENT_SCHEMA_VERSION, protocol_version: LOCAL_COMPUTE_PROTOCOL_VERSION,
    run_id: "run-test", attempt_id: "attempt-test", request_id: 1, sequence: 1,
    timestamp: "2026-12-04T00:00:00.000Z", source: "Pyodide Web Worker", type: "result", result: {},
  };
  assert.equal(parseExperimentEvent({ ...base, provenance }), null);
  assert.equal(parseExperimentEvent({ ...base, provenance: { ...provenance, ml_core_sha256: "bad" } }), null);
  assert.equal(parseExperimentEvent({ ...base, provenance: { ...provenance, seed: -1 } }), null);
  assert.equal(parseExperimentEvent({ ...base, provenance: { ...provenance, unexpected: "extra" } }), null);
});

test("rejects non-finite and structurally oversized worker results", () => {
  const base = {
    schema_version: EXPERIMENT_EVENT_SCHEMA_VERSION, protocol_version: LOCAL_COMPUTE_PROTOCOL_VERSION,
    run_id: "run-test", attempt_id: "attempt-test", request_id: 1, sequence: 1,
    timestamp: "2026-12-04T00:00:00.000Z", source: "Pyodide Web Worker",
    type: "result", provenance,
  };
  assert.equal(parseExperimentEvent({ ...base, result: { grid: [[Number.NaN]] } }), null);
  assert.equal(parseExperimentEvent({ ...base, result: { output: "x".repeat(4097) } }), null);

  const nested = {};
  let cursor = nested;
  for (let depth = 0; depth < 18; depth += 1) {
    cursor.child = {};
    cursor = cursor.child;
  }
  assert.equal(parseExperimentEvent({ ...base, result: nested }), null);
  assert.equal(parseExperimentEvent({ ...base, result: { values: new Array(150_000).fill(1) } }), null);
});

test("accepts the shared lifecycle for JavaScript worker results with bounded provenance", () => {
  const base = {
    schema_version: EXPERIMENT_EVENT_SCHEMA_VERSION,
    protocol_version: LOCAL_COMPUTE_PROTOCOL_VERSION,
    run_id: "local-1", attempt_id: "local-1-attempt-1", request_id: 1,
    timestamp: "2026-12-04T00:00:00.000Z", source: "JavaScript Web Worker",
  };
  const queued = parseExperimentEvent({ ...base, sequence: 1, type: "queued", message: "accepted" });
  const started = parseExperimentEvent({ ...base, sequence: 2, type: "started" });
  const result = parseExperimentEvent({
    ...base, sequence: 3, type: "result", result: { seed: 42, schedule: { beta: [0, 0.2] } },
    provenance: { engine: "JavaScript Web Worker", algorithm: "generative-diffusion", seed: 42, worker_elapsed_ms: 3 },
  });
  assert.equal(queued?.source, "JavaScript Web Worker");
  assert.equal(started?.type, "started");
  assert.equal(result?.type, "result");
  assert.equal(result?.provenance.algorithm, "generative-diffusion");
  const deterministicWorkflow = parseExperimentEvent({
    ...base, sequence: 4, type: "result", result: { workflow: { status: "succeeded" } },
    provenance: { engine: "JavaScript Web Worker", algorithm: "agent-workflow", worker_elapsed_ms: 8 },
  });
  assert.equal(deterministicWorkflow?.type, "result");
  assert.equal(deterministicWorkflow?.provenance.seed, undefined);
  const deterministicEvaluation = parseExperimentEvent({
    ...base, sequence: 5, type: "result", result: { evaluation: { suiteVersion: "agent-workflow-fixed-v1", cases: [] } },
    provenance: { engine: "JavaScript Web Worker", algorithm: "agent-evaluation", worker_elapsed_ms: 3 },
  });
  assert.equal(deterministicEvaluation?.type, "result");
  assert.equal(deterministicEvaluation?.provenance.algorithm, "agent-evaluation");
  assert.equal(isValidExperimentEventTransition(null, "queued"), true);
  assert.equal(isValidExperimentEventTransition("queued", "started"), true);
  assert.equal(isValidExperimentEventTransition("started", "result"), true);
  assert.equal(isValidExperimentEventTransition("result", "started"), false);
  assert.equal(parseExperimentEvent({ ...base, sequence: 3, type: "result", result: {}, provenance: { engine: "JavaScript Web Worker", algorithm: "generative-diffusion", seed: -1 } }), null);
});

test("accepts correlated TensorFlow.js checkpoints and a pinned live-local terminal result", () => {
  const base = {
    schema_version: EXPERIMENT_EVENT_SCHEMA_VERSION,
    protocol_version: LOCAL_COMPUTE_PROTOCOL_VERSION,
    run_id: "neural-run-1", attempt_id: "neural-run-1:attempt-1", request_id: 7,
    timestamp: "2026-12-04T00:00:00.000Z", source: "TensorFlow.js Web Worker",
  };
  const provenance = {
    engine: "TensorFlow.js", mode: "live-local", version: "4.22.0", backend: "cpu",
    started_at: "2026-12-04T00:00:00.000Z", seed: 42, worker_elapsed_ms: 250,
  };
  const events = [
    { ...base, sequence: 1, type: "queued", message: "accepted" },
    { ...base, sequence: 2, type: "started" },
    { ...base, sequence: 3, type: "checkpoint", checkpoint_kind: "dataset", payload: { samples: [{ id: 0, label: 0 }] } },
    { ...base, sequence: 4, type: "checkpoint", checkpoint_kind: "epoch", payload: { snapshot: { epoch: 1 }, decision_grid: new Float32Array([0.2, 0.8]) } },
    { ...base, sequence: 5, type: "result", result: { runtime: { backend: "cpu" } }, provenance },
  ];
  const parsed = events.map(parseExperimentEvent);
  assert.deepEqual(parsed.map((event) => event?.type), ["queued", "started", "checkpoint", "checkpoint", "result"]);
  assert.equal(parsed[4]?.source, "TensorFlow.js Web Worker");
  assert.equal(parsed[4]?.provenance.version, "4.22.0");
  assert.equal(parseExperimentEvent({ ...events[3], payload: { decision_grid: new Float32Array([Number.NaN]) } }), null);
  assert.equal(parseExperimentEvent({ ...events[4], provenance: { ...provenance, version: "4.23.0" } }), null);
  assert.equal(isValidExperimentEventTransition("started", "checkpoint"), true);
  assert.equal(isValidExperimentEventTransition("checkpoint", "result"), true);
});
