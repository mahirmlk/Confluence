import assert from "node:assert/strict";
import { createHash } from "node:crypto";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import test from "node:test";

const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");
const FILES = ["worker-contract.ts", "run-artifact-envelope.ts"];
const hash = (buf) => createHash("sha256").update(buf.toString("utf8").replace(/\r\n/gu, "\n")).digest("hex");



test("package sources run standalone (protocol versions + envelope round-trip)", async () => {
  const contract = await import("../src/worker-contract.ts");
  assert.equal(contract.EXPERIMENT_EVENT_SCHEMA_VERSION, 1);
  assert.equal(contract.LOCAL_COMPUTE_PROTOCOL_VERSION, 3);
  const envelope = await import("../src/run-artifact-envelope.ts");
  const created = await envelope.createRunArtifactEnvelope({
    run_id: "test-run-1",
    module_id: "forecasting",
    execution_mode: "live-local",
    created_at: "2026-01-01T00:00:00.000Z",
    engine_id: "JavaScriptEngine",
    provenance: { engine: "JavaScript Web Worker", algorithm: "forecasting", seed: 42 },
    config_field: "config",
    payload: { config: { algorithm: "naive" }, result: { ok: true } },
  });
  const unwrapped = await envelope.unwrapRunArtifactEnvelope(created);
  assert.equal(unwrapped.envelope.run_id, "test-run-1");
  assert.equal(unwrapped.payload.result.ok, true);
});
