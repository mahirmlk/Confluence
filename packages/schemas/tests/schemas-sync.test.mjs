import assert from "node:assert/strict";
import { createHash } from "node:crypto";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import test from "node:test";

const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");
const FILES = ["worker-contract.ts", "run-artifact-envelope.ts"];
const hash = (buf) => createHash("sha256").update(buf.toString("utf8").replace(/\r\n/gu, "\n")).digest("hex");

test("every synced file is byte-identical (EOL-normalized) between package and frontend copy", () => {
  for (const file of FILES) {
    const source = fs.readFileSync(path.join(root, "src", file));
    const copy = fs.readFileSync(path.resolve(root, "../../frontend/src/lib/compute", file));
    assert.equal(hash(copy), hash(source), file);
  }
});

test("package metadata declares exports and sync entry point", () => {
  const pkg = JSON.parse(fs.readFileSync(path.join(root, "package.json"), "utf8"));
  assert.equal(pkg.name, "@confluence/schemas");
  assert.equal(pkg.private, true);
  assert.equal(pkg.exports["./worker-contract"], "./src/worker-contract.ts");
  assert.equal(pkg.exports["./run-artifact-envelope"], "./src/run-artifact-envelope.ts");
  assert.match(pkg.scripts.sync, /sync-schemas/u);
});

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
