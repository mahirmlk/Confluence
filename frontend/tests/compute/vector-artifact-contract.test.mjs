import assert from "node:assert/strict";
import test from "node:test";
import { compareGuestLabRunArtifacts, validateGuestLabRunArtifact } from "../../src/lib/compute/lab-artifact-contract.ts";
import { createRunArtifactEnvelope } from "../../src/lib/compute/run-artifact-envelope.ts";
import { inspectVectors } from "../../src/lib/math/vector-core.mjs";

const coordinates = { vectorA: [3, 4], vectorB: [0, 0] };

async function artifact(config = coordinates, resultConfig = config, provenance = { engine: "JavaScript Web Worker", algorithm: "vectors" }, runId = "vectors-run-1") {
  return createRunArtifactEnvelope({
    run_id: runId,
    module_id: "vectors",
    execution_mode: "live-local",
    created_at: "2026-12-09T00:00:00.000Z",
    engine_id: "JavaScriptEngine",
    provenance,
    config_field: "config",
    payload: { config, result: inspectVectors(resultConfig.vectorA, resultConfig.vectorB) },
  });
}

test("accepts recomputed vector geometry and preserves undefined zero-vector metrics", async () => {
  const saved = await validateGuestLabRunArtifact(await artifact());
  assert.equal(saved.module_id, "vectors");
  assert.equal(saved.payload.result.dot, 0);
  assert.equal(saved.payload.result.cosineSimilarity, null);
  assert.equal(saved.payload.result.angleRadians, null);
  assert.equal(saved.payload.result.projectionScale, null);
  assert.equal(saved.payload.result.projectionOnB, null);
  assert.equal(saved.payload.result.rejectionFromB, null);
});

test("rejects tampered vector outputs and out-of-bounds coordinates", async () => {
  const valid = await artifact();
  const altered = structuredClone(valid.payload.result);
  altered.distance += 0.1;
  const forged = await createRunArtifactEnvelope({
    run_id: "vectors-tampered",
    module_id: "vectors",
    execution_mode: "live-local",
    created_at: "2026-12-09T00:00:00.000Z",
    engine_id: "JavaScriptEngine",
    provenance: valid.provenance,
    config_field: "config",
    payload: { config: valid.payload.config, result: altered },
  });
  await assert.rejects(validateGuestLabRunArtifact(forged), /contract/u);

  const outOfBounds = await artifact({ vectorA: [5.01, 0], vectorB: [0, 1] }, coordinates);
  await assert.rejects(validateGuestLabRunArtifact(outOfBounds), /contract/u);
});

test("rejects seed provenance because vector geometry has no stochastic seed", async () => {
  const seeded = await artifact(coordinates, coordinates, {
    engine: "JavaScript Web Worker",
    algorithm: "vectors",
    seed: 42,
  }, "vectors-seeded");
  await assert.rejects(validateGuestLabRunArtifact(seeded), /contract/u);
});

test("compares recomputed vector geometry and keeps undefined zero-vector deltas unavailable", async () => {
  const baseline = await artifact();
  const candidate = await artifact({ vectorA: [3, 4], vectorB: [4, 0] }, { vectorA: [3, 4], vectorB: [4, 0] }, undefined, "vectors-candidate");
  const comparison = compareGuestLabRunArtifacts(baseline, candidate);
  assert.equal(comparison.compatible, true);
  assert.equal(comparison.metrics.length, 11);
  const cosine = comparison.metrics.find((item) => item.name === "Cosine similarity");
  assert.equal(cosine.baseline, null);
  assert.equal(cosine.candidate, 0.6);
  assert.equal(cosine.delta, null);
  assert.ok(comparison.metrics.every((item) => item.delta === null || Number.isFinite(item.delta)));
});
