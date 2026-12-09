import assert from "node:assert/strict";
import test from "node:test";
import { validateGuestLabRunArtifact } from "../../src/lib/compute/lab-artifact-contract.ts";
import { createRunArtifactEnvelope } from "../../src/lib/compute/run-artifact-envelope.ts";
import {
  estimateEfficiency,
  INFERENCE_EFFICIENCY_CONTENT_VERSION,
  serializeEfficiencyEstimate,
} from "../../src/lib/llm/inference-efficiency.mjs";

const config = (overrides = {}) => ({
  contentVersion: INFERENCE_EFFICIENCY_CONTENT_VERSION,
  hiddenSize: 768,
  layers: 24,
  queryHeads: 12,
  kvHeads: 3,
  batchSize: 1,
  promptTokens: 128,
  generatedTokens: 64,
  vocabularySize: 32_000,
  ffnMultiplier: 4,
  tileSize: 64,
  ...overrides,
});

async function artifact(runConfig = config(), result = serializeEfficiencyEstimate(estimateEfficiency(Object.fromEntries(
  Object.entries(runConfig).filter(([key]) => key !== "contentVersion"),
)))) {
  return createRunArtifactEnvelope({
    run_id: "efficiency-run-1",
    module_id: "inference-efficiency",
    execution_mode: "live-local",
    created_at: "2026-12-09T00:00:00.000Z",
    engine_id: "JavaScriptEngine",
    provenance: { engine: "JavaScript Web Worker", algorithm: "inference-efficiency", worker_elapsed_ms: 3 },
    config_field: "config",
    payload: { config: runConfig, result },
  });
}

test("accepts exact deterministic resource estimates with portable integer strings", async () => {
  const saved = await validateGuestLabRunArtifact(await artifact());
  const expected = serializeEfficiencyEstimate(estimateEfficiency({
    hiddenSize: 768,
    layers: 24,
    queryHeads: 12,
    kvHeads: 3,
    batchSize: 1,
    promptTokens: 128,
    generatedTokens: 64,
    vocabularySize: 32_000,
    ffnMultiplier: 4,
    tileSize: 64,
  }));
  assert.deepEqual(saved.payload.result, expected);
  assert.equal(saved.payload.result.parameterCount, expected.parameterCount);
  assert.equal(typeof saved.payload.result.cacheOnTotalFlops, "string");
  assert.equal(saved.provenance.worker_elapsed_ms, 3);
});

test("rejects altered outputs, incompatible grouped heads, stale content and seed claims", async () => {
  const valid = await artifact();
  const altered = structuredClone(valid.payload.result);
  altered.precisions[0].weightBytes = "1";
  await assert.rejects(validateGuestLabRunArtifact(await artifact(valid.payload.config, altered)), /contract/u);

  for (const invalidConfig of [
    config({ contentVersion: "stale" }),
    config({ hiddenSize: 769 }),
    config({ queryHeads: 12, kvHeads: 5 }),
    config({ promptTokens: 8192, generatedTokens: 1 }),
  ]) {
    await assert.rejects(validateGuestLabRunArtifact(await artifact(invalidConfig, {})), /contract/u);
  }

  const seeded = await createRunArtifactEnvelope({
    run_id: "efficiency-seeded",
    module_id: "inference-efficiency",
    execution_mode: "live-local",
    created_at: "2026-12-09T00:00:00.000Z",
    engine_id: "JavaScriptEngine",
    provenance: { engine: "JavaScript Web Worker", algorithm: "inference-efficiency", seed: 42 },
    config_field: "config",
    payload: valid.payload,
  });
  await assert.rejects(validateGuestLabRunArtifact(seeded), /contract/u);
});
