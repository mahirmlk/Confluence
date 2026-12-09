import assert from "node:assert/strict";
import test from "node:test";
import { validateGuestLabRunArtifact } from "../../src/lib/compute/lab-artifact-contract.ts";
import { createRunArtifactEnvelope } from "../../src/lib/compute/run-artifact-envelope.ts";
import { runTokenizerExperiment, TOKENIZER_EXPERIMENT_VERSION } from "../../src/lib/llm/tokenizer-experiment.mjs";

const tokenizerConfig = (overrides = {}) => ({
  contentVersion: TOKENIZER_EXPERIMENT_VERSION,
  corpus: "café 🌐 café 🌐",
  input: "café 🌐",
  mergeCount: 8,
  position: 7,
  selectedTokenId: null,
  ...overrides,
});

async function artifact(config = tokenizerConfig(), resultConfig = config, provenance = { engine: "JavaScript Web Worker", algorithm: "tokenizer-position" }, runId = "tokenizer-run-1") {
  const { contentVersion, ...computeConfig } = resultConfig;
  return createRunArtifactEnvelope({
    run_id: runId,
    module_id: "tokenizer-position",
    execution_mode: "live-local",
    created_at: "2026-12-09T00:00:00.000Z",
    engine_id: "JavaScriptEngine",
    provenance,
    config_field: "config",
    payload: { config, result: runTokenizerExperiment(computeConfig) },
  });
}

test("accepts a deterministic tokenizer-position artifact with Unicode byte and source offsets", async () => {
  const saved = await validateGuestLabRunArtifact(await artifact());
  assert.deepEqual(saved.payload.result, runTokenizerExperiment({
    corpus: saved.payload.config.corpus,
    input: saved.payload.config.input,
    mergeCount: saved.payload.config.mergeCount,
    position: saved.payload.config.position,
    selectedTokenId: saved.payload.config.selectedTokenId,
  }));
  assert.equal(saved.module_id, "tokenizer-position");
  assert.equal(saved.payload.result.inputBytes, new TextEncoder().encode("café 🌐").byteLength);
  assert.equal(saved.payload.result.tokens[0].start, 0);
  assert.equal(saved.payload.result.tokens.at(-1).end, "café 🌐".length);
  assert.equal(saved.payload.result.tokens.at(-1).byteEnd, new TextEncoder().encode("café 🌐").byteLength);
});

test("rejects altered tokenizer evidence, invalid bounds, and unsupported content versions", async () => {
  const valid = await artifact();
  const altered = structuredClone(valid.payload.result);
  altered.tokens[0].byteStart += 1;
  const forged = await createRunArtifactEnvelope({
    run_id: "tokenizer-run-tampered",
    module_id: "tokenizer-position",
    execution_mode: "live-local",
    created_at: "2026-12-09T00:00:00.000Z",
    engine_id: "JavaScriptEngine",
    provenance: valid.provenance,
    config_field: "config",
    payload: { config: valid.payload.config, result: altered },
  });
  await assert.rejects(validateGuestLabRunArtifact(forged), /contract/u);

  const validConfig = tokenizerConfig();
  const invalidConfigs = [
    tokenizerConfig({ corpus: "a".repeat(2049) }),
    tokenizerConfig({ input: "a".repeat(513) }),
    tokenizerConfig({ mergeCount: 33 }),
    tokenizerConfig({ position: 25 }),
    tokenizerConfig({ selectedTokenId: 288 }),
  ];
  for (const invalidConfig of invalidConfigs) {
    const invalid = await artifact(invalidConfig, validConfig);
    await assert.rejects(validateGuestLabRunArtifact(invalid), /contract/u);
  }

  const staleVersion = await artifact(tokenizerConfig({ contentVersion: "old-content-version" }));
  await assert.rejects(validateGuestLabRunArtifact(staleVersion), /contract/u);
});

test("requires tokenizer-position's seedless worker provenance", async () => {
  const seeded = await artifact(tokenizerConfig(), tokenizerConfig(), {
    engine: "JavaScript Web Worker",
    algorithm: "tokenizer-position",
    seed: 42,
  }, "tokenizer-run-seeded");
  await assert.rejects(validateGuestLabRunArtifact(seeded), /contract/u);
});
