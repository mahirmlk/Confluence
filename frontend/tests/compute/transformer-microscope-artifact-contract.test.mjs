import assert from "node:assert/strict";
import test from "node:test";
import { validateGuestLabRunArtifact } from "../../src/lib/compute/lab-artifact-contract.ts";
import { createRunArtifactEnvelope } from "../../src/lib/compute/run-artifact-envelope.ts";
import { createDefaultLoraFactors } from "../../src/lib/transformer/lora-adapter.ts";
import {
  runTransformerExperiment,
  TRANSFORMER_EXPERIMENT_CONTENT_VERSION,
} from "../../src/lib/transformer/experiment.ts";

const transformerConfig = (overrides = {}) => ({
  contentVersion: TRANSFORMER_EXPERIMENT_CONTENT_VERSION,
  prompt: "the cat sat.",
  factors: createDefaultLoraFactors(2),
  ...overrides,
});

async function artifact(config = transformerConfig(), result = runTransformerExperiment({
  prompt: config.prompt,
  factors: config.factors,
}), provenance = { engine: "JavaScript Web Worker", algorithm: "transformer-microscope", worker_elapsed_ms: 2 }, runId = "transformer-run-1") {
  return createRunArtifactEnvelope({
    run_id: runId,
    module_id: "transformer-microscope",
    execution_mode: "live-local",
    created_at: "2026-12-09T00:00:00.000Z",
    engine_id: "JavaScriptEngine",
    provenance,
    config_field: "config",
    payload: { config, result },
  });
}

test("accepts exact base and LoRA-adapted forward passes with causal probabilities", async () => {
  const config = transformerConfig();
  const saved = await validateGuestLabRunArtifact(await artifact(config));
  assert.deepEqual(saved.payload.result, runTransformerExperiment({ prompt: config.prompt, factors: config.factors }));
  const { base, adapted, update, comparison } = saved.payload.result;
  assert.equal(base.tokens.length, 5);
  assert.equal(base.tokens[0].text, "[BOS]");
  assert.equal(update.rank, 2);
  assert.equal(update.trainableParameterCount, 16);
  assert.equal(comparison.tolerance, 1e-12);
  for (const output of [base, adapted]) {
    assert.ok(Math.abs(output.probabilities.reduce((sum, value) => sum + value, 0) - 1) < 1e-10);
    for (const head of output.heads) for (let row = 0; row < output.tokens.length; row += 1) {
      for (let column = row + 1; column < output.tokens.length; column += 1) {
        assert.equal(head.scores[row][column], null);
        assert.equal(head.weights[row][column], 0);
      }
    }
  }
});

test("rejects altered tensors, invalid controls, stale content, and fabricated seed provenance", async () => {
  const valid = await artifact();
  const altered = structuredClone(valid.payload.result);
  altered.adapted.probabilities[0] += 0.01;
  await assert.rejects(validateGuestLabRunArtifact(await artifact(valid.payload.config, altered)), /contract/u);

  const rankFive = { A: Array.from({ length: 4 }, () => Array(5).fill(0)), B: Array.from({ length: 5 }, () => Array(4).fill(0)), alpha: 1 };
  const invalidConfigs = [
    transformerConfig({ contentVersion: "stale" }),
    transformerConfig({ prompt: "word ".repeat(8) }),
    transformerConfig({ prompt: "x".repeat(121) }),
    transformerConfig({ factors: { ...createDefaultLoraFactors(1), alpha: 8.1 } }),
    transformerConfig({ factors: rankFive }),
  ];
  for (const [index, config] of invalidConfigs.entries()) {
    await assert.rejects(validateGuestLabRunArtifact(await artifact(config, {}, undefined, `transformer-invalid-${index}`)), /contract/u);
  }

  const seeded = await createRunArtifactEnvelope({
    run_id: "transformer-seeded",
    module_id: "transformer-microscope",
    execution_mode: "live-local",
    created_at: "2026-12-09T00:00:00.000Z",
    engine_id: "JavaScriptEngine",
    provenance: { engine: "JavaScript Web Worker", algorithm: "transformer-microscope", seed: 17 },
    config_field: "config",
    payload: valid.payload,
  });
  await assert.rejects(validateGuestLabRunArtifact(seeded), /contract/u);
});
