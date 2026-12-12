import assert from "node:assert/strict";
import test from "node:test";
import { validateGuestLabRunArtifact } from "../../src/lib/compute/lab-artifact-contract.ts";
import { createRunArtifactEnvelope } from "../../src/lib/compute/run-artifact-envelope.ts";
import { runSamplingExperiment } from "../../src/lib/transformer/sampling.mjs";

const options = (overrides = {}) => ({
  mode: "sample",
  seed: 42,
  temperature: 0.8,
  topK: 3,
  topP: 0.9,
  repetitionPenalty: 1,
  maxNewTokens: 4,
  ...overrides,
});

async function artifact(prompt = "the cat", samplingOptions = options(), runId = "sampling-run-1", result = runSamplingExperiment(prompt, samplingOptions), provenance = { engine: "JavaScript Web Worker", algorithm: "text-generation", seed: samplingOptions.seed }) {
  return createRunArtifactEnvelope({
    run_id: runId,
    module_id: "text-generation",
    execution_mode: "live-local",
    created_at: "2026-12-09T00:00:00.000Z",
    engine_id: "JavaScriptEngine",
    provenance,
    config_field: "config",
    payload: { config: { prompt, options: samplingOptions }, result },
  });
}

test("accepts bounded deterministic local sampling runs for guest artifact replay", async () => {
  const saved = await validateGuestLabRunArtifact(await artifact("  the cat  "));
  assert.equal(saved.module_id, "text-generation");
  assert.equal(saved.payload.result.prompt, "the cat");
  assert.equal(saved.payload.result.seed, 42);
  assert.equal(saved.payload.result.steps.length, 4);
});

test("rejects tampered sampling results and out-of-range prompts or decoding options", async () => {
  const valid = await artifact();
  const altered = structuredClone(valid.payload.result);
  altered.generatedText += " forged";
  const forged = await artifact("the cat", options(), "sampling-tampered", altered);
  await assert.rejects(validateGuestLabRunArtifact(forged), /contract/u);

  const invalidOptions = await artifact("the cat", options({ maxNewTokens: 7 }), "sampling-invalid-budget", runSamplingExperiment("the cat", options()));
  await assert.rejects(validateGuestLabRunArtifact(invalidOptions), /contract/u);

  const invalidPrompt = await artifact("x".repeat(121), options(), "sampling-invalid-prompt", runSamplingExperiment("the cat", options()));
  await assert.rejects(validateGuestLabRunArtifact(invalidPrompt), /contract/u);
});

test("requires the saved seed provenance to match the exact decoding configuration", async () => {
  const mismatched = await artifact("the cat", options(), "sampling-wrong-seed", undefined, {
    engine: "JavaScript Web Worker",
    algorithm: "text-generation",
    seed: 43,
  });
  await assert.rejects(validateGuestLabRunArtifact(mismatched), /contract/u);
});
