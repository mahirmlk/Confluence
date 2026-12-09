import assert from "node:assert/strict";
import test from "node:test";
import { validateGuestLabRunArtifact } from "../../src/lib/compute/lab-artifact-contract.ts";
import { createRunArtifactEnvelope } from "../../src/lib/compute/run-artifact-envelope.ts";
import { runVisionExperiment, VISION_EXPERIMENT_CONTENT_VERSION } from "../../src/lib/vision/image-ops.ts";

const visionConfig = (overrides = {}) => ({
  contentVersion: VISION_EXPERIMENT_CONTENT_VERSION,
  operation: "preview",
  kernel: "edge-x",
  stride: 1,
  threshold: 128,
  ...overrides,
});

async function artifact(config = visionConfig(), result = runVisionExperiment(Object.fromEntries(
  Object.entries(config).filter(([key]) => key !== "contentVersion"),
)), runId = "vision-run-1") {
  return createRunArtifactEnvelope({
    run_id: runId,
    module_id: "computer-vision",
    execution_mode: "live-local",
    created_at: "2026-12-09T00:00:00.000Z",
    engine_id: "JavaScriptEngine",
    provenance: { engine: "JavaScript Web Worker", algorithm: "computer-vision", worker_elapsed_ms: 1 },
    config_field: "config",
    payload: { config, result },
  });
}

test("accepts exact fixture convolution, pooling, segmentation, metrics and boxes", async () => {
  const config = visionConfig({ kernel: "blur", stride: 2, threshold: 210 });
  const saved = await validateGuestLabRunArtifact(await artifact(config));
  const expected = runVisionExperiment({
    operation: config.operation,
    kernel: config.kernel,
    stride: config.stride,
    threshold: config.threshold,
  });
  assert.deepEqual(saved.payload.result, expected);
  assert.deepEqual(saved.payload.result.image, expected.image);
  assert.equal(saved.payload.result.rawFeature.width, 4);
  assert.equal(saved.payload.result.rawFeature.height, 4);
  assert.equal(saved.payload.result.metrics.truePositive, 9);
  assert.equal(saved.payload.result.metrics.falsePositive, 0);
  assert.equal(saved.payload.result.metrics.iou, 1);
  assert.equal(saved.payload.result.metrics.dice, 1);
  assert.deepEqual(saved.payload.result.components, [{ xMin: 3, yMin: 3, xMaxExclusive: 6, yMaxExclusive: 6, area: 9 }]);
});

test("rejects modified scientific output and invalid or stale controls", async () => {
  const valid = await artifact();
  const altered = structuredClone(valid.payload.result);
  altered.metrics.pixelAccuracy = 0;
  await assert.rejects(validateGuestLabRunArtifact(await artifact(valid.payload.config, altered)), /contract/u);

  const invalidConfigs = [
    visionConfig({ contentVersion: "stale" }),
    visionConfig({ kernel: "learned-cnn" }),
    visionConfig({ stride: 3 }),
    visionConfig({ threshold: 256 }),
    visionConfig({ threshold: "128" }),
  ];
  for (const [index, config] of invalidConfigs.entries()) {
    const envelope = await artifact(config, {}, `vision-invalid-${index}`);
    await assert.rejects(validateGuestLabRunArtifact(envelope), /contract/u);
  }
});

test("requires the worker algorithm provenance without a stochastic seed", async () => {
  const saved = await artifact();
  const seeded = await createRunArtifactEnvelope({
    run_id: "vision-run-seeded",
    module_id: "computer-vision",
    execution_mode: "live-local",
    created_at: "2026-12-09T00:00:00.000Z",
    engine_id: "JavaScriptEngine",
    provenance: { engine: "JavaScript Web Worker", algorithm: "computer-vision", seed: 42 },
    config_field: "config",
    payload: saved.payload,
  });
  await assert.rejects(validateGuestLabRunArtifact(seeded), /contract/u);
});
