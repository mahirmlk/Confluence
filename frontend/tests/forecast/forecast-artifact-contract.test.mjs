import assert from "node:assert/strict";
import test from "node:test";
import { compareGuestLabRunArtifacts, validateGuestLabRunArtifact } from "../../src/lib/compute/lab-artifact-contract.ts";
import { createRunArtifactEnvelope } from "../../src/lib/compute/run-artifact-envelope.ts";
import { runForecastExperiment } from "../../src/lib/forecast/baselines.mjs";

const forecastConfig = (overrides = {}) => ({
  length: 96,
  period: 12,
  trainingFraction: 0.75,
  seed: 42,
  level: 18,
  trendPerStep: 0.11,
  seasonalAmplitude: 3.5,
  noiseStd: 0.75,
  ...overrides,
});

async function artifact(config = forecastConfig(), runId = "forecast-run-1", resultConfig = config) {
  return createRunArtifactEnvelope({
    run_id: runId,
    module_id: "forecasting",
    execution_mode: "live-local",
    created_at: "2026-12-09T00:00:00.000Z",
    engine_id: "JavaScriptEngine",
    provenance: { engine: "JavaScript Web Worker", algorithm: "forecasting", seed: config.seed },
    config_field: "config",
    payload: { config, result: runForecastExperiment(resultConfig) },
  });
}

test("accepts bounded deterministic ForecastLab runs for local artifact replay", async () => {
  const saved = await artifact();
  const validated = await validateGuestLabRunArtifact(saved);
  assert.equal(validated.module_id, "forecasting");
  assert.equal(validated.payload.result.actual.length, 24);
  assert.equal(validated.payload.result.evaluation, "single chronological fixed-origin holdout; every baseline is fitted from training values only");
});

test("rejects out-of-range configs and payloads that do not match recomputed scientific results", async () => {
  const badConfig = await artifact(forecastConfig({ length: 10 }), "forecast-bad-config", forecastConfig());
  await assert.rejects(validateGuestLabRunArtifact(badConfig), /contract/u);

  const valid = await artifact();
  const alteredResult = structuredClone(valid.payload.result);
  alteredResult.metrics.naive.mae += 1;
  const forged = await createRunArtifactEnvelope({
    run_id: "forecast-run-forged",
    module_id: "forecasting",
    execution_mode: "live-local",
    created_at: "2026-12-09T00:00:00.000Z",
    engine_id: "JavaScriptEngine",
    provenance: valid.provenance,
    config_field: "config",
    payload: { config: valid.payload.config, result: alteredResult },
  });
  await assert.rejects(validateGuestLabRunArtifact(forged), /contract/u);

  const mismatchedProvenance = await createRunArtifactEnvelope({
    run_id: "forecast-run-wrong-seed",
    module_id: "forecasting",
    execution_mode: "live-local",
    created_at: "2026-12-09T00:00:00.000Z",
    engine_id: "JavaScriptEngine",
    provenance: { ...valid.provenance, seed: 43 },
    config_field: "config",
    payload: { config: valid.payload.config, result: valid.payload.result },
  });
  await assert.rejects(validateGuestLabRunArtifact(mismatchedProvenance), /contract/u);
});

test("compares baseline errors only for the same source sequence and fixed-origin holdout", async () => {
  const baseline = await artifact(forecastConfig({ noiseStd: 0 }), "forecast-baseline");
  const sameData = await artifact(forecastConfig({ noiseStd: 0, seed: 99 }), "forecast-repeat");
  const compatible = compareGuestLabRunArtifacts(baseline, sameData);
  assert.equal(compatible.compatible, true);
  assert.equal(compatible.metrics.length, 9);
  assert.ok(compatible.metrics.every((item) => item.delta === 0));

  const differentSource = await artifact(forecastConfig({ seed: 43 }), "forecast-other-source");
  const incompatible = compareGuestLabRunArtifacts(baseline, differentSource);
  assert.equal(incompatible.compatible, false);
  assert.deepEqual(incompatible.metrics, []);

  const differentHoldout = await artifact(forecastConfig({ noiseStd: 0, trainingFraction: 0.8 }), "forecast-other-split");
  const splitMismatch = compareGuestLabRunArtifacts(baseline, differentHoldout);
  assert.equal(splitMismatch.compatible, false);
  assert.deepEqual(splitMismatch.metrics, []);
});
