import assert from "node:assert/strict";
import test from "node:test";
import { createRunArtifactEnvelope } from "../../src/lib/compute/run-artifact-envelope.ts";
import { compareGuestLabRunArtifacts } from "../../src/lib/compute/lab-artifact-contract.ts";
import { compareSpecializedLabArtifacts } from "../../src/lib/compute/specialized-lab-comparison.ts";
import {
  estimateEfficiency,
  INFERENCE_EFFICIENCY_CONTENT_VERSION,
  serializeEfficiencyEstimate,
} from "../../src/lib/llm/inference-efficiency.mjs";
import { RETRIEVAL_EXPERIMENT_VERSION, runRetrievalArtifactExperiment } from "../../src/lib/retrieval/experiment.mjs";
import { createDefaultLoraFactors } from "../../src/lib/transformer/lora-adapter.ts";
import { runTransformerExperiment, TRANSFORMER_EXPERIMENT_CONTENT_VERSION } from "../../src/lib/transformer/experiment.ts";
import { runVisionExperiment, VISION_EXPERIMENT_CONTENT_VERSION } from "../../src/lib/vision/image-ops.ts";

async function envelope(moduleId, config, result, runId) {
  return createRunArtifactEnvelope({
    run_id: runId,
    module_id: moduleId,
    execution_mode: "live-local",
    created_at: "2026-12-09T00:00:00.000Z",
    engine_id: "JavaScriptEngine",
    provenance: { engine: "JavaScript Web Worker", algorithm: moduleId },
    config_field: "config",
    payload: { config, result },
  });
}

const retrievalConfig = (overrides = {}) => ({
  contentVersion: RETRIEVAL_EXPERIMENT_VERSION,
  operation: "retrieve",
  queryId: "split-evidence",
  customQuery: "",
  chunkSize: 420,
  overlap: 64,
  topK: 5,
  topic: "all",
  k1: 1.2,
  b: 0.75,
  graphDepth: 2,
  contextBudget: 1200,
  manualChoices: {},
  selectedChunkId: null,
  ...overrides,
});

test("retrieval comparison requires the same guided relevance evaluator", async () => {
  const beforeConfig = retrievalConfig();
  const afterConfig = retrievalConfig({ k1: 2.1, chunkSize: 500, overlap: 80 });
  const before = await envelope("retrieval", beforeConfig, runRetrievalArtifactExperiment(beforeConfig), "retrieval-before");
  const after = await envelope("retrieval", afterConfig, runRetrievalArtifactExperiment(afterConfig), "retrieval-after");
  const comparison = compareSpecializedLabArtifacts(before, after);
  assert.equal(comparison.compatible, true);
  assert.equal(comparison.metrics.length, 6);
  assert.equal(comparison.metrics[0].baseline, before.payload.result.evaluation.precisionAtK);
  assert.equal(comparison.metrics[0].candidate, after.payload.result.evaluation.precisionAtK);
  assert.equal(comparison.metrics[0].delta, comparison.metrics[0].candidate - comparison.metrics[0].baseline);
  assert.equal(comparison.metrics[4].unit, "documents");
  assert.deepEqual(compareGuestLabRunArtifacts(before, after), comparison);

  const customConfig = retrievalConfig({ queryId: "custom", customQuery: "Which source describes a split?" });
  const custom = await envelope("retrieval", customConfig, runRetrievalArtifactExperiment(customConfig), "retrieval-custom");
  assert.equal(compareSpecializedLabArtifacts(before, custom).compatible, false);
  const differentKConfig = retrievalConfig({ topK: 4 });
  const differentK = await envelope("retrieval", differentKConfig, runRetrievalArtifactExperiment(differentKConfig), "retrieval-k4");
  assert.equal(compareSpecializedLabArtifacts(before, differentK).compatible, false);
});

test("vision comparison derives segmentation quality and confusion counts", async () => {
  const beforeConfig = { contentVersion: VISION_EXPERIMENT_CONTENT_VERSION, operation: "preview", kernel: "edge-x", stride: 1, threshold: 128 };
  const afterConfig = { ...beforeConfig, kernel: "identity", threshold: 210 };
  const before = await envelope("computer-vision", beforeConfig, runVisionExperiment({ operation: beforeConfig.operation, kernel: beforeConfig.kernel, stride: beforeConfig.stride, threshold: beforeConfig.threshold }), "vision-before");
  const after = await envelope("computer-vision", afterConfig, runVisionExperiment({ operation: afterConfig.operation, kernel: afterConfig.kernel, stride: afterConfig.stride, threshold: afterConfig.threshold }), "vision-after");
  const comparison = compareSpecializedLabArtifacts(before, after);
  assert.equal(comparison.compatible, true);
  assert.deepEqual(comparison.metrics.slice(0, 5).map(({ name }) => name), ["Pixel accuracy", "Intersection over union", "Dice coefficient", "Precision", "Recall"]);
  assert.equal(comparison.metrics[1].baseline, before.payload.result.metrics.iou);
  assert.equal(comparison.metrics[1].candidate, after.payload.result.metrics.iou);
  assert.equal(comparison.metrics[5].unit, "pixels");
  assert.equal(comparison.metrics[5].baseline, before.payload.result.metrics.truePositive);
});

test("transformer comparison requires an identical prompt and reports the computed adapter deviation", async () => {
  const baseFactors = createDefaultLoraFactors(2);
  const changedFactors = structuredClone(baseFactors);
  changedFactors.A[0][0] = 0.2;
  changedFactors.B[0][0] = 0.3;
  const beforeConfig = { contentVersion: TRANSFORMER_EXPERIMENT_CONTENT_VERSION, prompt: "the cat sat", factors: baseFactors };
  const afterConfig = { ...beforeConfig, factors: changedFactors };
  const before = await envelope("transformer-microscope", beforeConfig, runTransformerExperiment({ prompt: beforeConfig.prompt, factors: beforeConfig.factors }), "transformer-before");
  const after = await envelope("transformer-microscope", afterConfig, runTransformerExperiment({ prompt: afterConfig.prompt, factors: afterConfig.factors }), "transformer-after");
  const comparison = compareSpecializedLabArtifacts(before, after);
  assert.equal(comparison.compatible, true);
  assert.equal(comparison.metrics[0].name, "Adapter maximum probability deviation from base");
  assert.equal(comparison.metrics[0].baseline, before.payload.result.comparison.maxAbsDifference);
  assert.equal(comparison.metrics[0].candidate, after.payload.result.comparison.maxAbsDifference);
  const otherPromptConfig = { ...afterConfig, prompt: "the cat sat on mat" };
  const otherPrompt = await envelope("transformer-microscope", otherPromptConfig, runTransformerExperiment({ prompt: otherPromptConfig.prompt, factors: otherPromptConfig.factors }), "transformer-other-prompt");
  assert.equal(compareSpecializedLabArtifacts(before, otherPrompt).compatible, false);
});

const efficiencyConfig = (overrides = {}) => ({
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

function efficiencyResult(config) {
  const { contentVersion: _version, ...computeConfig } = config;
  return serializeEfficiencyEstimate(estimateEfficiency(computeConfig));
}

test("inference-efficiency comparison scales decimal BigInt estimates without measuring runtime", async () => {
  const beforeConfig = efficiencyConfig();
  const afterConfig = efficiencyConfig({ kvHeads: 12 });
  const before = await envelope("inference-efficiency", beforeConfig, efficiencyResult(beforeConfig), "efficiency-before");
  const after = await envelope("inference-efficiency", afterConfig, efficiencyResult(afterConfig), "efficiency-after");
  const comparison = compareSpecializedLabArtifacts(before, after);
  assert.equal(comparison.compatible, true);
  assert.equal(comparison.metrics[0].name, "Model parameters");
  assert.equal(comparison.metrics[0].baseline, Number(BigInt(before.payload.result.parameterCount) / 1_000_000n) + Number(BigInt(before.payload.result.parameterCount) % 1_000_000n) / 1_000_000);
  assert.equal(comparison.metrics[1].unit, "MiB");
  assert.equal(comparison.metrics[5].unit, "TFLOPs");
  assert.match(comparison.reason, /not measured/u);
});

test("unrelated modules remain unhandled by the specialized comparison helper", () => {
  assert.equal(compareSpecializedLabArtifacts({ module_id: "vectors" }, { module_id: "vectors" }), null);
});
