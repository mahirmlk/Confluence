import test from "node:test";
import assert from "node:assert/strict";
import fs from "node:fs";
import { buildSchedule, runDiffusionExperiment } from "../../src/app/labs/generative/diffusion-core.mjs";
import {
  assessSignalRetentionChallenge,
  createDiffusionRunArtifact,
  DEFAULT_DIFFUSION_PRESET,
  SIGNAL_PRESERVATION_PRESET,
} from "../../src/app/labs/generative/diffusion-ui.mjs";

const diffusionPage = fs.readFileSync(new URL("../../src/app/labs/generative/GenerativeDiffusionLab.tsx", import.meta.url), "utf8");
const diffusionWorker = fs.readFileSync(new URL("../../src/app/labs/generative/diffusion.worker.ts", import.meta.url), "utf8");
const computeEstimateNote = fs.readFileSync(new URL("../../src/components/compute/ComputeEstimateNote.tsx", import.meta.url), "utf8");
const labModeSwitcher = fs.readFileSync(new URL("../../src/components/labs/LabModeSwitcher.tsx", import.meta.url), "utf8");

test("contrasting presets use bounded parameters and produce different terminal signal retention", () => {
  const defaultSchedule = buildSchedule(DEFAULT_DIFFUSION_PRESET.steps, 0.02, DEFAULT_DIFFUSION_PRESET.betaEnd);
  const retainedSchedule = buildSchedule(SIGNAL_PRESERVATION_PRESET.steps, 0.02, SIGNAL_PRESERVATION_PRESET.betaEnd);

  assert.ok(DEFAULT_DIFFUSION_PRESET.steps >= 8 && DEFAULT_DIFFUSION_PRESET.steps <= 100);
  assert.ok(SIGNAL_PRESERVATION_PRESET.steps >= 8 && SIGNAL_PRESERVATION_PRESET.steps <= 100);
  assert.ok(SIGNAL_PRESERVATION_PRESET.sampleCount >= 64 && SIGNAL_PRESERVATION_PRESET.sampleCount <= 512);
  assert.ok(retainedSchedule.alphaBar.at(-1) > defaultSchedule.alphaBar.at(-1));
  assert.ok(retainedSchedule.alphaBar.at(-1) > 0.5);
});

test("signal-retention challenge is checked against the computed terminal alpha-bar", () => {
  assert.equal(assessSignalRetentionChallenge(null, 0.4), null);
  assert.deepEqual(assessSignalRetentionChallenge(true, 0.6), {
    correct: true,
    expected: true,
    terminalAlphaBar: 0.6,
  });
  assert.equal(assessSignalRetentionChallenge(false, 0.6).correct, false);
  assert.equal(assessSignalRetentionChallenge(false, 0.5).correct, true);
  assert.throws(() => assessSignalRetentionChallenge(true, Number.NaN), /finite/);
  assert.throws(() => assessSignalRetentionChallenge("yes", 0.5), /answer/);
});

test("run artifact records reproducible parameters, computed outputs and honest execution mode", () => {
  const result = runDiffusionExperiment({ steps: 8, sampleCount: 64, seed: 17 });
  const artifact = createDiffusionRunArtifact(result, "2026-11-29T00:00:00.000Z", {
    runId: "local-1",
    completedAt: "2026-11-28T23:59:59.000Z",
  });

  assert.equal(artifact.schemaVersion, 1);
  assert.equal(artifact.executionMode, "deterministic simulation");
  assert.match(artifact.modelType, /not a trained neural model/);
  assert.equal(artifact.createdAt, "2026-11-29T00:00:00.000Z");
  assert.deepEqual(artifact.run, { runId: "local-1", completedAt: "2026-11-28T23:59:59.000Z" });
  assert.deepEqual(artifact.configuration, {
    seed: 17,
    sampleCount: 64,
    steps: 8,
    betaStart: result.schedule.beta[1],
    betaEnd: result.schedule.beta[8],
    targetMixture: { means: [-3, 0, 3], weights: [0.25, 0.5, 0.25], componentStdDev: 0.45 },
  });
  assert.deepEqual(artifact.result, result);
  assert.throws(() => createDiffusionRunArtifact(result, "not-a-date"), /timestamp/);
});

test("diffusion export uses the shared envelope and preserves simulation provenance", () => {
  assert.match(diffusionPage, /createRunArtifactEnvelope\(/u);
  assert.match(diffusionPage, /new JavaScriptRunCoordinator/u);
  assert.match(diffusionPage, /runner\.start<DiffusionResult>\("generative-diffusion"/u);
  assert.match(diffusionPage, /coordinatorRef\.current\?\.cancel\(runId\)/u);
  assert.match(diffusionPage, /<ComputeEstimateNote estimate=\{computeEstimate\}/u);
  assert.match(computeEstimateNote, /Object\.entries\(estimate\.resourceLimits\)/u);
  assert.match(computeEstimateNote, /Device-specific run time and peak memory are not measured/u);
  assert.match(diffusionPage, /module_id: "generative-diffusion"/u);
  assert.match(diffusionPage, /execution_mode: "deterministic-simulation"/u);
  assert.match(diffusionPage, /payload: artifact as unknown as Record<string, unknown>/u);
  for (const field of ["schema_version", "protocol_version", "run_id", "attempt_id", "request_id", "sequence", "timestamp", "source"]) {
    assert.match(diffusionWorker, new RegExp(`${field}:`, "u"));
  }
  assert.match(diffusionWorker, /type: "queued"/u);
  assert.match(diffusionWorker, /type: "started"/u);
  assert.match(diffusionWorker, /worker_elapsed_ms:/u);
  assert.match(diffusionWorker, /hasExactOptions\(message\.options\)/u);
  assert.match(diffusionWorker, /Object\.keys\(message\)\.length !== 5/u);
});

test("diffusion Learn and Research views use computed evidence and preserve the analytic limitation", () => {
  assert.match(diffusionPage, /useState<LabViewMode>\("learn"\)/u);
  assert.match(diffusionPage, /<LabModeSwitcher mode=\{viewMode\} onModeChange=\{setViewMode\}/u);
  assert.match(diffusionPage, /Changing views preserves controls, the completed run, and the selected timestep; it does not rerun or reseed/u);
  assert.match(diffusionPage, /<DiffusionModeContext mode=\{viewMode\}/u);
  assert.match(diffusionPage, /result\.schedule\.alphaBar\[timestep\]/u);
  assert.match(diffusionPage, /selectedNoisySummary\.mean/u);
  assert.match(diffusionPage, /selectedTheory\.mean/u);
  assert.match(diffusionPage, /In the distribution histogram, blue is the target mixture[\s\S]*trajectory plot, the blue line is one forward path/u);
  assert.match(diffusionPage, /runtimeProvenance\.algorithm/u);
  assert.match(diffusionPage, /schedule\.beta\.map\(\(beta, index\)/u);
  assert.match(diffusionPage, /aria-label="Diffusion lesson limitations"/u);
  assert.match(diffusionPage, /Reverse sampling starts from the exact final mixture distribution/u);
  assert.match(labModeSwitcher, /aria-pressed=\{mode === option\}/u);
});
