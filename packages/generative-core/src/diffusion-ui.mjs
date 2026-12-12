import { DEFAULT_MIXTURE, LIMITS } from "./diffusion-core.mjs";

export const DEFAULT_DIFFUSION_PRESET = Object.freeze({
  steps: 64,
  betaEnd: 0.2,
  sampleCount: 256,
  seed: 42,
});

export const SIGNAL_PRESERVATION_PRESET = Object.freeze({
  steps: 12,
  betaEnd: 0.08,
  sampleCount: 256,
  seed: 42,
});

export function assessSignalRetentionChallenge(answer, terminalAlphaBar) {
  if (answer === null) return null;
  if (typeof answer !== "boolean") throw new TypeError("Challenge answer must be yes, no, or unanswered.");
  if (!Number.isFinite(terminalAlphaBar) || terminalAlphaBar < 0 || terminalAlphaBar > 1) {
    throw new RangeError("Terminal signal retention must be finite and between 0 and 1.");
  }
  const expected = terminalAlphaBar > 0.5;
  return { correct: answer === expected, expected, terminalAlphaBar };
}

export function createDiffusionRunArtifact(result, createdAt = new Date().toISOString(), runMetadata = {}) {
  if (!result || !Number.isInteger(result.seed) || !Number.isInteger(result.sampleCount)
    || !result.schedule || !Number.isInteger(result.schedule.steps)
    || !Array.isArray(result.schedule.beta) || result.schedule.beta.length !== result.schedule.steps + 1
    || result.schedule.steps < LIMITS.minSteps || result.schedule.steps > LIMITS.maxSteps
    || result.sampleCount < LIMITS.minSamples || result.sampleCount > LIMITS.maxSamples
    || !Number.isFinite(result.schedule.beta[1])
    || !Number.isFinite(result.schedule.beta[result.schedule.steps])) {
    throw new TypeError("Cannot export an invalid diffusion run.");
  }
  if (typeof createdAt !== "string" || !Number.isFinite(Date.parse(createdAt))) {
    throw new TypeError("Artifact timestamp must be a valid date string.");
  }
  if (runMetadata.runId !== undefined && (typeof runMetadata.runId !== "string" || !runMetadata.runId)) {
    throw new TypeError("Run ID must be a non-empty string.");
  }
  if (runMetadata.completedAt !== undefined
    && (typeof runMetadata.completedAt !== "string" || !Number.isFinite(Date.parse(runMetadata.completedAt)))) {
    throw new TypeError("Completion timestamp must be a valid date string.");
  }
  return {
    schemaVersion: 1,
    lab: "GEN-01 analytic Gaussian-mixture diffusion",
    executionMode: "deterministic simulation",
    modelType: "known-mixture exact-posterior sampler; not a trained neural model",
    createdAt,
    run: {
      runId: runMetadata.runId ?? null,
      completedAt: runMetadata.completedAt ?? null,
    },
    configuration: {
      seed: result.seed,
      sampleCount: result.sampleCount,
      steps: result.schedule.steps,
      betaStart: result.schedule.beta[1],
      betaEnd: result.schedule.beta[result.schedule.steps],
      targetMixture: {
        means: [...DEFAULT_MIXTURE.means],
        weights: [...DEFAULT_MIXTURE.weights],
        componentStdDev: DEFAULT_MIXTURE.componentStdDev,
      },
    },
    result,
  };
}
