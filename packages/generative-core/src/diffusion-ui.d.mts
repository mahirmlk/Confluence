import type { DiffusionResult } from "./diffusion-core.mjs";

export interface DiffusionPreset {
  readonly steps: number;
  readonly betaEnd: number;
  readonly sampleCount: number;
  readonly seed: number;
}

export const DEFAULT_DIFFUSION_PRESET: DiffusionPreset;
export const SIGNAL_PRESERVATION_PRESET: DiffusionPreset;

export function assessSignalRetentionChallenge(
  answer: boolean | null,
  terminalAlphaBar: number,
): { correct: boolean; expected: boolean; terminalAlphaBar: number } | null;

export function createDiffusionRunArtifact(
  result: DiffusionResult,
  createdAt?: string,
  runMetadata?: { runId?: string; completedAt?: string },
): {
  schemaVersion: 1;
  lab: string;
  executionMode: "deterministic simulation";
  modelType: string;
  createdAt: string;
  run: { runId: string | null; completedAt: string | null };
  configuration: {
    seed: number;
    sampleCount: number;
    steps: number;
    betaStart: number;
    betaEnd: number;
    targetMixture: { means: number[]; weights: number[]; componentStdDev: number };
  };
  result: DiffusionResult;
};
