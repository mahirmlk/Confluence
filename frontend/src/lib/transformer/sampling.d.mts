export type SamplingMode = "greedy" | "sample";

export interface SamplingOptions {
  mode: SamplingMode;
  seed: number;
  maxNewTokens: number;
  temperature?: number;
  topK?: number | null;
  topP?: number;
  repetitionPenalty?: number;
}

export interface SamplingStep {
  step: number;
  context: string;
  contextTokens: Array<{ text: string; id: number }>;
  logits: number[];
  modelProbabilities: number[];
  distributionBeforeFiltering: number[];
  candidates: Array<{
    tokenId: number;
    probabilityAfterTopK: number;
    probabilityAfterFiltering: number;
    retained: boolean;
  }>;
  probabilities: number[];
  selectedTokenId: number;
  selectedToken: string;
  selectedProbability: number;
}

export interface SamplingResult {
  prompt: string;
  generatedText: string;
  finalContext: string;
  mode: SamplingMode;
  temperature: number | null;
  topK: number | null;
  topP: number | null;
  repetitionPenalty: number | null;
  seed: number;
  requestedTokens: number;
  generatedTokens: number;
  truncatedByContext: boolean;
  stopReason: "context-limit" | "requested-token-limit";
  vocabulary: string[];
  provenance: string;
  steps: SamplingStep[];
}

export interface SamplingArtifact {
  schemaVersion: 1;
  kind: "confluence.tiny-transformer-sampling";
  execution: "deterministic-local-computation";
  model: { provenance: string; limitation: string };
  configuration: {
    prompt: string;
    mode: SamplingMode;
    seed: number;
    temperature: number | null;
    topK: number | null;
    topP: number | null;
    repetitionPenalty: number | null;
    requestedTokens: number;
  };
  result: {
    generatedText: string;
    finalContext: string;
    generatedTokens: number;
    truncatedByContext: boolean;
    stopReason: "context-limit" | "requested-token-limit";
    vocabulary: string[];
    steps: SamplingStep[];
  };
}

export declare const SAMPLING_LIMITS: Readonly<{
  maxNewTokens: 6;
  maxTopK: 6;
  minTemperature: 0.1;
  maxTemperature: 2;
  minTopP: 0.05;
  maxRepetitionPenalty: 4;
}>;
export declare const SAMPLING_PROVENANCE: string;
export declare function runSamplingExperiment(rawPrompt: unknown, options: SamplingOptions): SamplingResult;
export declare function createSamplingArtifact(result: SamplingResult): SamplingArtifact;
