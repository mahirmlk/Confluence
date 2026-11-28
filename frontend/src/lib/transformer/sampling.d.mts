export type SamplingMode = "greedy" | "sample";

export interface SamplingOptions {
  mode: SamplingMode;
  seed: number;
  maxNewTokens: number;
  temperature?: number;
  topK?: number;
}

export interface SamplingStep {
  step: number;
  context: string;
  contextTokens: Array<{ text: string; id: number }>;
  logits: number[];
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
  seed: number;
  requestedTokens: number;
  generatedTokens: number;
  truncatedByContext: boolean;
  stopReason: "context-limit" | "requested-token-limit";
  vocabulary: string[];
  provenance: string;
  steps: SamplingStep[];
}

export declare const SAMPLING_LIMITS: Readonly<{
  maxNewTokens: 6;
  maxTopK: 6;
  minTemperature: 0.1;
  maxTemperature: 2;
}>;
export declare const SAMPLING_PROVENANCE: string;
export declare function runSamplingExperiment(rawPrompt: unknown, options: SamplingOptions): SamplingResult;
