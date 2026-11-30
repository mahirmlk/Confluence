export interface SamplingDistributionOptions {
  logits: number[];
  previousTokenIds?: number[];
  repetitionPenalty?: number;
  temperature?: number;
  topK?: number | null;
  topP?: number;
}

export interface SamplingCandidate {
  tokenId: number;
  probabilityAfterTopK: number;
  probabilityAfterFiltering: number;
  retained: boolean;
}

export interface SamplingDistribution {
  adjustedLogits: number[];
  temperatureScaledLogits: number[];
  distributionBeforeFiltering: number[];
  candidates: SamplingCandidate[];
  retainedTokenIds: number[];
  probabilities: number[];
  removedCount: number;
}

export function prepareSamplingDistribution(
  options: SamplingDistributionOptions,
): SamplingDistribution;

export function sampleFromDistribution(
  tokenIds: number[],
  probabilities: number[],
  randomValue: number,
): { tokenId: number; probability: number; cumulativeProbability: number };

export const SAMPLING_LIMITS: Readonly<{
  maxVocabularySize: number;
  maxHistorySize: number;
  maxTemperature: number;
  maxRepetitionPenalty: number;
}>;
