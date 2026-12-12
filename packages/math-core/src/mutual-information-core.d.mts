export interface MutualInformationInspection {
  jointWeights: number[][];
  joint: number[][];
  marginalX: number[];
  marginalY: number[];
  entropyX: number;
  entropyY: number;
  jointEntropy: number;
  mutualInformation: number;
  mutualInformationBits: number;
  decompositionResidual: number;
  conditionalEntropyXGivenY: number;
  conditionalEntropyYGivenX: number;
  normalizedMutualInformation: number | null;
  conditionalYGivenX: number[][];
}

export function inspectMutualInformation(jointWeights: number[][]): MutualInformationInspection;
export const MUTUAL_INFORMATION_LIMITS: Readonly<{ size: 3; maxWeight: 10 }>;
