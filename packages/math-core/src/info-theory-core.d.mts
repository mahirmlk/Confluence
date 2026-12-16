export interface InfoTheoryInspection {
  pWeights: number[];
  qWeights: number[];
  p: number[];
  q: number[];
  entropyP: number;
  entropyQ: number;
  entropyPBits: number;
  entropyQBits: number;
  crossEntropyPQ: number | null;
  crossEntropyQP: number | null;
  klPQ: number | null;
  klQP: number | null;
  jsDivergence: number;
  maxEntropy: number;
}

export function inspectInfoTheory(pWeights: number[], qWeights: number[]): InfoTheoryInspection;
export const INFO_THEORY_LIMITS: Readonly<{ outcomes: 4; maxWeight: 10 }>;
