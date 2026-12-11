export interface BinomialInspection {
  n: number;
  p: number;
  k: number;
  pmf: number[];
  cdfThroughK: number;
  tailAtLeastK: number;
  probabilityExactlyK: number;
  expectedCountPerThousand: number;
  mean: number;
  variance: number;
  stdDev: number;
  modes: number[];
}

export function inspectBinomial(n: number, p: number, k: number): BinomialInspection;
export const BINOMIAL_LIMITS: Readonly<{ maxTrials: 30 }>;
