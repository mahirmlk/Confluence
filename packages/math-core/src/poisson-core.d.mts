export interface PoissonInspection {
  lambda: number;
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

export function inspectPoisson(lambda: number, k: number): PoissonInspection;
export const POISSON_LIMITS: Readonly<{ maxLambda: 20; maxSupport: 80 }>;
