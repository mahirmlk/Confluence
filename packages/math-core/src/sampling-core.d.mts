export interface SamplingInspection {
  mean: number;
  stdDev: number;
  sampleSize: number;
  seed: number;
  replicates: number;
  replicateMeans: number[];
  theoreticalSe: number;
  ciHalfWidth: number;
  empiricalMean: number;
  empiricalStd: number;
  coverage: number;
  minimum: number;
  maximum: number;
  seCurve: Array<[number, number]>;
}

export function inspectSampling(request: {
  mean: number; stdDev: number; sampleSize: number; seed: number;
}): SamplingInspection;
export const SAMPLING_LIMITS: Readonly<{ replicates: 200; maxSampleSize: 200; z95: 1.96 }>;
