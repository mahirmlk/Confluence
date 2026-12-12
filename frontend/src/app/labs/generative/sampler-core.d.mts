export type SamplerKind = "ddim-eta0" | "ddim-eta0.5" | "ddim-eta1" | "ancestral";

export declare function wassersteinToTarget(
  samples: number[],
  mixture?: { means: readonly number[]; weights: readonly number[]; componentStdDev: number },
): number;

export declare function posteriorX0Mean(
  valueAtT: number,
  t: number,
  schedule: { steps: number; alphaBar: readonly number[] },
): number;

export declare function ddimSubsequence(nfe: number, totalSteps?: number): number[];

export declare function runSamplerComparison(options?: {
  sampler?: SamplerKind;
  nfe?: number;
  samples?: number;
  seed?: number;
}): {
  sampler: SamplerKind;
  nfe: number;
  samples: number;
  wasserstein: number;
  mean: number;
  targetMean: number;
  sd: number;
  targetSd: number;
  modeMassError: number;
  modeShares: number[];
  values: number[];
};
