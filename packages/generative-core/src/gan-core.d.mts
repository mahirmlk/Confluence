export declare const GAN_TARGET: Readonly<{ modes: readonly number[]; sigma: number }>;

export interface GanHistoryPoint {
  step: number;
  discriminatorLoss: number;
  generatorLoss: number;
  discriminatorAccuracy: number;
  coverage: number;
  leftShare: number;
  rightShare: number;
  generatorA: number;
  generatorB: number;
}

export interface GanRunResult {
  history: GanHistoryPoint[];
  generator: { a: number; b: number };
  discriminator: { w: number; q: number; c: number };
  targetModes: number[];
  finalSamples: number[];
  finalReal: number[];
}

export declare function modeCoverage(
  samples: number[],
  radius?: number,
): { coverage: number; leftShare: number; rightShare: number };

export declare function trainTinyGan(options?: {
  steps?: number;
  learningRate?: number;
  seed?: number;
  batchSize?: number;
}): GanRunResult;
