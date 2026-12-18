export interface ContinuousInspection {
  distribution: "normal" | "exponential";
  parameters: { mean: number; stdDev: number } | { rate: number };
  a: number;
  b: number;
  probabilityBetween: number;
  probabilityBelowA: number;
  probabilityAboveB: number;
  densityAtA: number;
  densityAtB: number;
  mean: number;
  variance: number;
  stdDev: number;
  median: number;
  q025: number;
  q975: number;
  modes: number[];
  curveX: number[];
  curvePdf: number[];
}

export type ContinuousRequest =
  | { distribution: "normal"; mean: number; stdDev: number; a: number; b: number }
  | { distribution: "exponential"; rate: number; a: number; b: number };

export function inspectContinuous(request: ContinuousRequest): ContinuousInspection;
export function normalCdf(z: number): number;
export function normalPpf(p: number): number;
export const CONTINUOUS_LIMITS: Readonly<{
  maxMeanAbs: 5;
  minStdDev: 0.1;
  maxStdDev: 5;
  minRate: 0.05;
  maxRate: 5;
  curvePoints: 61;
}>;
