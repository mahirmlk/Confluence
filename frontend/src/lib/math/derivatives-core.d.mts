export interface CriticalPoint {
  x: number;
  kind: "local-max" | "local-min" | "stationary";
}

export interface DerivativesInspection {
  a: number;
  b: number;
  c: number;
  d: number;
  x: number;
  fx: number;
  fpx: number;
  fppx: number;
  fdDerivative: number;
  fdDeviation: number;
  secantSlope: number;
  secantHalfWidth: number;
  tangentIntercept: number;
  criticalPoints: CriticalPoint[];
  inflectionX: number | null;
  samples: Array<[number, number]>;
}

export function inspectDerivatives(request: {
  a: number; b: number; c: number; d: number; x: number;
}): DerivativesInspection;
export const DERIVATIVES_LIMITS: Readonly<{ coefficientBound: 3; xBound: 3 }>;
