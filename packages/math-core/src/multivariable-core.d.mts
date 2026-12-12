export interface MultivariableInspection {
  a: number;
  b: number;
  c: number;
  d: number;
  e: number;
  x: number;
  y: number;
  thetaDeg: number;
  fx: number;
  gradient: [number, number];
  gradientNorm: number;
  hessian: [[number, number], [number, number]];
  hessianDeterminant: number;
  hessianTrace: number;
  classification: "local-min" | "local-max" | "saddle" | "degenerate";
  stationaryPoint: [number, number] | null;
  directionalDerivative: number;
  direction: [number, number];
  fdPartialX: number;
  fdPartialY: number;
  fdDeviationX: number;
  fdDeviationY: number;
  samples: Array<[number, number, number]>;
}

export function inspectMultivariable(request: {
  a: number; b: number; c: number; d: number; e: number; x: number; y: number; thetaDeg: number;
}): MultivariableInspection;
export const MULTIVARIABLE_LIMITS: Readonly<{ bound: 3; gridPoints: 11 }>;
