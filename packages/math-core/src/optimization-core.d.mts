export interface OptimizationInspection {
  a: number;
  b: number;
  startX: number;
  startY: number;
  method: string;
  lr: number;
  steps: number;
  trajectory: Array<[number, number]>;
  losses: number[];
  finalPoint: [number, number];
  finalValue: number;
  finalGradientNorm: number;
  diverged: boolean;
  stepsExecuted: number;
  conditionNumber: number;
}

export function inspectOptimization(request: {
  a: number; b: number; startX: number; startY: number; method: string; lr: number; steps: number;
}): OptimizationInspection;
export const OPTIMIZATION_METHODS: readonly string[];
export const OPTIMIZATION_LIMITS: Readonly<{
  maxSteps: 200; curvatureMin: 0.1; curvatureMax: 10; startBound: 3; lrMin: 0.001; lrMax: 2;
}>;
