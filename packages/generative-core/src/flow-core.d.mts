export interface FlowTarget {
  label: string;
  means: ReadonlyArray<readonly [number, number]>;
  weights: ReadonlyArray<number>;
  sigma: number;
}

export interface FlowMatchingOptions {
  targetId: string;
  particleCount: number;
  steps: number;
  method: "euler" | "midpoint";
  seed: number;
}

export interface FlowPointSummary {
  count: number;
  mean: [number, number];
  stdDev: [number, number];
}

export interface FlowMatchingResult {
  config: FlowMatchingOptions;
  target: {
    id: string;
    label: string;
    means: Array<[number, number]>;
    weights: number[];
    sigma: number;
  };
  starts: Array<[number, number]>;
  trajectories: Array<Array<[number, number]>>;
  finalPoints: Array<[number, number]>;
  fieldGrid: Array<{ point: [number, number]; velocity: [number, number] }>;
  sourceSummary: FlowPointSummary;
  finalSummary: FlowPointSummary;
  targetSummary: { mean: [number, number]; stdDev: [number, number] };
}

export const FLOW_LIMITS: Readonly<{
  minSteps: 8;
  maxSteps: 64;
  minParticles: 32;
  maxParticles: 512;
  minSeed: 0;
  maxSeed: 9999;
}>;

export const FLOW_TARGETS: Readonly<Record<string, FlowTarget>>;
export const FLOW_METHODS: ReadonlyArray<"euler" | "midpoint">;

export function validateFlowOptions(options: unknown): FlowMatchingOptions;
export function flowVelocity(point: number[], t: number, target: FlowTarget): [number, number];
export function runFlowMatchingExperiment(options: FlowMatchingOptions): FlowMatchingResult;
