export interface MixtureComponent { weight: number; mean: number; sd: number }
export declare const GUIDANCE_CLASSES: Readonly<{
  A: readonly MixtureComponent[];
  B: readonly MixtureComponent[];
}>;
export declare const GUIDANCE_LIMITS: Readonly<{ maxGuidance: number; maxSamples: number; maxSteps: number }>;
export declare function mixtureScore(x: number, components: readonly MixtureComponent[]): number;
export declare function unconditionalScore(x: number): number;
export declare function conditionalScore(x: number, classLabel: "A" | "B"): number;
export declare function guidedScore(x: number, classLabel: "A" | "B", guidanceWeight: number): number;
export declare function sampleGuided(options?: {
  guidanceWeight?: number;
  classLabel?: "A" | "B";
  samples?: number;
  steps?: number;
  stepSize?: number;
  seed?: number;
}): number[];
export declare function summarizeGuidance(
  samples: number[],
  classLabel?: "A" | "B",
): { inClassRegion: number; nearModes: number; mean: number; sd: number; count: number };
