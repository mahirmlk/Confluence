export declare const VIT_LIMITS: Readonly<{
  imageSize: number;
  patchSizes: readonly number[];
  dModelRange: readonly [number, number];
}>;

export declare function makeTinyShapeImage(label: number, seed?: number): number[];

export interface VitPatch {
  index: number;
  gridX: number;
  gridY: number;
  vector: number[];
}

export declare function patchify(pixels: number[], patchSize: number): VitPatch[];

export interface ViTPatchPass {
  patchSize: number;
  gridSize: number;
  dModel: number;
  useCls: boolean;
  tokenCount: number;
  patchCount: number;
  patches: Array<{ index: number; gridX: number; gridY: number; meanIntensity: number }>;
  tokensBefore: number[][];
  attentionWeights: number[][];
  tokensAfter: number[][];
  meanTokenCosineBefore: number;
  meanTokenCosineAfter: number;
}

export declare function runViTPatchPass(
  pixels: number[],
  options?: { patchSize?: number; dModel?: number; useCls?: boolean; seed?: number },
): ViTPatchPass;
