export interface GeneratedImage {
  pixels: number[];
  datasetIndex: number;
  memorized: boolean;
}

export interface ImageDiffusionDatasetItem {
  id: number;
  label: number;
  pixels: number[];
}

export declare function makeImageDataset(count?: number, seed?: number): ImageDiffusionDatasetItem[];
export declare function posteriorWeights(
  xt: number[],
  t: number,
  schedule: { steps: number; alphaBar: readonly number[] },
  dataset: ImageDiffusionDatasetItem[],
): number[];
export declare function ancestralStep(
  xt: number[],
  t: number,
  s: number,
  schedule: { steps: number; alpha: readonly number[]; beta: readonly number[]; alphaBar: readonly number[] },
  dataset: ImageDiffusionDatasetItem[],
  random: () => number,
): { pixels: number[]; datasetIndex: number };
export declare function posteriorMeanImage(
  xt: number[],
  t: number,
  schedule: { steps: number; alphaBar: readonly number[] },
  dataset: ImageDiffusionDatasetItem[],
): number[];
export declare function ddimStep(
  xt: number[],
  t: number,
  s: number,
  schedule: { steps: number; alphaBar: readonly number[] },
  dataset: ImageDiffusionDatasetItem[],
): { pixels: number[]; datasetIndex: number };
export declare function generateImages(options?: {
  method?: "ancestral" | "ddim";
  nfe?: number;
  samples?: number;
  seed?: number;
  datasetSize?: number;
}): { generated: GeneratedImage[]; dataset: ImageDiffusionDatasetItem[]; scheduleSteps: number; method: string; nfe: number };
export declare function evaluateGenerated(
  generated: GeneratedImage[],
  dataset: ImageDiffusionDatasetItem[],
): {
  count: number;
  meanNearestDistance: number;
  memorizedFraction: number;
  templateClassShares: number[];
};
