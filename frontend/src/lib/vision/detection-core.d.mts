export interface BoundingBox {
  x: number;
  y: number;
  width: number;
  height: number;
  label?: string;
}

export interface Detection extends BoundingBox {
  score: number;
}

export declare function intersectionOverUnion(a: BoundingBox, b: BoundingBox): number;
export declare function nonMaximumSuppression(
  detections: Detection[],
  options?: { iouThreshold?: number; scoreThreshold?: number },
): Detection[];
export declare function evaluateDetections(
  groundTruth: BoundingBox[],
  predictions: BoundingBox[],
  options?: { iouThreshold?: number },
): {
  truePositives: number;
  falsePositives: number;
  falseNegatives: number;
  precision: number | null;
  recall: number | null;
  iouThreshold: number;
};
