export interface SpanInspection {
  a: [number, number];
  b: [number, number];
  alpha: number;
  beta: number;
  target: [number, number];
  combination: [number, number];
  determinant: number;
  area: number;
  isIndependent: boolean;
  coordinates: [number, number] | null;
  reconstructedTarget: [number, number] | null;
  onLineThroughA: boolean;
  corners: Array<[number, number]>;
}

export function inspectSpan(request: {
  a: number[]; b: number[]; alpha: number; beta: number; target: number[];
}): SpanInspection;
export const SPAN_LIMITS: Readonly<{ vectorBound: 5; coefficientBound: 3 }>;
