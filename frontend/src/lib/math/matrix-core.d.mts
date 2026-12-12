export type MatrixEigenvalues =
  | { kind: "distinct-real"; values: [number, number] }
  | { kind: "repeated-real"; values: [number, number] }
  | { kind: "complex"; real: number; imaginary: number };

export interface MatrixTransformInspection {
  matrix: [[number, number], [number, number]];
  vector: [number, number];
  transformedVector: [number, number];
  rowProducts: [number, number];
  determinant: number;
  trace: number;
  rank: number;
  isSingular: boolean;
  inverse: [[number, number], [number, number]] | null;
  inverseCheckMaxDeviation: number | null;
  frobeniusNorm: number;
  eigenvalues: MatrixEigenvalues;
  eigenvectors: Array<[number, number] | null>;
  axisImages: { x: Array<[number, number]>; y: Array<[number, number]> };
}

export function inspectMatrixTransform(matrix: number[][], vector: number[]): MatrixTransformInspection;
export function formatMatrix(matrix: number[][]): string;
export const MATRIX_LIMITS: Readonly<{
  dimension: 2;
  entryMagnitude: 3;
  vectorComponentMagnitude: 5;
}>;
