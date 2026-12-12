export interface MatrixSvdInspection {
  matrix: [[number, number], [number, number]];
  singularValues: [number, number];
  energyFractions: Array<number | null>;
  conditionNumber: number | null;
  isSingular: boolean;
  frobeniusNorm: number;
  leftSingularVectors: Array<[number, number] | null>;
  rightSingularVectors: Array<[number, number] | null>;
  rank1Reconstruction: [[number, number], [number, number]];
  fullReconstruction: [[number, number], [number, number]];
  rank1ReconstructionError: number;
  fullReconstructionError: number;
  imageOfCircle: Array<[number, number]>;
  rank1ImageOfCircle: Array<[number, number]>;
}

export function inspectMatrixSvd(matrix: number[][]): MatrixSvdInspection;
export const MATRIX_SVD_LIMITS: Readonly<{ dimension: 2; entryMagnitude: 3 }>;
