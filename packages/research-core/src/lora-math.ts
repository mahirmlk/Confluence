/**
 * Exact small-matrix machinery for the LoRA paper page.
 *
 * A LoRA update replaces a full d×k weight update ΔW with the product
 * B·A of a d×r and an r×k matrix (r ≪ min(d, k)), applied as
 * W' = W + (α/r)·B·A. Everything here is exact arithmetic on tiny
 * matrices: factorization of a planted rank-2 target, the best rank-1
 * approximation by power iteration, and parameter accounting. No model
 * is fine-tuned and no language-model result is claimed.
 */

function assertMatrix(matrix: number[][], name: string): { rows: number; cols: number } {
  if (!Array.isArray(matrix) || matrix.length === 0 || !matrix.every((row) => Array.isArray(row) && row.length > 0)) {
    throw new Error(`${name} must be a non-empty rectangular matrix.`);
  }
  const cols = matrix[0].length;
  if (!matrix.every((row) => row.length === cols && row.every((value) => Number.isFinite(value)))) {
    throw new Error(`${name} must be rectangular with finite entries.`);
  }
  return { rows: matrix.length, cols };
}

export function matmul(left: number[][], right: number[][]): number[][] {
  const l = assertMatrix(left, "Left factor");
  const r = assertMatrix(right, "Right factor");
  if (l.cols !== r.rows) throw new Error(`Inner dimensions must agree: ${l.cols} vs ${r.rows}.`);
  return left.map((row) => Array.from({ length: r.cols }, (_, j) =>
    row.reduce((sum, value, t) => sum + value * right[t][j], 0)));
}

export function transpose(matrix: number[][]): number[][] {
  const { rows, cols } = assertMatrix(matrix, "Matrix");
  return Array.from({ length: cols }, (_, i) => Array.from({ length: rows }, (_, j) => matrix[j][i]));
}

export function frobeniusNorm(matrix: number[][]): number {
  assertMatrix(matrix, "Matrix");
  return Math.sqrt(matrix.flat().reduce((sum, value) => sum + value * value, 0));
}

export function subtract(left: number[][], right: number[][]): number[][] {
  const l = assertMatrix(left, "Left matrix");
  const r = assertMatrix(right, "Right matrix");
  if (l.rows !== r.rows || l.cols !== r.cols) throw new Error("Matrices must have identical shapes.");
  return left.map((row, i) => row.map((value, j) => value - right[i][j]));
}

/**
 * Best rank-1 approximation σ·u·vᵀ by power iteration on M·Mᵀ with a
 * deterministic seed vector. Returns null only for the zero matrix,
 * whose best rank-1 approximation error is 0.
 */
export function bestRank1Approximation(matrix: number[][]): { approximation: number[][]; singularValue: number } | null {
  const { rows, cols } = assertMatrix(matrix, "Matrix");
  if (frobeniusNorm(matrix) === 0) return null;
  const gram = matmul(matrix, transpose(matrix));
  let vector = Array.from({ length: rows }, (_, i) => 1 + ((i * 37) % 5) / 10);
  for (let iteration = 0; iteration < 200; iteration += 1) {
    const next = gram.map((row) => row.reduce((sum, value, j) => sum + value * vector[j], 0));
    const norm = Math.sqrt(next.reduce((sum, value) => sum + value * value, 0));
    if (norm === 0) return null;
    vector = next.map((value) => value / norm);
  }
  const sigmaU = matrix[0].map((_, j) => vector.reduce((sum, value, i) => sum + value * matrix[i][j], 0));
  const rightNorm = Math.sqrt(sigmaU.reduce((sum, value) => sum + value * value, 0));
  if (rightNorm === 0) return null;
  const singularValue = rightNorm;
  const v = sigmaU.map((value) => value / rightNorm);
  const approximation = vector.map((u) => v.map((value) => singularValue * u * value));
  void cols;
  return { approximation, singularValue };
}

/** Planted rank-2 target with known exact factors B* (4×2), A* (2×4). */
export function plantedDelta(): { target: number[][]; factorsB: number[][]; factorsA: number[][] } {
  const factorsB = [[1, 0], [0, 1], [1, 1], [2, -1]];
  const factorsA = [[2, 1, 0, -1], [0, 3, 1, 1]];
  return { target: matmul(factorsB, factorsA), factorsB, factorsA };
}

export interface LoraParameterCounts {
  full: number;
  lora: number;
  ratioPercent: number;
}

export function parameterCounts(dimension: number, rank: number): LoraParameterCounts {
  if (!Number.isInteger(dimension) || dimension < 2 || dimension > 16384) {
    throw new Error("Dimension must be an integer between 2 and 16384.");
  }
  if (!Number.isInteger(rank) || rank < 1 || rank > dimension) {
    throw new Error("Rank must be an integer between 1 and the dimension.");
  }
  const full = dimension * dimension;
  const lora = 2 * dimension * rank;
  return { full, lora, ratioPercent: (lora / full) * 100 };
}

/** Merged weight W + (α/r)·B·A, the LoRA inference-time form. */
export function mergeLoraUpdate(weight: number[][], factorsB: number[][], factorsA: number[][], alpha: number, rank: number): number[][] {
  const w = assertMatrix(weight, "Weight");
  const delta = matmul(factorsB, factorsA);
  const d = assertMatrix(delta, "Update");
  if (w.rows !== d.rows || w.cols !== d.cols) throw new Error("Update must match the weight shape.");
  if (!Number.isFinite(alpha) || alpha < 0) throw new Error("Alpha must be a finite non-negative number.");
  if (!Number.isInteger(rank) || rank < 1) throw new Error("Rank must be a positive integer.");
  const scale = alpha / rank;
  return weight.map((row, i) => row.map((value, j) => value + scale * delta[i][j]));
}
