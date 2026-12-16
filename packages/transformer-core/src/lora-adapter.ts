export const LORA_MATRIX_DIMENSION = 4;
export const LORA_MAX_RANK = LORA_MATRIX_DIMENSION;
export const LORA_MAX_ALPHA = 32;
export const LORA_MAX_FACTOR_ABS_VALUE = 4;

export interface LoraFactors {
  A: number[][];
  B: number[][];
  alpha: number;
}

export interface LoraUpdate {
  rank: number;
  scaling: number;
  baseWeights: number[][];
  deltaWeights: number[][];
  effectiveWeights: number[][];
  baseParameterCount: number;
  trainableParameterCount: number;
  trainableFraction: number;
}

export function createDefaultLoraFactors(rank: number): LoraFactors {
  if (!Number.isInteger(rank) || rank < 1 || rank > LORA_MAX_RANK) {
    throw new RangeError(`Rank must be an integer from 1 to ${LORA_MAX_RANK}.`);
  }
  const aBase = [0.2, 0.4, -0.1, 0.3];
  const bBase = [0.3, -0.2, 0.1, 0.4];
  const A = Array.from({ length: LORA_MATRIX_DIMENSION }, (_, row) =>
    Array.from({ length: rank }, (_, column) => aBase[(row + column) % LORA_MATRIX_DIMENSION] / (column + 1))
  );
  const B = Array.from({ length: rank }, (_, row) =>
    Array.from({ length: LORA_MATRIX_DIMENSION }, (_, column) => bBase[(column + row) % LORA_MATRIX_DIMENSION] / (row + 1))
  );
  return { A, B, alpha: rank };
}

export function computeLoraUpdate(baseWeights: number[][], factors: LoraFactors): LoraUpdate {
  const dimension = LORA_MATRIX_DIMENSION;
  if (!Array.isArray(baseWeights) || baseWeights.length !== dimension
    || baseWeights.some((row) => !Array.isArray(row) || row.length !== dimension || row.some((value) => !Number.isFinite(value)))) {
    throw new TypeError("Base weights must be a finite 4×4 matrix.");
  }
  if (!factors || !Number.isFinite(factors.alpha) || factors.alpha < 0 || factors.alpha > LORA_MAX_ALPHA) {
    throw new RangeError(`LoRA alpha must be between 0 and ${LORA_MAX_ALPHA}.`);
  }
  if (!Array.isArray(factors.A) || !Array.isArray(factors.B) || factors.A.length !== dimension
    || factors.A.some((row) => !Array.isArray(row)) || factors.B.length < 1 || factors.B.length > LORA_MAX_RANK) {
    throw new TypeError("A must be 4×rank and B must be rank×4.");
  }
  const rank = factors.B.length;
  if (factors.A.some((row) => row.length !== rank || row.some((value) => !Number.isFinite(value) || Math.abs(value) > LORA_MAX_FACTOR_ABS_VALUE))
    || factors.B.some((row) => row.length !== dimension || row.some((value) => !Number.isFinite(value) || Math.abs(value) > LORA_MAX_FACTOR_ABS_VALUE))) {
    throw new TypeError(`LoRA factors must be finite A(4×rank), B(rank×4) matrices bounded by ±${LORA_MAX_FACTOR_ABS_VALUE}.`);
  }
  const scaling = factors.alpha / rank;
  const deltaWeights = Array.from({ length: dimension }, (_, input) =>
    Array.from({ length: dimension }, (_, output) => scaling * factors.A[input].reduce(
      (sum, value, component) => sum + value * factors.B[component][output], 0,
    ))
  );
  const effectiveWeights = baseWeights.map((row, input) => row.map((value, output) => value + deltaWeights[input][output]));
  const baseParameterCount = dimension * dimension;
  const trainableParameterCount = dimension * rank + rank * dimension;
  return {
    rank,
    scaling,
    baseWeights: baseWeights.map((row) => [...row]),
    deltaWeights,
    effectiveWeights,
    baseParameterCount,
    trainableParameterCount,
    trainableFraction: trainableParameterCount / baseParameterCount,
  };
}

export function compareProbabilities(
  base: number[],
  adapted: number[],
  tolerance = 1e-12,
): { same: boolean; maxAbsDifference: number; tolerance: number } {
  if (!Array.isArray(base) || !Array.isArray(adapted) || base.length === 0 || base.length !== adapted.length
    || base.some((value) => !Number.isFinite(value)) || adapted.some((value) => !Number.isFinite(value))) {
    throw new TypeError("Probability outputs must be equally sized, non-empty arrays of finite values.");
  }
  if (!Number.isFinite(tolerance) || tolerance < 0 || tolerance > 1e-3) {
    throw new RangeError("Comparison tolerance must be between 0 and 1e-3.");
  }
  const maxAbsDifference = Math.max(...base.map((value, index) => Math.abs(value - adapted[index])));
  return { same: maxAbsDifference <= tolerance, maxAbsDifference, tolerance };
}
