/**
 * Accounting model for the FlashAttention paper page.
 *
 * Standard attention materializes the N×N score matrix S = QKᵀ and the
 * softmax output P in HBM. FlashAttention tiles the computation over
 * SRAM-resident blocks with an online softmax, never materializing S or P.
 * The counts below follow the paper's order-of-magnitude model (standard
 * attention Θ(N²d) HBM accesses vs FlashAttention Θ(N²d²/M) for SRAM size
 * M) and exact buffer-size arithmetic for the materialized matrices.
 * They are estimates from formulas, not measurements on any hardware.
 */

function assertPositiveInt(value: number, name: string, max: number): void {
  if (!Number.isInteger(value) || value < 1 || value > max) {
    throw new Error(`${name} must be an integer between 1 and ${max}.`);
  }
}

/** Multiply-accumulates for QKᵀ and P·V together: 2·N²·d. */
export function attentionMacs(sequenceLength: number, headDim: number): number {
  assertPositiveInt(sequenceLength, "Sequence length", 1_000_000);
  assertPositiveInt(headDim, "Head dim", 8192);
  return 2 * sequenceLength * sequenceLength * headDim;
}

/** Bytes for the two materialized N×N matrices (S and P). */
export function materializedBytes(sequenceLength: number, bytesPerElement = 2): number {
  assertPositiveInt(sequenceLength, "Sequence length", 1_000_000);
  if (!Number.isInteger(bytesPerElement) || bytesPerElement < 1 || bytesPerElement > 8) {
    throw new Error("Bytes per element must be an integer between 1 and 8.");
  }
  return 2 * sequenceLength * sequenceLength * bytesPerElement;
}

/**
 * Schematic SRAM working set for one FlashAttention tile pass:
 * Q block (Br×d), O block (Br×d), K and V blocks (Bc×d each), and the
 * S/P tile (Br×Bc). A labeled accounting model, not a kernel's real usage.
 */
export function tileWorkingBytes(blockRows: number, blockCols: number, headDim: number, bytesPerElement = 2): number {
  assertPositiveInt(blockRows, "Block rows", 4096);
  assertPositiveInt(blockCols, "Block cols", 4096);
  assertPositiveInt(headDim, "Head dim", 8192);
  if (!Number.isInteger(bytesPerElement) || bytesPerElement < 1 || bytesPerElement > 8) {
    throw new Error("Bytes per element must be an integer between 1 and 8.");
  }
  const elements = 2 * blockRows * headDim + 2 * blockCols * headDim + blockRows * blockCols;
  return elements * bytesPerElement;
}

export interface HbmAccessModel {
  standard: number;
  flash: number;
  ratio: number;
}

/**
 * Paper's asymptotic HBM-access model in units of elements:
 * standard Θ(N²d), FlashAttention Θ(N²d²/M) for SRAM capacity M elements.
 * The ratio is exactly M/d by construction of the model.
 */
export function hbmAccessModel(sequenceLength: number, headDim: number, sramElements: number): HbmAccessModel {
  assertPositiveInt(sequenceLength, "Sequence length", 1_000_000);
  assertPositiveInt(headDim, "Head dim", 8192);
  assertPositiveInt(sramElements, "SRAM elements", 16_777_216);
  const standard = sequenceLength * sequenceLength * headDim;
  const flash = (sequenceLength * sequenceLength * headDim * headDim) / sramElements;
  return { standard, flash, ratio: standard / flash };
}

/** Online-softmax merge of two partial maxima/sums (the FlashAttention rescaling step). */
export function mergeSoftmaxBlocks(maxA: number, sumA: number, maxB: number, sumB: number): { max: number; sum: number } {
  for (const [name, value] of [["maxA", maxA], ["sumA", sumA], ["maxB", maxB], ["sumB", sumB]] as const) {
    if (!Number.isFinite(value) || (name.startsWith("sum") && value < 0)) {
      throw new Error(`${name} must be finite${name.startsWith("sum") ? " and non-negative" : ""}.`);
    }
  }
  const max = Math.max(maxA, maxB);
  const sum = sumA * Math.exp(maxA - max) + sumB * Math.exp(maxB - max);
  return { max, sum };
}
