export type PrecisionId = "fp32" | "fp16" | "bf16" | "int8" | "int4";

export const PRECISIONS: ReadonlyArray<{ id: PrecisionId; label: string; bits: number }>;
export const INFERENCE_EFFICIENCY_CONTENT_VERSION: string;

export interface EfficiencyConfig {
  hiddenSize: number;
  layers: number;
  queryHeads: number;
  kvHeads: number;
  batchSize: number;
  promptTokens: number;
  generatedTokens: number;
  vocabularySize: number;
  ffnMultiplier: number;
  tileSize: number;
}

export interface PrecisionEstimate {
  precision: PrecisionId;
  label: string;
  bits: number;
  kvCacheBytes: bigint;
  weightBytes: bigint;
  naiveAttentionScratchBytes: bigint;
}

export interface EfficiencyEstimate {
  config: EfficiencyConfig;
  headDimension: number;
  kvWidth: number;
  ffnWidth: number;
  cacheShape: [2, number, number, number, number, number];
  cacheElements: bigint;
  parameterCount: bigint;
  linearFlopsPerTokenPerLayer: bigint;
  prefillFlops: bigint;
  cachedDecodeFlops: bigint;
  cacheOnTotalFlops: bigint;
  uncachedTotalFlops: bigint;
  maxSequenceForCompute: number;
  naiveAttentionScratchElements: bigint;
  causalTileCount: bigint;
  precisions: PrecisionEstimate[];
}

export function validateEfficiencyConfig(config: EfficiencyConfig): EfficiencyConfig;
export function attentionMode(queryHeads: number, kvHeads: number): "MHA" | "GQA" | "MQA";
export function estimateEfficiency(config: EfficiencyConfig): EfficiencyEstimate;
export function serializeEfficiencyEstimate(estimate: EfficiencyEstimate): Record<string, unknown>;
export function estimateMemoryAtPrecision(estimate: EfficiencyEstimate, precisionId: PrecisionId): Omit<PrecisionEstimate, "precision"> & { precision: string };
export function formatByteEstimate(bytes: bigint): string;
export function formatInteger(value: bigint): string;
