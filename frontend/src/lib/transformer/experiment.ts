import {
  getTinyTransformerMlpInputWeights,
  MAX_PROMPT_CHARS,
  runTinyTransformer,
  runTinyTransformerWithMlpInputWeights,
  type TinyTransformerResult,
} from "./tiny-transformer.ts";
import {
  compareProbabilities,
  computeLoraUpdate,
  LORA_MAX_FACTOR_ABS_VALUE,
  LORA_MAX_RANK,
  type LoraFactors,
  type LoraUpdate,
} from "./lora-adapter.ts";

export const TRANSFORMER_EXPERIMENT_CONTENT_VERSION = "p3-llm02-01";

export type TransformerExperimentConfig = { prompt: string; factors: LoraFactors };
export type TransformerExperimentResult = {
  base: TinyTransformerResult;
  adapted: TinyTransformerResult;
  update: LoraUpdate;
  comparison: ReturnType<typeof compareProbabilities>;
};

function isPlainRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null && !Array.isArray(value) && Object.getPrototypeOf(value) === Object.prototype;
}

function isDenseArray(value: unknown, length: number): value is unknown[] {
  return Array.isArray(value) && value.length === length && Object.getPrototypeOf(value) === Array.prototype
    && Object.keys(value).length === length && Object.keys(value).every((key, index) => key === String(index));
}

function validateConfig(config: unknown): asserts config is TransformerExperimentConfig {
  if (!isPlainRecord(config) || Object.keys(config).length !== 2
    || !["prompt", "factors"].every((key) => Object.hasOwn(config, key))
    || typeof config.prompt !== "string" || config.prompt.trim().length === 0
    || config.prompt.length > MAX_PROMPT_CHARS
    || (config.prompt.trim().match(/\S+/gu)?.reduce((count, word) => count + (word.length > 1 && word.endsWith(".") ? 2 : 1), 1) ?? 1) > 8
    || !isPlainRecord(config.factors) || Object.keys(config.factors).length !== 3
    || !["A", "B", "alpha"].every((key) => Object.hasOwn(config.factors as Record<string, unknown>, key))) {
    throw new RangeError("Transformer configuration is outside the bounded prompt and adapter schema.");
  }
  const factors = config.factors as unknown as Record<string, unknown>;
  if (!isDenseArray(factors.B, Array.isArray(factors.B) ? factors.B.length : -1)
    || factors.B.length < 1 || factors.B.length > LORA_MAX_RANK
    || !isDenseArray(factors.A, 4)
    || typeof factors.alpha !== "number" || !Number.isFinite(factors.alpha) || factors.alpha < 0 || factors.alpha > 8) {
    throw new RangeError("Transformer adapter rank or scale is outside the supported bounds.");
  }
  const rank = factors.B.length;
  if (!factors.A.every((row) => isDenseArray(row, rank)
      && row.every((item) => typeof item === "number" && Number.isFinite(item) && Math.abs(item) <= LORA_MAX_FACTOR_ABS_VALUE))
    || !factors.B.every((row) => isDenseArray(row, 4)
      && row.every((item) => typeof item === "number" && Number.isFinite(item) && Math.abs(item) <= LORA_MAX_FACTOR_ABS_VALUE))) {
    throw new RangeError("Transformer adapter factors must be bounded finite 4×rank and rank×4 matrices.");
  }
}

/** Recompute the exact bounded base and LoRA-adapted forward passes from public controls. */
export function runTransformerExperiment(config: unknown): TransformerExperimentResult {
  validateConfig(config);
  const base = runTinyTransformer(config.prompt);
  const update = computeLoraUpdate(getTinyTransformerMlpInputWeights(), config.factors);
  const adapted = runTinyTransformerWithMlpInputWeights(config.prompt, update.effectiveWeights);
  const comparison = compareProbabilities(base.probabilities, adapted.probabilities);
  return { base, adapted, update, comparison };
}
