export const PRECISIONS = [
  { id: "fp32", label: "FP32", bits: 32 },
  { id: "fp16", label: "FP16", bits: 16 },
  { id: "bf16", label: "BF16", bits: 16 },
  { id: "int8", label: "INT8", bits: 8 },
  { id: "int4", label: "INT4", bits: 4 },
];

const LIMITS = {
  hiddenSize: [32, 4096],
  layers: [1, 96],
  queryHeads: [1, 64],
  batchSize: [1, 16],
  promptTokens: [1, 8192],
  generatedTokens: [1, 512],
  vocabularySize: [16, 200_000],
  ffnMultiplier: [2, 8],
  tileSize: [8, 256],
};
const CONFIG_KEYS = [
  "hiddenSize", "layers", "queryHeads", "kvHeads", "batchSize", "promptTokens",
  "generatedTokens", "vocabularySize", "ffnMultiplier", "tileSize",
];

export const INFERENCE_EFFICIENCY_CONTENT_VERSION = "p3-llm04-01";

function boundedInteger(name, value) {
  const [minimum, maximum] = LIMITS[name];
  if (!Number.isInteger(value) || value < minimum || value > maximum) {
    throw new RangeError(`${name} must be an integer from ${minimum} to ${maximum}.`);
  }
}

export function validateEfficiencyConfig(config) {
  if (!config || typeof config !== "object" || Array.isArray(config)
    || Object.getPrototypeOf(config) !== Object.prototype
    || Object.keys(config).length !== CONFIG_KEYS.length
    || CONFIG_KEYS.some((key) => !Object.hasOwn(config, key))) {
    throw new TypeError("A complete plain model configuration is required.");
  }
  for (const key of Object.keys(LIMITS)) boundedInteger(key, config[key]);
  if (!Number.isInteger(config.kvHeads) || config.kvHeads < 1 || config.kvHeads > config.queryHeads) {
    throw new RangeError("kvHeads must be an integer from 1 to queryHeads.");
  }
  if (config.hiddenSize % config.queryHeads !== 0) {
    throw new RangeError("hiddenSize must be divisible by queryHeads.");
  }
  if (config.queryHeads % config.kvHeads !== 0) {
    throw new RangeError("queryHeads must be divisible by kvHeads for this grouped-query model.");
  }
  if (config.promptTokens + config.generatedTokens > 8192) {
    throw new RangeError("Prompt plus reserved generation must not exceed 8,192 tokens.");
  }
  return config;
}

function bytesFor(elements, bits) {
  return (elements * BigInt(bits) + BigInt(7)) / BigInt(8);
}

function precisionById(id) {
  const precision = PRECISIONS.find((candidate) => candidate.id === id);
  if (!precision) throw new RangeError("Unsupported precision.");
  return precision;
}

export function attentionMode(queryHeads, kvHeads) {
  if (!Number.isInteger(queryHeads) || !Number.isInteger(kvHeads) || queryHeads < 1 || kvHeads < 1 || queryHeads % kvHeads !== 0) {
    throw new RangeError("Attention heads must use a positive integer grouping ratio.");
  }
  if (queryHeads === kvHeads) return "MHA";
  return kvHeads === 1 ? "MQA" : "GQA";
}

export function estimateEfficiency(configInput) {
  const config = validateEfficiencyConfig(configInput);
  const d = BigInt(config.hiddenSize);
  const layers = BigInt(config.layers);
  const batch = BigInt(config.batchSize);
  const qHeads = BigInt(config.queryHeads);
  const kvHeads = BigInt(config.kvHeads);
  const headDimension = config.hiddenSize / config.queryHeads;
  const kvWidthNumber = config.kvHeads * headDimension;
  const ffnWidthNumber = config.hiddenSize * config.ffnMultiplier;
  const kvWidth = BigInt(kvWidthNumber);
  const ffnWidth = BigInt(ffnWidthNumber);
  const prompt = BigInt(config.promptTokens);
  const generated = BigInt(config.generatedTokens);
  const maxSequenceForCompute = config.promptTokens + config.generatedTokens - 1;
  const maxSequence = BigInt(maxSequenceForCompute);

  // Simplified decoder-only architecture: Q/K/V/O and two FFN matrices per layer,
  // bias-free projections, tied input/output embedding table, and no norm parameters.
  const parametersPerLayer = BigInt(2) * d * d + BigInt(2) * d * kvWidth + BigInt(2) * d * ffnWidth;
  const parameterCount = BigInt(config.vocabularySize) * d + layers * parametersPerLayer;

  // Count a multiply-add as 2 FLOPs. This excludes softmax, normalization,
  // sampling, embedding lookup, logits projection, and runtime/kernel overhead.
  const linearFlopsPerTokenPerLayer = BigInt(4) * d * d + BigInt(4) * d * kvWidth + BigInt(4) * d * ffnWidth;
  const attentionFlopsAtLength = (length) => BigInt(4) * d * length * length;
  const prefillFlops = layers * batch * (
    prompt * linearFlopsPerTokenPerLayer + attentionFlopsAtLength(prompt)
  );

  // Prefill yields the first token. For each later output, cached decode feeds
  // one newly generated token against the accumulated K/V prefix.
  let cachedDecodePerLayer = BigInt(0);
  for (let offset = BigInt(0); offset < generated - BigInt(1); offset += BigInt(1)) {
    const contextLength = prompt + offset;
    cachedDecodePerLayer += linearFlopsPerTokenPerLayer + BigInt(4) * d * contextLength;
  }
  const cachedDecodeFlops = layers * batch * cachedDecodePerLayer;

  // Without a cache, recompute the complete causal prefix for every output token.
  let uncachedPerLayer = BigInt(0);
  for (let offset = BigInt(0); offset < generated; offset += BigInt(1)) {
    const contextLength = prompt + offset;
    uncachedPerLayer += contextLength * linearFlopsPerTokenPerLayer + attentionFlopsAtLength(contextLength);
  }
  const uncachedTotalFlops = layers * batch * uncachedPerLayer;

  const cacheElements = BigInt(2) * layers * batch * kvHeads * BigInt(config.promptTokens + config.generatedTokens) * BigInt(headDimension);
  const naiveAttentionScratchElements = batch * qHeads * maxSequence * maxSequence;
  const blocks = BigInt(Math.ceil(maxSequenceForCompute / config.tileSize));
  const causalTileCount = blocks * (blocks + BigInt(1)) / BigInt(2);

  const precisions = PRECISIONS.map(({ id, label, bits }) => ({
    precision: id,
    label,
    bits,
    kvCacheBytes: bytesFor(cacheElements, bits),
    weightBytes: bytesFor(parameterCount, bits),
    naiveAttentionScratchBytes: bytesFor(naiveAttentionScratchElements, bits),
  }));

  return {
    config,
    headDimension,
    kvWidth: kvWidthNumber,
    ffnWidth: ffnWidthNumber,
    cacheShape: [2, config.layers, config.batchSize, config.kvHeads, config.promptTokens + config.generatedTokens, headDimension],
    cacheElements,
    parameterCount,
    linearFlopsPerTokenPerLayer,
    prefillFlops,
    cachedDecodeFlops,
    cacheOnTotalFlops: prefillFlops + cachedDecodeFlops,
    uncachedTotalFlops,
    maxSequenceForCompute,
    naiveAttentionScratchElements,
    causalTileCount,
    precisions,
  };
}

/** Convert exact integer estimates into portable decimal strings for JSON artifacts. */
export function serializeEfficiencyEstimate(estimate) {
  const convert = (value) => {
    if (typeof value === "bigint") return value.toString(10);
    if (Array.isArray(value)) return value.map(convert);
    if (value && typeof value === "object") return Object.fromEntries(Object.entries(value).map(([key, item]) => [key, convert(item)]));
    return value;
  };
  return convert(estimate);
}

export function estimateMemoryAtPrecision(estimate, precisionId) {
  const precision = precisionById(precisionId);
  return {
    precision: precision.label,
    bits: precision.bits,
    kvCacheBytes: bytesFor(estimate.cacheElements, precision.bits),
    weightBytes: bytesFor(estimate.parameterCount, precision.bits),
    naiveAttentionScratchBytes: bytesFor(estimate.naiveAttentionScratchElements, precision.bits),
  };
}

export function formatByteEstimate(bytes) {
  if (bytes < BigInt(0)) throw new RangeError("Byte estimates cannot be negative.");
  const units = ["B", "KiB", "MiB", "GiB", "TiB", "PiB"];
  let value = Number(bytes);
  let unit = 0;
  while (value >= 1024 && unit < units.length - 1) {
    value /= 1024;
    unit += 1;
  }
  const fractionDigits = unit === 0 ? 0 : value >= 100 ? 0 : value >= 10 ? 1 : 2;
  return `${value.toLocaleString(undefined, { maximumFractionDigits: fractionDigits })} ${units[unit]}`;
}

export function formatInteger(value) {
  return value.toLocaleString("en-US");
}
