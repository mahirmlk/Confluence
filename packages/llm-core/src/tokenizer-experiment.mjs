import {
  buildContextVectors,
  compareContextVectors,
  learnBpe,
  MAX_INPUT_BYTES,
  MAX_MERGES,
  nearestContextTokens,
  rotateWithPosition,
  sinusoidalPosition,
  tokenize,
} from "./tokenizer-core.mjs";

const BASE_VECTOR = [0.8, -0.2, 0.1, 0.9, -0.4, 0.6, 0.5, -0.7];
const FRAME_CHUNK_BYTES = 3_072;
export const TOKENIZER_EXPERIMENT_VERSION = "p3-llm01-01";

function compactFrame(tokens) {
  const bytes = new Uint8Array(tokens.length * 6);
  const view = new DataView(bytes.buffer);
  tokens.forEach((token, index) => {
    const offset = index * 6;
    view.setUint16(offset, token.id);
    view.setUint16(offset + 2, token.start);
    view.setUint16(offset + 4, token.end);
  });
  const chunks = [];
  for (let offset = 0; offset < bytes.length; offset += FRAME_CHUNK_BYTES) {
    chunks.push(btoa(String.fromCharCode(...bytes.subarray(offset, offset + FRAME_CHUNK_BYTES))));
  }
  return chunks;
}

function serializeToken(token) {
  return {
    id: token.id,
    bytes: token.bytes,
    byteStart: token.byteStart,
    byteEnd: token.byteEnd,
    start: token.start,
    end: token.end,
    byteText: token.byteText,
    isWholeUtf8: token.isWholeUtf8,
  };
}

/** Reproduce the exact bounded tokenizer worker result from its public request fields. */
export function runTokenizerExperiment(config) {
  if (typeof config !== "object" || config === null || Array.isArray(config)
    || Object.getPrototypeOf(config) !== Object.prototype
    || Object.keys(config).length !== 5
    || !["corpus", "input", "mergeCount", "position", "selectedTokenId"].every((key) => Object.hasOwn(config, key))) {
    throw new TypeError("Tokenizer configuration must contain exactly corpus, input, mergeCount, position and selectedTokenId.");
  }
  if (typeof config.corpus !== "string" || typeof config.input !== "string") throw new TypeError("Tokenizer corpus and input must be text.");
  const corpusBytes = new TextEncoder().encode(config.corpus).length;
  const inputBytes = new TextEncoder().encode(config.input).length;
  if (corpusBytes > MAX_INPUT_BYTES * 4 || inputBytes > MAX_INPUT_BYTES
    || !Number.isInteger(config.mergeCount) || config.mergeCount < 0 || config.mergeCount > MAX_MERGES
    || !Number.isInteger(config.position) || config.position < 0 || config.position > 24
    || (config.selectedTokenId !== null && (!Number.isInteger(config.selectedTokenId) || config.selectedTokenId < 0 || config.selectedTokenId > 287))) {
    throw new RangeError("Tokenizer configuration is outside its bounded corpus, input, merge, position or token-ID limits.");
  }

  const model = learnBpe(config.corpus, config.mergeCount);
  const tokens = tokenize(config.input, model);
  const corpusTokens = tokenize(config.corpus, model, MAX_INPUT_BYTES * 4);
  const initialTokens = tokenize(config.corpus, learnBpe(config.corpus, 0), MAX_INPUT_BYTES * 4);
  const selectedTokenId = config.selectedTokenId !== null && tokens.some((token) => token.id === config.selectedTokenId)
    ? config.selectedTokenId : tokens[0]?.id ?? null;
  const vectors = buildContextVectors(corpusTokens, 2);
  const selectedVector = selectedTokenId === null ? null : vectors.get(selectedTokenId) ?? null;
  const contextNeighbors = selectedVector
    ? nearestContextTokens(vectors, selectedTokenId, 5).map((neighbor) => {
      const metrics = compareContextVectors(selectedVector, vectors.get(neighbor.id));
      return { ...neighbor, dot: metrics.dot, euclidean: metrics.euclidean, leftNorm: metrics.leftNorm, rightNorm: metrics.rightNorm };
    })
    : [];

  return {
    model: {
      merges: model.merges,
      corpusBytes: model.corpusBytes,
      stepCount: model.steps.length,
    },
    tokens: tokens.map(serializeToken),
    initialTokens: initialTokens.slice(0, 96).map(serializeToken),
    initialTokenCount: initialTokens.length,
    steps: model.steps.map((step) => ({
      rank: step.rank,
      topPairs: step.topPairs,
      beforeCompact: compactFrame(step.before),
      afterCompact: compactFrame(step.after),
    })),
    selectedTokenId,
    hasSelectedContext: selectedVector !== null,
    contextNeighbors,
    position: {
      sinusoidal: sinusoidalPosition(config.position, 8),
      baseVector: BASE_VECTOR,
      rotary: rotateWithPosition(BASE_VECTOR, config.position),
    },
    inputBytes,
    inputHasFewerTokensThanBytes: tokens.length < inputBytes,
  };
}
