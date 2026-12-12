/**
 * Tiny deterministic byte-level BPE teaching implementation.
 * IDs 0..255 are UTF-8 bytes; learned merges receive IDs from 256 upward.
 * Source offsets are JavaScript UTF-16 offsets, matching browser selection APIs.
 */

export const TOKENIZER_CORPUS =
  "A small language model reads text as tokens. Tokens are pieces of words, spaces, and punctuation. " +
  "Byte pair encoding starts with bytes, counts adjacent pairs, and merges the most frequent pair. " +
  "A token ID identifies one vocabulary entry; it does not represent a word meaning by itself. " +
  "Models add position information so the same token can be understood in a different order.";

export const MAX_INPUT_BYTES = 512;
export const MAX_MERGES = 32;

function compareIds(left, right) {
  return left[0] - right[0] || left[1] - right[1];
}

function utf8Symbols(text) {
  const encoder = new TextEncoder();
  const symbols = [];
  let byteOffset = 0;
  let utf16Offset = 0;
  for (const character of text) {
    const bytes = encoder.encode(character);
    for (const byte of bytes) {
      symbols.push({
        id: byte,
        bytes: [byte],
        byteStart: byteOffset,
        byteEnd: byteOffset + 1,
        start: utf16Offset,
        end: utf16Offset + character.length,
      });
      byteOffset += 1;
    }
    utf16Offset += character.length;
  }
  return symbols;
}

function countPairs(symbols) {
  const counts = new Map();
  for (let index = 0; index + 1 < symbols.length; index += 1) {
    const left = symbols[index].id;
    const right = symbols[index + 1].id;
    const key = `${left}:${right}`;
    counts.set(key, { left, right, count: (counts.get(key)?.count ?? 0) + 1 });
  }
  return [...counts.values()].sort(
    (a, b) => b.count - a.count || compareIds([a.left, a.right], [b.left, b.right]),
  );
}

function replacePair(symbols, left, right, mergedId, mergedBytes) {
  const output = [];
  for (let index = 0; index < symbols.length; index += 1) {
    const current = symbols[index];
    const next = symbols[index + 1];
    if (next && current.id === left && next.id === right) {
      output.push({
        id: mergedId,
        bytes: mergedBytes,
        byteStart: current.byteStart,
        byteEnd: next.byteEnd,
        start: current.start,
        end: next.end,
      });
      index += 1;
    } else {
      output.push(current);
    }
  }
  return output;
}

/** @typedef {{id:number,left:number,right:number,bytes:number[],count:number}} BpeMerge */
/** @typedef {{id:number,start:number,end:number,bytes:number[]}} BpeTraceToken */

/** @param {string} corpus @param {number} [requestedMerges] */
export function learnBpe(corpus, requestedMerges = MAX_MERGES) {
  const requested = Number.isFinite(requestedMerges) ? Math.floor(requestedMerges) : 0;
  const safeMerges = Math.max(0, Math.min(MAX_MERGES, requested));
  const byteLength = new TextEncoder().encode(corpus).length;
  if (byteLength > MAX_INPUT_BYTES * 4) throw new RangeError("Teaching corpus exceeds 2,048 UTF-8 bytes.");
  let symbols = utf8Symbols(corpus);
  const vocabBytes = new Map(Array.from({ length: 256 }, (_, id) => [id, [id]]));
  /** @type {BpeMerge[]} */
  const merges = [];
  const steps = [];
  for (let rank = 0; rank < safeMerges; rank += 1) {
    const pairCounts = countPairs(symbols);
    const pair = pairCounts[0];
    if (!pair || pair.count < 2) break;
    const mergedId = 256 + rank;
    const mergedBytes = [
      ...(vocabBytes.get(pair.left) ?? []),
      ...(vocabBytes.get(pair.right) ?? []),
    ];
    const merge = { id: mergedId, left: pair.left, right: pair.right, bytes: mergedBytes, count: pair.count };
    merges.push(merge);
    vocabBytes.set(mergedId, mergedBytes);
    const before = symbols.map(({ id, start, end, bytes }) => ({ id, start, end, bytes: [...bytes] }));
    symbols = replacePair(symbols, pair.left, pair.right, mergedId, mergedBytes);
    steps.push({
      rank: rank + 1,
      merge: { ...merge, bytes: [...merge.bytes] },
      topPairs: pairCounts.slice(0, 5).map(({ left, right, count }) => ({ left, right, count })),
      before,
      after: symbols.map(({ id, start, end, bytes }) => ({ id, start, end, bytes: [...bytes] })),
    });
  }
  return { merges, steps, vocabBytes, corpusBytes: byteLength };
}

/** @param {string} text @param {{merges:BpeMerge[],vocabBytes:Map<number,number[]>}} model */
export function tokenize(text, model, maxBytes = MAX_INPUT_BYTES) {
  const byteLength = new TextEncoder().encode(text).length;
  if (!Number.isInteger(maxBytes) || maxBytes < 0 || byteLength > maxBytes) throw new RangeError(`Input is ${byteLength} bytes; limit is ${maxBytes}.`);
  let symbols = utf8Symbols(text);
  for (const merge of model.merges) {
    symbols = replacePair(symbols, merge.left, merge.right, merge.id, merge.bytes);
  }
  return symbols.map((symbol) => ({
    ...symbol,
    byteText: new TextDecoder("utf-8", { fatal: false }).decode(Uint8Array.from(symbol.bytes)),
    isWholeUtf8: validUtf8(symbol.bytes),
  }));
}

function validUtf8(bytes) {
  try {
    new TextDecoder("utf-8", { fatal: true }).decode(Uint8Array.from(bytes));
    return true;
  } catch {
    return false;
  }
}

/** Build sparse radius-two token co-occurrence counts from the actual toy corpus. */
export function buildContextVectors(tokens, radius = 2) {
  const vectors = new Map();
  for (let index = 0; index < tokens.length; index += 1) {
    const center = tokens[index].id;
    if (!vectors.has(center)) vectors.set(center, new Map());
    const vector = vectors.get(center);
    for (let offset = -radius; offset <= radius; offset += 1) {
      if (offset === 0) continue;
      const other = tokens[index + offset];
      if (other) vector.set(other.id, (vector.get(other.id) ?? 0) + 1);
    }
  }
  return vectors;
}

export function cosineSimilarity(left, right) {
  let dot = 0;
  let leftNorm = 0;
  let rightNorm = 0;
  for (const value of left.values()) leftNorm += value * value;
  for (const value of right.values()) rightNorm += value * value;
  if (leftNorm === 0 || rightNorm === 0) return 0;
  for (const [key, value] of left) dot += value * (right.get(key) ?? 0);
  return dot / Math.sqrt(leftNorm * rightNorm);
}

/** Exact metrics for two sparse count vectors built from the local teaching corpus. */
export function compareContextVectors(left, right) {
  const dimensions = new Set([...left.keys(), ...right.keys()]);
  let dot = 0;
  let squaredDistance = 0;
  for (const id of dimensions) {
    const a = left.get(id) ?? 0;
    const b = right.get(id) ?? 0;
    dot += a * b;
    squaredDistance += (a - b) ** 2;
  }
  const leftNorm = Math.sqrt([...left.values()].reduce((sum, value) => sum + value ** 2, 0));
  const rightNorm = Math.sqrt([...right.values()].reduce((sum, value) => sum + value ** 2, 0));
  return {
    dot,
    leftNorm,
    rightNorm,
    cosine: cosineSimilarity(left, right),
    euclidean: Math.sqrt(squaredDistance),
  };
}

export function nearestContextTokens(vectors, selectedId, limit = 5) {
  const selected = vectors.get(selectedId);
  if (!selected) return [];
  return [...vectors.entries()]
    .filter(([id, vector]) => id !== selectedId && vector.size > 0)
    .map(([id, vector]) => ({ id, cosine: cosineSimilarity(selected, vector) }))
    .sort((a, b) => b.cosine - a.cosine || a.id - b.id)
    .slice(0, limit);
}

export function sinusoidalPosition(position, dimension = 8) {
  if (!Number.isInteger(position) || position < 0) throw new RangeError("Position must be a non-negative integer.");
  if (!Number.isInteger(dimension) || dimension < 2 || dimension % 2 !== 0) throw new RangeError("Dimension must be a positive even integer.");
  return Array.from({ length: dimension }, (_, index) => {
    const pairIndex = Math.floor(index / 2);
    const angle = position / Math.pow(10000, (2 * pairIndex) / dimension);
    return index % 2 === 0 ? Math.sin(angle) : Math.cos(angle);
  });
}

/** Apply the original pairwise rotary transform to an actual small input vector. */
export function rotateWithPosition(vector, position, base = 10000) {
  if (vector.length === 0 || vector.length % 2 !== 0) throw new RangeError("Rotary input requires a non-empty even dimension.");
  if (!Number.isInteger(position) || position < 0) throw new RangeError("Position must be a non-negative integer.");
  const output = [];
  for (let index = 0; index < vector.length / 2; index += 1) {
    const frequency = Math.pow(base, (-2 * index) / vector.length);
    const angle = position * frequency;
    const cosine = Math.cos(angle);
    const sine = Math.sin(angle);
    const real = vector[index * 2];
    const imaginary = vector[index * 2 + 1];
    output.push(real * cosine - imaginary * sine, real * sine + imaginary * cosine);
  }
  return output;
}

