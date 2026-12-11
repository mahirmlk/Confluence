/**
 * Vision Transformer mechanics on synthetic 16×16 shapes: patchify →
 * seeded random linear patch embedding → positional embeddings →
 * single-head bidirectional self-attention (plus optional CLS token).
 *
 * Honesty boundary: projections and positions are seeded random-init
 * tensors (deterministic per seed), NOT a trained ViT. The point is the
 * mechanism — tokenization, embedding geometry, attention mixing —
 * measured exactly on this fixture. Attention weights here describe this
 * random projection's mixing, not learned image understanding.
 */

export const VIT_LIMITS = Object.freeze({
  imageSize: 16,
  patchSizes: Object.freeze([2, 4, 8, 16]),
  dModelRange: Object.freeze([4, 64]),
});

function mulberry32(seed) {
  let state = seed >>> 0;
  return () => {
    state = (state + 0x6d2b79f5) >>> 0;
    let z = state;
    z = Math.imul(z ^ (z >>> 15), z | 1);
    z ^= z + Math.imul(z ^ (z >>> 7), z | 61);
    return ((z ^ (z >>> 14)) >>> 0) / 4294967296;
  };
}

/** Seeded synthetic 16×16 shape image (same family as the CNN/segmentation fixtures). */
export function makeTinyShapeImage(label, seed = 42) {
  if (!Number.isInteger(label) || label < 0 || label > 2) throw new RangeError("Shape label must be 0, 1, or 2.");
  if (!Number.isInteger(seed) || seed < 0 || seed > 0xffffffff) throw new RangeError("Seed must be a 32-bit unsigned integer.");
  const random = mulberry32(seed + label * 7919);
  const size = VIT_LIMITS.imageSize;
  const pixels = new Array(size * size).fill(0);
  const x0 = 2 + Math.floor(random() * 4);
  const y0 = 2 + Math.floor(random() * 4);
  const len = 6 + Math.floor(random() * 5);
  const th = 2 + Math.floor(random() * 2);
  const paint = (r, c) => {
    if (r >= 0 && r < size && c >= 0 && c < size) pixels[r * size + c] = 1;
  };
  if (label === 0) {
    for (let r = y0; r < y0 + th; r += 1) for (let c = x0; c < x0 + len; c += 1) paint(r, c);
  } else if (label === 1) {
    for (let c = x0; c < x0 + th; c += 1) for (let r = y0; r < y0 + len; r += 1) paint(r, c);
  } else {
    for (let r = y0; r < y0 + th; r += 1) for (let c = x0; c < x0 + len; c += 1) paint(r, c);
    const mid = x0 + Math.floor(len / 2);
    for (let c = mid; c < mid + th; c += 1) for (let r = y0 - 2; r < y0 + len + 1; r += 1) paint(r, c);
  }
  return pixels.map((v) => Math.max(0, Math.min(1, v + (random() - 0.5) * 0.2)));
}

/** Split a flat 16×16 image into row-major patches of patchSize×patchSize. */
export function patchify(pixels, patchSize) {
  const size = VIT_LIMITS.imageSize;
  if (!Array.isArray(pixels) || pixels.length !== size * size || !pixels.every(Number.isFinite)) {
    throw new RangeError(`Patchify needs ${size * size} finite pixels.`);
  }
  if (!VIT_LIMITS.patchSizes.includes(patchSize)) {
    throw new RangeError(`Patch size must be one of: ${VIT_LIMITS.patchSizes.join(", ")}.`);
  }
  const grid = size / patchSize;
  const patches = [];
  for (let gy = 0; gy < grid; gy += 1) {
    for (let gx = 0; gx < grid; gx += 1) {
      const vector = [];
      for (let r = 0; r < patchSize; r += 1) {
        for (let c = 0; c < patchSize; c += 1) {
          vector.push(pixels[(gy * patchSize + r) * size + (gx * patchSize + c)]);
        }
      }
      patches.push({ index: patches.length, gridX: gx, gridY: gy, vector });
    }
  }
  return patches;
}

function seededMatrix(rows, cols, scale, random) {
  return Array.from({ length: rows }, () =>
    Array.from({ length: cols }, () => (random() * 2 - 1) * scale));
}

function applyMatrix(vector, matrix) {
  return matrix[0].map((_, col) => vector.reduce((sum, v, row) => sum + v * matrix[row][col], 0));
}

function softmaxRow(row) {
  const max = Math.max(...row);
  const exps = row.map((v) => Math.exp(v - max));
  const total = exps.reduce((s, v) => s + v, 0);
  return total === 0 ? row.map(() => 1 / row.length) : exps.map((v) => v / total);
}

function cosineSimilarity(a, b) {
  const dot = a.reduce((s, v, i) => s + v * b[i], 0);
  const na = Math.sqrt(a.reduce((s, v) => s + v * v, 0));
  const nb = Math.sqrt(b.reduce((s, v) => s + v * v, 0));
  return na === 0 || nb === 0 ? 0 : dot / (na * nb);
}

/**
 * Full patch-embedding + one attention block pass (no training).
 * Returns tokens before attention (with positions), attention weights,
 * mixed tokens after attention, and before/after token-cosine summaries.
 */
export function runViTPatchPass(pixels, { patchSize = 4, dModel = 16, useCls = false, seed = 42 } = {}) {
  const size = VIT_LIMITS.imageSize;
  if (!Number.isInteger(dModel) || dModel < VIT_LIMITS.dModelRange[0] || dModel > VIT_LIMITS.dModelRange[1]) {
    throw new RangeError(`Model dimension must be an integer between ${VIT_LIMITS.dModelRange[0]} and ${VIT_LIMITS.dModelRange[1]}.`);
  }
  if (!Number.isInteger(seed) || seed < 0 || seed > 0xffffffff) throw new RangeError("Seed must be a 32-bit unsigned integer.");
  const patches = patchify(pixels, patchSize);
  const random = mulberry32(seed);
  const patchDim = patchSize * patchSize;
  const embedScale = Math.sqrt(1 / patchDim);
  const embedMatrix = seededMatrix(patchDim, dModel, embedScale, random);
  const tokenCount = patches.length + (useCls ? 1 : 0);
  const positionMatrix = seededMatrix(tokenCount, dModel, 0.5, random);

  const tokens = [];
  if (useCls) {
    // CLS token: seeded vector (its "learned" role is only representative here).
    const clsVector = Array.from({ length: dModel }, () => (random() * 2 - 1) * 0.5);
    tokens.push(clsVector.map((v, j) => v + positionMatrix[0][j]));
  }
  patches.forEach((patch, i) => {
    const embedded = applyMatrix(patch.vector, embedMatrix);
    const positionIndex = useCls ? i + 1 : i;
    tokens.push(embedded.map((v, j) => v + positionMatrix[positionIndex][j]));
  });

  // Sharper than Xavier: at unit scale random scores are near-constant and
  // attention degenerates to uniform averaging; a larger init scale keeps
  // per-token routing differences inspectable on this untrained fixture.
  const qScale = 6 * Math.sqrt(1 / dModel);
  const wQ = seededMatrix(dModel, dModel, qScale, random);
  const wK = seededMatrix(dModel, dModel, qScale, random);
  const wV = seededMatrix(dModel, dModel, qScale, random);
  const queries = tokens.map((t) => applyMatrix(t, wQ));
  const keys = tokens.map((t) => applyMatrix(t, wK));
  const values = tokens.map((t) => applyMatrix(t, wV));
  const weights = queries.map((q) =>
    softmaxRow(keys.map((k) => q.reduce((s, v, j) => s + v * k[j], 0) / Math.sqrt(dModel))));
  const mixed = weights.map((row) =>
    Array.from({ length: dModel }, (_, j) => row.reduce((s, w, source) => s + w * values[source][j], 0)));

  const meanTokenCosine = (matrix) => {
    let sum = 0;
    let count = 0;
    for (let i = 0; i < matrix.length; i += 1) {
      for (let j = i + 1; j < matrix.length; j += 1) {
        sum += cosineSimilarity(matrix[i], matrix[j]);
        count += 1;
      }
    }
    return count ? sum / count : 0;
  };

  return {
    patchSize,
    gridSize: size / patchSize,
    dModel,
    useCls,
    tokenCount,
    patchCount: patches.length,
    patches: patches.map((p) => ({ index: p.index, gridX: p.gridX, gridY: p.gridY, meanIntensity: p.vector.reduce((s, v) => s + v, 0) / p.vector.length })),
    tokensBefore: tokens,
    attentionWeights: weights,
    tokensAfter: mixed,
    meanTokenCosineBefore: meanTokenCosine(tokens),
    meanTokenCosineAfter: meanTokenCosine(mixed),
  };
}
