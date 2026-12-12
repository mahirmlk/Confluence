import { makeTinyShapeImage } from "./vit-core.mjs";

/**
 * Multimodal retrieval by authored feature alignment.
 *
 * Images embed via deterministic pixel statistics (row/column energy
 * profiles, coverage, centroid centrality, symmetry); text embeds via
 * keyword rules onto the SAME six dimensions. Retrieval is exact cosine
 * search over a seeded 30-image gallery. This is a transparent teaching
 * alignment — explicitly NOT a trained dual encoder (no CLIP-style
 * contrastive learning, no pretrained weights): the shared space works
 * exactly where, and only where, the authored rules describe the query.
 */

export const MULTIMODAL_FEATURES = Object.freeze([
  "horizontal-energy",
  "vertical-energy",
  "cross-energy",
  "coverage",
  "centrality",
  "symmetry",
]);

export const MULTIMODAL_LIMITS = Object.freeze({
  maxQueryChars: 120,
  maxK: 30,
});

const IMAGE_SIZE = 16;

/** Deterministic image embedding from pixel statistics (6 dims, each in [0,1]-ish range). */
export function imageFeatures(pixels) {
  if (!Array.isArray(pixels) || pixels.length !== IMAGE_SIZE * IMAGE_SIZE || !pixels.every(Number.isFinite)) {
    throw new RangeError(`Image embedding needs ${IMAGE_SIZE * IMAGE_SIZE} finite pixels.`);
  }
  const rowMean = Array(IMAGE_SIZE).fill(0);
  const colMean = Array(IMAGE_SIZE).fill(0);
  let coverageSum = 0;
  let sx = 0;
  let sy = 0;
  pixels.forEach((value, k) => {
    const r = Math.floor(k / IMAGE_SIZE);
    const c = k % IMAGE_SIZE;
    rowMean[r] += value / IMAGE_SIZE;
    colMean[c] += value / IMAGE_SIZE;
    coverageSum += value;
    sx += c * value;
    sy += r * value;
  });
  const coverage = coverageSum / (IMAGE_SIZE * IMAGE_SIZE);
  const total = coverageSum || 1e-12;
  const cx = sx / total;
  const cy = sy / total;
  const horizontal = Math.max(...rowMean);
  const vertical = Math.max(...colMean);
  const centrality = 1 - Math.min(1, Math.hypot(cx - 7.5, cy - 7.5) / 8);
  let symmetryError = 0;
  for (let r = 0; r < IMAGE_SIZE; r += 1) {
    for (let c = 0; c < IMAGE_SIZE; c += 1) {
      const p = pixels[r * IMAGE_SIZE + c];
      symmetryError += Math.abs(p - pixels[r * IMAGE_SIZE + (IMAGE_SIZE - 1 - c)]);
      symmetryError += Math.abs(p - pixels[(IMAGE_SIZE - 1 - r) * IMAGE_SIZE + c]);
    }
  }
  const symmetry = 1 - symmetryError / (2 * IMAGE_SIZE * IMAGE_SIZE);
  return [horizontal, vertical, Math.min(horizontal, vertical), Math.min(1, coverage * 2), centrality, symmetry];
}

/** Keyword-rule text embedding into the same feature space. */
export function textFeatures(query) {
  if (typeof query !== "string" || query.trim().length === 0) {
    throw new RangeError("Query text must be a non-empty string.");
  }
  if (query.length > MULTIMODAL_LIMITS.maxQueryChars) {
    throw new RangeError(`Query is limited to ${MULTIMODAL_LIMITS.maxQueryChars} characters.`);
  }
  const text = query.toLowerCase();
  const features = [0, 0, 0, 0.3, 0.3, 0.5];
  if (text.includes("horizontal") || text.includes("wide")) features[0] = 1;
  if (text.includes("vertical") || text.includes("tall")) features[1] = 1;
  if (text.includes("plus") || text.includes("cross")) {
    features[2] = 1;
    features[0] = Math.max(features[0], 0.7);
    features[1] = Math.max(features[1], 0.7);
  }
  if (text.includes("center") || text.includes("centre")) features[4] = 1;
  if (text.includes("dense") || text.includes("large") || text.includes("thick")) features[3] = 0.8;
  if (text.includes("sparse") || text.includes("thin")) features[3] = 0.15;
  return features;
}

function cosineSimilarity(a, b) {
  const dot = a.reduce((sum, v, i) => sum + v * b[i], 0);
  const na = Math.sqrt(a.reduce((s, v) => s + v * v, 0));
  const nb = Math.sqrt(b.reduce((s, v) => s + v * v, 0));
  return na === 0 || nb === 0 ? 0 : dot / (na * nb);
}

/** Seeded 30-image gallery (10 per shape class) with precomputed embeddings. */
export function makeMultimodalGallery(seed = 100) {
  const gallery = [];
  for (let cls = 0; cls < 3; cls += 1) {
    for (let s = 0; s < 10; s += 1) {
      const pixels = makeTinyShapeImage(cls, seed + s * 17 + cls * 131);
      gallery.push({
        id: `g-${cls}-${s}`,
        label: cls,
        pixels,
        embedding: imageFeatures(pixels),
      });
    }
  }
  return gallery;
}

/** Exact cosine retrieval of gallery images by text query. */
export function retrieveByText(gallery, query, k = 5) {
  if (!Array.isArray(gallery) || gallery.length === 0) throw new RangeError("Gallery must be a non-empty array.");
  if (!Number.isInteger(k) || k < 1 || k > MULTIMODAL_LIMITS.maxK || k > gallery.length) {
    throw new RangeError(`k must be an integer from 1 to ${Math.min(MULTIMODAL_LIMITS.maxK, gallery.length)}.`);
  }
  const queryEmbedding = textFeatures(query);
  const rows = gallery.map((item) => ({
    id: item.id,
    label: item.label,
    score: cosineSimilarity(queryEmbedding, item.embedding),
  }));
  rows.sort((a, b) => b.score - a.score || a.id.localeCompare(b.id));
  return { query, queryEmbedding, results: rows.slice(0, k) };
}

/** Precision@k and recall against the same-class gallery subset. */
export function evaluateTextQuery(gallery, query, expectedLabel, k = 3) {
  if (!Number.isInteger(expectedLabel) || expectedLabel < 0 || expectedLabel > 2) {
    throw new RangeError("Expected label must be 0, 1, or 2.");
  }
  const { results } = retrieveByText(gallery, query, k);
  const relevantTotal = gallery.filter((item) => item.label === expectedLabel).length;
  const hits = results.filter((row) => row.label === expectedLabel).length;
  return {
    query,
    expectedLabel,
    k,
    precisionAtK: hits / k,
    recallAtK: relevantTotal ? hits / relevantTotal : 0,
    hits,
    relevantTotal,
  };
}
