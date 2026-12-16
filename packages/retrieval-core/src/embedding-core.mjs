import { searchBM25, tokenize } from "./core.mjs";

/**
 * Deterministic hashing embeddings + hybrid BM25/dense fusion.
 *
 * Each token is hashed (FNV-1a) to a signed bucket in a fixed-width vector,
 * counts are accumulated and L2-normalized. This is a *teaching surrogate*
 * for dense retrieval mechanics (cosine ranking, RRF fusion), NOT a neural
 * embedding model: it has no semantic knowledge beyond token identity, so
 * paraphrases sharing no tokens will not match. Real model embeddings remain
 * future work behind the same interfaces.
 */

export const EMBEDDING_LIMITS = Object.freeze({
  dimensions: 64,
  maxTopK: 10,
  rrfConstant: 60,
});

function fnv1a(text) {
  let hash = 0x811c9dc5;
  for (let index = 0; index < text.length; index += 1) {
    hash ^= text.charCodeAt(index);
    hash = Math.imul(hash, 0x01000193) >>> 0;
  }
  return hash >>> 0;
}

export function embedText(text, dimensions = EMBEDDING_LIMITS.dimensions) {
  if (!Number.isInteger(dimensions) || dimensions < 8 || dimensions > 512) {
    throw new RangeError("Embedding dimensions must be an integer from 8 to 512.");
  }
  const vector = new Array(dimensions).fill(0);
  for (const token of tokenize(String(text ?? ""))) {
    const hash = fnv1a(token);
    const bucket = hash % dimensions;
    const sign = (hash >>> 16) % 2 === 0 ? 1 : -1;
    vector[bucket] += sign;
  }
  const norm = Math.hypot(...vector);
  if (norm <= 0) return vector;
  return vector.map((value) => value / norm);
}

export function cosineSimilarity(left, right) {
  if (!Array.isArray(left) || !Array.isArray(right) || left.length !== right.length) {
    throw new RangeError("Cosine similarity needs two vectors of equal length.");
  }
  let dot = 0;
  let leftNorm = 0;
  let rightNorm = 0;
  for (let index = 0; index < left.length; index += 1) {
    dot += left[index] * right[index];
    leftNorm += left[index] * left[index];
    rightNorm += right[index] * right[index];
  }
  const denominator = Math.sqrt(leftNorm) * Math.sqrt(rightNorm);
  return denominator <= 0 ? 0 : dot / denominator;
}

/**
 * Dense ranking with the same best-chunk-per-document rule as BM25 search,
 * so hybrid comparison is apples-to-apples at the document level.
 */
export function searchDense(chunks, query, { topK = 5, dimensions = EMBEDDING_LIMITS.dimensions } = {}) {
  if (!Number.isInteger(topK) || topK < 1 || topK > EMBEDDING_LIMITS.maxTopK) {
    throw new RangeError(`Top-k must be an integer from 1 to ${EMBEDDING_LIMITS.maxTopK}.`);
  }
  const queryVector = embedText(query, dimensions);
  const queryIsZero = queryVector.every((value) => value === 0);
  if (queryIsZero) return { queryVector, candidates: chunks.length, results: [] };

  const scored = chunks.map((chunk) => ({
    chunk,
    score: cosineSimilarity(queryVector, embedText(chunk.text, dimensions)),
  }));
  const bestByDocument = new Map();
  for (const item of scored) {
    if (item.score <= 0) continue;
    const existing = bestByDocument.get(item.chunk.documentId);
    if (!existing || item.score > existing.score || (item.score === existing.score && item.chunk.start < existing.chunk.start)) {
      bestByDocument.set(item.chunk.documentId, item);
    }
  }
  const results = [...bestByDocument.values()].sort((left, right) =>
    right.score - left.score || left.chunk.documentId.localeCompare(right.chunk.documentId) || left.chunk.start - right.chunk.start,
  );
  return { queryVector, candidates: chunks.length, results: results.slice(0, topK) };
}

/** Reciprocal-rank fusion over ranked chunk-id lists (score = sum 1/(k+rank)). */
export function reciprocalRankFusion(rankings, { constant = EMBEDDING_LIMITS.rrfConstant, topK = 5 } = {}) {
  if (!Array.isArray(rankings) || rankings.length === 0) {
    throw new RangeError("RRF needs at least one ranking.");
  }
  if (!Number.isFinite(constant) || constant < 1) {
    throw new RangeError("RRF constant must be at least 1.");
  }
  const fused = new Map();
  rankings.forEach((ranking, listIndex) => {
    ranking.forEach((chunkId, rankIndex) => {
      const current = fused.get(chunkId) ?? { chunkId, score: 0, ranks: {} };
      current.score += 1 / (constant + rankIndex + 1);
      current.ranks[listIndex] = rankIndex + 1;
      fused.set(chunkId, current);
    });
  });
  return [...fused.values()]
    .sort((left, right) => right.score - left.score || String(left.chunkId).localeCompare(String(right.chunkId)))
    .slice(0, topK);
}

/**
 * Compare BM25, dense and hybrid (RRF) rankings over the same chunks.
 * Hybrid entries carry both source ranks so disagreements stay visible.
 */
export function compareHybrid(chunks, query, { topK = 5, dimensions = EMBEDDING_LIMITS.dimensions } = {}) {
  const bm25 = searchBM25(chunks, query, { topK: 10, topic: "all" });
  const dense = searchDense(chunks, query, { topK: 10, dimensions });
  const chunkById = new Map(chunks.map((chunk) => [chunk.id, chunk]));

  const bm25Rank = new Map(bm25.results.map((result, index) => [result.chunk.id, index + 1]));
  const denseRank = new Map(dense.results.map((result, index) => [result.chunk.id, index + 1]));
  const byDocumentBest = new Map();
  for (const result of [...bm25.results, ...dense.results]) {
    const existing = byDocumentBest.get(result.chunk.documentId);
    if (!existing || result.chunk.id < existing.id) byDocumentBest.set(result.chunk.documentId, result.chunk);
  }
  // RRF over per-document best chunks: rank documents by each method's list.
  const bm25DocIds = bm25.results.map((result) => result.chunk.documentId);
  const denseDocIds = dense.results.map((result) => result.chunk.documentId);
  const fusedDocs = reciprocalRankFusion([bm25DocIds, denseDocIds], { topK });
  const hybrid = fusedDocs.map((entry) => ({
    documentId: entry.chunkId,
    chunk: byDocumentBest.get(entry.chunkId) ?? chunkById.get(entry.chunkId),
    fusedScore: entry.score,
    bm25Rank: entry.ranks[0] ?? null,
    denseRank: entry.ranks[1] ?? null,
  })).filter((entry) => entry.chunk !== undefined);

  return {
    queryTerms: bm25.queryTerms,
    bm25: bm25.results,
    dense: dense.results,
    hybrid,
    bm25RankByDocument: Object.fromEntries(bm25Rank.entries()),
    denseRankByDocument: Object.fromEntries(denseRank.entries()),
    embedding: {
      kind: "signed-token-hashing (teaching surrogate, not a neural model)",
      dimensions,
    },
  };
}
