/**
 * Deterministic character chunking and BM25 retrieval for small local corpora.
 * This implementation is intentionally sparse and lexical; it has no model or network calls.
 */

/** @typedef {{ id: string, title: string, topic: string, content: string, source: string, contentVersion: string }} SourceDocument */
/** @typedef {{ id: string, documentId: string, title: string, topic: string, source: string, contentVersion: string, start: number, end: number, text: string, length: number }} TextChunk */

const TOKEN_PATTERN = /[\p{L}\p{N}]+(?:['’][\p{L}\p{N}]+)?/gu;

/** @param {string} text */
export function tokenize(text) {
  return (text.normalize("NFKC").toLocaleLowerCase().match(TOKEN_PATTERN) ?? []);
}

/**
 * Fixed character-window chunking with whitespace-aware boundaries.
 * `start` and `end` are exact offsets into the original JS string (UTF-16 code units).
 * @param {SourceDocument} document
 * @param {{ size?: number, overlap?: number }} options
 * @returns {TextChunk[]}
 */
export function chunkDocument(document, { size = 620, overlap = 80 } = {}) {
  if (!Number.isInteger(size) || size < 120 || size > 1200) {
    throw new RangeError("Chunk size must be an integer from 120 to 1,200 characters.");
  }
  if (!Number.isInteger(overlap) || overlap < 0 || overlap > 300 || overlap >= size) {
    throw new RangeError("Overlap must be an integer from 0 to 300 and smaller than chunk size.");
  }
  const { content } = document;
  if (typeof content !== "string" || content.length === 0) return [];

  const chunks = [];
  let start = 0;
  while (start < content.length) {
    let end = Math.min(start + size, content.length);
    if (end < content.length) {
      const whitespace = content.lastIndexOf(" ", end - 1);
      if (whitespace >= start + Math.floor(size * 0.55)) end = whitespace;
    }
    while (end > start && /\s/u.test(content[end - 1])) end--;
    if (end <= start) end = Math.min(start + size, content.length);

    const text = content.slice(start, end);
    const tokens = tokenize(text);
    if (tokens.length > 0) {
      chunks.push({
        id: `${document.id}:${start}-${end}`,
        documentId: document.id,
        title: document.title,
        topic: document.topic,
        source: document.source,
        contentVersion: document.contentVersion,
        start,
        end,
        text,
        length: tokens.length,
      });
    }
    if (end >= content.length) break;
    const targetNext = Math.max(start + 1, end - overlap);
    const previousBoundary = content.lastIndexOf(" ", targetNext - 1);
    const followingBoundary = content.indexOf(" ", targetNext);
    const next = previousBoundary > start
      ? previousBoundary + 1
      : followingBoundary >= 0 ? followingBoundary + 1 : targetNext;
    start = next;
  }
  return chunks;
}

/** @param {SourceDocument[]} documents @param {{ size?: number, overlap?: number }} options */
export function buildChunkIndex(documents, options) {
  return documents.flatMap((document) => chunkDocument(document, options));
}

/**
 * Score chunks with Okapi BM25, then return the best chunk per source document.
 * Document frequency and average length are computed after applying the topic filter.
 * @param {TextChunk[]} chunks
 * @param {string} query
 * @param {{ topK?: number, topic?: string, k1?: number, b?: number }} options
 */
export function searchBM25(chunks, query, { topK = 4, topic = "all", k1 = 1.2, b = 0.75 } = {}) {
  if (!Number.isInteger(topK) || topK < 1 || topK > 10) {
    throw new RangeError("Top-k must be an integer from 1 to 10.");
  }
  if (!Number.isFinite(k1) || k1 < 0.2 || k1 > 3) {
    throw new RangeError("BM25 k1 must be between 0.2 and 3.");
  }
  if (!Number.isFinite(b) || b < 0 || b > 1) {
    throw new RangeError("BM25 b must be between 0 and 1.");
  }
  const terms = [...new Set(tokenize(query))];
  if (terms.length === 0) return { queryTerms: [], candidates: 0, results: [] };

  const candidates = chunks.filter((chunk) => topic === "all" || chunk.topic === topic);
  if (candidates.length === 0) return { queryTerms: terms, candidates: 0, results: [] };

  const tokenized = candidates.map((chunk) => ({ chunk, terms: tokenize(chunk.text) }));
  const averageLength = tokenized.reduce((total, item) => total + item.terms.length, 0) / tokenized.length;
  const documentFrequency = new Map();
  for (const term of terms) {
    let frequency = 0;
    for (const item of tokenized) {
      if (new Set(item.terms).has(term)) frequency++;
    }
    documentFrequency.set(term, frequency);
  }

  const scoredChunks = tokenized.map(({ chunk, terms: candidateTerms }) => {
    const frequencies = new Map();
    for (const term of candidateTerms) frequencies.set(term, (frequencies.get(term) ?? 0) + 1);
    let score = 0;
    const contributions = [];
    for (const term of terms) {
      const termFrequency = frequencies.get(term) ?? 0;
      if (termFrequency === 0) continue;
      const frequency = documentFrequency.get(term) ?? 0;
      const inverseFrequency = Math.log1p((candidates.length - frequency + 0.5) / (frequency + 0.5));
      const normalization = k1 * (1 - b + b * chunk.length / averageLength);
      const contribution = inverseFrequency * (termFrequency * (k1 + 1)) / (termFrequency + normalization);
      score += contribution;
      contributions.push({ term, termFrequency, documentFrequency: frequency, inverseFrequency, score: contribution });
    }
    return { chunk, score, contributions };
  });

  const bestByDocument = new Map();
  for (const item of scoredChunks) {
    if (item.score <= 0) continue;
    const existing = bestByDocument.get(item.chunk.documentId);
    if (!existing || item.score > existing.score || (item.score === existing.score && item.chunk.start < existing.chunk.start)) {
      bestByDocument.set(item.chunk.documentId, item);
    }
  }
  const ranked = [...bestByDocument.values()].sort((left, right) =>
    right.score - left.score || left.chunk.documentId.localeCompare(right.chunk.documentId) || left.chunk.start - right.chunk.start
  );
  return { queryTerms: terms, candidates: candidates.length, results: ranked.slice(0, topK) };
}

/**
 * Binary source-level retrieval metrics. Precision@k uses k as its denominator;
 * recall/nDCG use the complete, fixed ground-truth set even when a filter hides evidence.
 * @param {{ chunk: TextChunk, score: number, contributions: unknown[] }[]} results
 * @param {string[]} relevantDocumentIds
 * @param {number} k
 */
export function evaluateRetrieval(results, relevantDocumentIds, k) {
  if (!Number.isInteger(k) || k < 1 || k > 10) throw new RangeError("Evaluation k must be from 1 to 10.");
  const relevant = new Set(relevantDocumentIds);
  if (relevant.size === 0) return null;
  const top = results.slice(0, k);
  const hits = top.filter((result) => relevant.has(result.chunk.documentId)).length;
  const firstRelevantRank = top.findIndex((result) => relevant.has(result.chunk.documentId));
  const dcg = top.reduce((sum, result, index) => sum + (relevant.has(result.chunk.documentId) ? 1 / Math.log2(index + 2) : 0), 0);
  const idealLength = Math.min(relevant.size, k);
  const idealDcg = Array.from({ length: idealLength }, (_, index) => 1 / Math.log2(index + 2)).reduce((sum, value) => sum + value, 0);
  return {
    precisionAtK: hits / k,
    recallAtK: hits / relevant.size,
    reciprocalRank: firstRelevantRank < 0 ? 0 : 1 / (firstRelevantRank + 1),
    ndcgAtK: idealDcg === 0 ? 0 : dcg / idealDcg,
    relevantRetrieved: hits,
    relevantTotal: relevant.size,
  };
}

/** @param {TextChunk[]} chunks @param {SourceDocument[]} documents */
export function getIndexStats(chunks, documents) {
  const sourceCharacters = documents.reduce((sum, document) => sum + document.content.length, 0);
  const indexedCharacters = chunks.reduce((sum, chunk) => sum + chunk.text.length, 0);
  return {
    sourceCharacters,
    indexedCharacters,
    duplicationPercent: sourceCharacters === 0 ? 0 : Math.max(0, ((indexedCharacters / sourceCharacters) - 1) * 100),
  };
}
