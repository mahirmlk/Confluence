import { evaluateRetrieval, extractiveSentences, tokenize } from "./core.mjs";

/**
 * Deterministic lexical reranking + extractive cited answers.
 *
 * The reranker is a labeled deterministic lexical method (term coverage,
 * exact-phrase presence, term proximity, blended with normalized BM25) —
 * NOT a neural cross-encoder. The answer composer is extractive: every
 * sentence is copied verbatim from a retrieved chunk with its exact
 * document offsets as citation, and it refuses (insufficient-evidence)
 * instead of inventing an answer when coverage is too low. No generative
 * model runs in this module.
 */

export const RERANK_METHOD = Object.freeze({
  name: "deterministic-lexical-reranker-v1",
  description:
    "0.65 * lexical (0.5*term-coverage + 0.3*exact-phrase + 0.2*proximity) + 0.35 * normalized BM25. Deterministic lexical method, not a neural cross-encoder.",
});

function normalizeText(text) {
  return String(text ?? "").toLowerCase().replace(/\s+/gu, " ").trim();
}

function termPositions(text, terms) {
  const haystack = normalizeText(text);
  const positions = [];
  for (const term of terms) {
    const at = haystack.indexOf(term);
    if (at >= 0) positions.push(at);
  }
  return positions;
}

/**
 * @param {Array<{chunk: object, score: number}>} results BM25-ranked rows (descending score)
 * @param {string} query
 * @param {{topK?: number}} [options]
 */
export function rerankCandidates(results, query, { topK = 6 } = {}) {
  if (!Array.isArray(results)) throw new RangeError("Reranking needs a candidate array from retrieval.");
  if (!Number.isInteger(topK) || topK < 1 || topK > 20) throw new RangeError("Rerank top-k must be an integer from 1 to 20.");
  const terms = [...new Set(tokenize(query))];
  if (terms.length === 0) return { method: RERANK_METHOD, queryTerms: [], rows: [] };
  const phrase = terms.join(" ");
  const maxBase = Math.max(0, ...results.map((row) => row.score ?? 0));

  const scored = results.map((row, index) => {
    const chunk = row.chunk;
    const chunkTerms = new Set(tokenize(chunk.text));
    const matched = terms.filter((term) => chunkTerms.has(term));
    const coverage = matched.length / terms.length;
    const phraseMatch = phrase.length > 1 && normalizeText(chunk.text).includes(phrase) ? 1 : 0;
    let proximity = 0;
    if (matched.length >= 2) {
      const positions = termPositions(chunk.text, matched);
      const span = Math.max(...positions) - Math.min(...positions);
      proximity = 1 / (1 + Math.log1p(span / 100));
    } else if (matched.length === 1) {
      proximity = coverage;
    }
    const lexicalScore = 0.5 * coverage + 0.3 * phraseMatch + 0.2 * proximity;
    const normalizedBase = maxBase > 0 ? (row.score ?? 0) / maxBase : 0;
    const rerankScore = 0.65 * lexicalScore + 0.35 * normalizedBase;
    return {
      chunk,
      baseScore: row.score ?? 0,
      rankBefore: index + 1,
      coverage,
      phraseMatch: Boolean(phraseMatch),
      proximity,
      lexicalScore,
      rerankScore,
    };
  });

  const rows = [...scored]
    .sort((a, b) => b.rerankScore - a.rerankScore || a.rankBefore - b.rankBefore)
    .slice(0, topK)
    .map((row, index) => ({ ...row, rankAfter: index + 1 }));
  return { method: RERANK_METHOD, queryTerms: terms, rows };
}

/**
 * Compose an extractive answer from reranked rows. Refuses with
 * insufficient-evidence when the best coverage is below `minCoverage`.
 * Every emitted sentence carries its exact document offsets as citation.
 */
export function composeExtractiveAnswer(rows, query, { maxSentences = 3, minCoverage = 0.34 } = {}) {
  if (!Array.isArray(rows)) throw new RangeError("Answer composition needs reranked candidate rows.");
  if (!Number.isInteger(maxSentences) || maxSentences < 1 || maxSentences > 12) {
    throw new RangeError("Sentence limit must be from 1 to 12.");
  }
  if (!Number.isFinite(minCoverage) || minCoverage < 0 || minCoverage > 1) {
    throw new RangeError("Minimum coverage must be between 0 and 1.");
  }
  const top = rows[0];
  if (!top || (top.coverage ?? 0) < minCoverage) {
    return {
      status: "insufficient-evidence",
      answer: null,
      citations: [],
      reason: top
        ? `Best candidate covers only ${((top.coverage ?? 0) * 100).toFixed(0)}% of query terms (minimum ${(minCoverage * 100).toFixed(0)}%); refusing to compose an answer from weak evidence.`
        : "No candidates to compose from; refusing to invent an answer.",
    };
  }

  const collected = [];
  for (const row of rows) {
    if (collected.length >= maxSentences) break;
    const sentences = extractiveSentences(row.chunk, query, { maxSentences })
      .filter((sentence) => sentence.coverage > 0);
    for (const sentence of sentences) {
      if (collected.length >= maxSentences) break;
      collected.push({ sentence, chunk: row.chunk });
    }
  }
  if (collected.length === 0) {
    return {
      status: "insufficient-evidence",
      answer: null,
      citations: [],
      reason: "No query-relevant sentences found in the top candidates; refusing to compose an answer.",
    };
  }

  const citations = collected.map(({ sentence, chunk }, index) => ({
    index: index + 1,
    documentId: chunk.documentId,
    chunkId: chunk.id,
    title: chunk.title,
    start: sentence.start,
    end: sentence.end,
    sentence: sentence.text,
  }));
  const answer = collected.map(({ sentence }, index) => `${sentence.text} [${index + 1}]`).join(" ");
  return {
    status: "answered-extractive",
    answer,
    citations,
    reason: "Extractive composition: every sentence is copied verbatim from its cited chunk span; no generative model ran.",
  };
}

/** Recall@k / Precision@k / MRR / nDCG before (BM25 order) and after reranking. */
export function evaluateReranking(beforeRows, afterRows, relevantDocumentIds, k) {
  const shape = (rows) => rows.map((row) => ({ chunk: row.chunk ?? row }));
  return {
    k,
    before: evaluateRetrieval(shape(beforeRows), relevantDocumentIds, k),
    after: evaluateRetrieval(shape(afterRows), relevantDocumentIds, k),
  };
}
