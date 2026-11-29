/**
 * Deterministic character chunking and BM25 retrieval for small local corpora.
 * This implementation is intentionally sparse and lexical; it has no model or network calls.
 */

/** @typedef {{ id: string, title: string, topic: string, content: string, source: string, contentVersion: string }} SourceDocument */
/** @typedef {{ id: string, documentId: string, title: string, topic: string, source: string, contentVersion: string, start: number, end: number, text: string, length: number }} TextChunk */
/** @typedef {{ chunk: TextChunk, score: number }} ContextCandidate */
/** @typedef {{ start: number, end: number }} EvidenceSpan */
/** @typedef {{ id: string, candidate: ContextCandidate, text: string, sentences: Array<{text: string, start: number, end: number, coverage: number}>, evidenceSpans: EvidenceSpan[], tokens: number, pinned: boolean, originalIndex: number, wasTruncated?: boolean }} ContextEntry */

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

/** Count UTF-8 bytes as tokens for the explicitly named educational byte tokenizer. */
export function countByteTokens(text) {
  return new TextEncoder().encode(text).length;
}

const QUERY_EXPANSIONS = new Map([
  ["chunk", ["passage"]],
  ["chunking", ["passage"]],
  ["ranking", ["retrieval"]],
  ["citation", ["source"]],
  ["citations", ["source"]],
  ["budget", ["limit"]],
]);

/** Deterministic lexical variants; additions are visible and are not model rewrites. */
export function buildQueryVariants(query, { maxQueries = 4 } = {}) {
  if (!Number.isInteger(maxQueries) || maxQueries < 1 || maxQueries > 8) throw new RangeError("Query count must be from 1 to 8.");
  const clean = String(query).trim().slice(0, 240);
  if (!clean) return [];
  const variants = [{ query: clean, reason: "Original query" }];
  const normalized = tokenize(clean);
  for (const term of normalized) {
    const additions = QUERY_EXPANSIONS.get(term) ?? [];
    if (additions.length) {
      variants.push({ query: [...new Set([...normalized, ...additions])].join(" "), reason: `Curated lexical expansion: ${term} → ${additions.join(", ")}` });
      break;
    }
  }
  const clauses = clean.split(/\b(?:and|while|when|plus)\b|[?;.!]/iu).map((part) => part.trim()).filter((part) => tokenize(part).length >= 2);
  for (const clause of clauses) {
    if (!variants.some((item) => item.query.toLocaleLowerCase() === clause.toLocaleLowerCase())) variants.push({ query: clause, reason: "Deterministic clause decomposition" });
    if (variants.length >= maxQueries) break;
  }
  return variants.slice(0, maxQueries);
}

/** Merge rankings by reciprocal rank; scores are fusion ranks, not BM25 values. */
export function retrieveMultiQuery(chunks, query, options = {}) {
  const variants = buildQueryVariants(query, { maxQueries: options.maxQueries ?? 4 });
  const fused = new Map();
  for (const variant of variants) {
    const ranking = searchBM25(chunks, variant.query, { ...options, topK: Math.min(10, options.perQueryK ?? 5) });
    ranking.results.forEach((result, index) => {
      const id = result.chunk.id;
      const current = fused.get(id) ?? { ...result, fusionScore: 0, matchedQueries: [] };
      current.fusionScore += 1 / (60 + index + 1);
      current.matchedQueries.push(variant.query);
      fused.set(id, current);
    });
  }
  const results = [...fused.values()].sort((a, b) => b.fusionScore - a.fusionScore || a.chunk.documentId.localeCompare(b.chunk.documentId) || a.chunk.start - b.chunk.start);
  return { variants, results: results.slice(0, options.topK ?? 5) };
}

/**
 * Deterministic sentence extraction with exact source spans. Sentences are ordered
 * by distinct query-term coverage, then source position; no generated summary.
 */
export function extractiveSentences(chunk, query, { maxSentences = 3 } = {}) {
  if (!Number.isInteger(maxSentences) || maxSentences < 1 || maxSentences > 12) throw new RangeError("Sentence limit must be from 1 to 12.");
  const terms = new Set(tokenize(query));
  const spans = [...chunk.text.matchAll(/[^.!?\n]+(?:[.!?]+|$)/gu)].map((match) => {
    const text = match[0].trim();
    const localStart = match.index + match[0].indexOf(text);
    const sentenceTerms = new Set(tokenize(text));
    return { text, start: chunk.start + localStart, end: chunk.start + localStart + text.length, coverage: [...terms].filter((term) => sentenceTerms.has(term)).length };
  }).filter((sentence) => sentence.text.length > 0);
  return spans.sort((a, b) => b.coverage - a.coverage || a.start - b.start).slice(0, maxSentences).sort((a, b) => a.start - b.start);
}

/**
 * Assemble evidence under exact UTF-8-byte token budget. `includedIds` pins candidate
 * order, exclusions remove candidates; budget always remains a hard limit.
 * @param {ContextCandidate[]} candidates
 * @param {{ budget?: number, includedIds?: string[], excludedIds?: string[], order?: "rank" | "source", query?: string, compress?: boolean }} [options]
 * @returns {{ selected: ContextEntry[], excluded: Array<{id: string, candidate: ContextCandidate, text: string, tokens: number, reason: string}>, truncated: Array<ContextEntry & {originalTokens: number, reason: string}>, used: number, budget: number, tokenizer: string, order: "rank" | "source", compress: boolean }}
 */
export function assembleContext(candidates, { budget = 1200, includedIds = [], excludedIds = [], order = "rank", query = "", compress = false } = {}) {
  if (!Number.isInteger(budget) || budget < 0 || budget > 20_000) throw new RangeError("Byte-token budget must be from 0 to 20,000.");
  if (!["rank", "source"].includes(order)) throw new RangeError("Order must be rank or source.");
  const included = new Set(includedIds);
  const excluded = new Set(excludedIds);
  const prepared = candidates.map((candidate, index) => {
    const sentences = compress ? extractiveSentences(candidate.chunk, query) : [{ text: candidate.chunk.text, start: candidate.chunk.start, end: candidate.chunk.end, coverage: 0 }];
    const text = sentences.map((sentence) => sentence.text).join(" ");
    return { id: candidate.chunk.id, candidate, text, sentences, evidenceSpans: sentences.map(({ start, end }) => ({ start, end })), tokens: countByteTokens(text), pinned: included.has(candidate.chunk.id), originalIndex: index };
  }).filter((item) => !excluded.has(item.id));
  prepared.sort((a, b) => Number(b.pinned) - Number(a.pinned) || (order === "source"
    ? a.candidate.chunk.documentId.localeCompare(b.candidate.chunk.documentId) || a.candidate.chunk.start - b.candidate.chunk.start
    : b.candidate.score - a.candidate.score || a.originalIndex - b.originalIndex));
  const selected = [];
  const excludedEvidence = [];
  const truncatedEvidence = [];
  let used = 0;
  const seenSourceSpans = new Map();
  for (const item of prepared) {
    const spanKey = item.candidate.chunk.documentId;
    const oldSpans = seenSourceSpans.get(spanKey) ?? [];
    const duplicates = oldSpans.some(([start, end]) => item.sentences.length > 0 && item.sentences.every((sentence) => sentence.start >= start && sentence.end <= end));
    if (duplicates) {
      excludedEvidence.push({ ...item, reason: "Duplicate source span" });
      continue;
    }
    const remaining = budget - used;
    if (item.tokens > remaining) {
      const points = Array.from(item.text);
      let low = 0;
      let high = points.length;
      while (low < high) {
        const middle = Math.ceil((low + high) / 2);
        if (countByteTokens(`${points.slice(0, middle).join("").trimEnd()}…`) <= remaining) low = middle;
        else high = middle - 1;
      }
      const prefix = `${points.slice(0, low).join("").trimEnd()}…`;
      const prefixTokens = countByteTokens(prefix);
      if (low < 16 || prefixTokens > remaining) {
        excludedEvidence.push({ ...item, reason: `Budget limit: needs ${item.tokens}, ${remaining} remain` });
        continue;
      }
      const keptText = prefix.slice(0, -1);
      let remainingCharacters = keptText.length;
      const evidenceSpans = [];
      for (const sentence of item.sentences) {
        if (remainingCharacters <= 0) break;
        const kept = Math.min(sentence.text.length, remainingCharacters);
        evidenceSpans.push({ start: sentence.start, end: sentence.start + kept });
        remainingCharacters -= kept;
      }
      const shortened = { ...item, text: prefix, tokens: prefixTokens, evidenceSpans, wasTruncated: true };
      selected.push(shortened);
      truncatedEvidence.push({ ...shortened, originalTokens: item.tokens, reason: `Truncated to ${prefixTokens} of ${item.tokens} byte-tokens` });
      used += prefixTokens;
      continue;
    }
    used += item.tokens;
    selected.push({ ...item, wasTruncated: false });
    seenSourceSpans.set(spanKey, [...oldSpans, [item.candidate.chunk.start, item.candidate.chunk.end]]);
  }
  return { selected, excluded: [...excludedEvidence, ...candidates.filter((candidate) => excluded.has(candidate.chunk.id)).map((candidate) => ({ id: candidate.chunk.id, candidate, text: candidate.chunk.text, tokens: countByteTokens(candidate.chunk.text), reason: "Manually excluded" }))], truncated: truncatedEvidence, used, budget, tokenizer: "UTF-8 byte tokenizer (demo; not a model tokenizer)", order, compress };
}

/** Check and traverse a manually curated, quote-backed graph. */
export function traverseCuratedGraph(query, edges, documents, { maxDepth = 2, topic = "all" } = {}) {
  if (!Number.isInteger(maxDepth) || maxDepth < 1 || maxDepth > 3) throw new RangeError("Graph traversal depth must be from 1 to 3.");
  const byId = new Map(documents.map((document) => [document.id, document]));
  const validEdges = edges.map((edge) => {
    const document = byId.get(edge.documentId);
    const start = document?.content.indexOf(edge.quote) ?? -1;
    const valid = start >= 0 && (topic === "all" || document.topic === topic);
    return { ...edge, start, end: valid ? start + edge.quote.length : -1, valid };
  }).filter((edge) => edge.valid);
  const terms = new Set(tokenize(query));
  const seeds = new Set(validEdges.flatMap((edge) => [edge.subject, edge.object]).filter((node) => tokenize(node).some((term) => terms.has(term))));
  const visited = new Set(seeds);
  const selected = [];
  let frontier = seeds;
  for (let depth = 1; depth <= maxDepth && frontier.size; depth++) {
    const next = new Set();
    for (const edge of validEdges) {
      const forward = frontier.has(edge.subject);
      const backward = frontier.has(edge.object);
      if (!forward && !backward) continue;
      selected.push({ ...edge, depth });
      const node = forward ? edge.object : edge.subject;
      if (!visited.has(node)) { visited.add(node); next.add(node); }
    }
    frontier = next;
  }
  const uniqueEdges = new Map();
  for (const edge of selected) if (!uniqueEdges.has(edge.id)) uniqueEdges.set(edge.id, edge);
  return { seeds: [...seeds], nodes: [...visited], edges: [...uniqueEdges.values()] };
}
