/**
 * Pretrained sentence-embedding comparison (LLM-01/02 browser path).
 *
 * Pure, dependency-injected core: the actual @huggingface/transformers
 * pipeline is supplied by the caller (the lab worker dynamic-imports
 * the library; tests inject fakes). Model identity is pinned here so
 * every surface labels the same artifact honestly:
 * Xenova/all-MiniLM-L6-v2 @ 751bff37182d3f1213fa05d7196b954e230abad9,
 * Apache-2.0, q8-quantized ONNX, 384-dim mean-pooled + L2-normalized
 * embeddings. Nothing here fabricates a model result: vectors come
 * from the injected extractor or the call throws.
 */

export const PRETRAINED_EMBEDDING_MODEL = {
  id: "Xenova/all-MiniLM-L6-v2",
  revision: "751bff37182d3f1213fa05d7196b954e230abad9",
  license: "Apache-2.0",
  task: "feature-extraction",
  dtype: "q8",
  dimensions: 384,
  pooling: "mean",
} as const;

export const MAX_EMBEDDING_TEXTS = 8;
export const MAX_EMBEDDING_TEXT_CHARS = 1000;

export type EmbeddingExtractor = (texts: string[]) => Promise<unknown>;

export interface EmbeddingEngineSession {
  extract: EmbeddingExtractor;
  engine: string;
}

export interface EmbeddingComparison {
  vectors: number[][];
  /** Cosine of the query (vectors[0]) against each following candidate. */
  scores: number[];
  /** Index into candidates (0-based) of the highest score. */
  nearestCandidateIndex: number;
  engine: string;
  model: typeof PRETRAINED_EMBEDDING_MODEL;
}

export function validateEmbeddingTexts(texts: unknown): string[] {
  if (!Array.isArray(texts) || texts.length === 0) {
    throw new TypeError("At least one text is required to embed.");
  }
  if (texts.length > MAX_EMBEDDING_TEXTS) {
    throw new TypeError(`At most ${MAX_EMBEDDING_TEXTS} texts can be embedded at once.`);
  }
  return texts.map((text, index) => {
    if (typeof text !== "string" || text.trim().length === 0) {
      throw new TypeError(`Text ${index + 1} must be a non-empty string.`);
    }
    if (text.length > MAX_EMBEDDING_TEXT_CHARS) {
      throw new TypeError(
        `Text ${index + 1} exceeds ${MAX_EMBEDDING_TEXT_CHARS} characters; shorten it instead of relying on silent tokenizer truncation.`,
      );
    }
    return text;
  });
}

export function cosineSimilarity(a: readonly number[], b: readonly number[]): number {
  if (a.length !== b.length || a.length === 0) {
    throw new TypeError("Cosine similarity needs two non-empty vectors of equal length.");
  }
  let dot = 0;
  let normA = 0;
  let normB = 0;
  for (let i = 0; i < a.length; i += 1) {
    const x = a[i] as number;
    const y = b[i] as number;
    if (!Number.isFinite(x) || !Number.isFinite(y)) {
      throw new TypeError("Cosine similarity needs finite vector values.");
    }
    dot += x * y;
    normA += x * x;
    normB += y * y;
  }
  if (normA === 0 || normB === 0) {
    throw new TypeError("Cosine similarity is undefined for a zero vector.");
  }
  return dot / (Math.sqrt(normA) * Math.sqrt(normB));
}

/**
 * Accept the shapes real pipelines return: nested arrays (tensor
 * `tolist()`), a tensor-like `{ tolist() }`, or flat `{ data, dims }`.
 * Anything else (or non-finite / ragged values) is rejected, never
 * coerced into a plausible-looking vector.
 */
export function normalizeEmbeddingRows(raw: unknown): number[][] {
  let rows: unknown = raw;
  const maybeTensor = raw as { tolist?: unknown; data?: unknown; dims?: unknown } | null;
  if (maybeTensor && typeof maybeTensor.tolist === "function") {
    rows = (maybeTensor.tolist as () => unknown)();
  } else if (maybeTensor && Array.isArray(maybeTensor.data) && Array.isArray(maybeTensor.dims)) {
    const dims = maybeTensor.dims as number[];
    if (dims.length !== 2 || dims[0] === undefined || dims[1] === undefined) {
      throw new TypeError("Embedding tensor must be 2-D [rows, dimensions].");
    }
    const flat = maybeTensor.data as unknown[];
    if (flat.length !== dims[0] * dims[1]) {
      throw new TypeError("Embedding tensor data length does not match its dims.");
    }
    rows = Array.from({ length: dims[0] }, (_, r) => flat.slice(r * dims[1], (r + 1) * dims[1]));
  }
  if (!Array.isArray(rows) || rows.length === 0) {
    throw new TypeError("Embedding extractor returned no rows.");
  }
  let width = -1;
  return rows.map((row) => {
    if (!Array.isArray(row) || row.length === 0) {
      throw new TypeError("Each embedding row must be a non-empty array.");
    }
    if (width === -1) width = row.length;
    if (row.length !== width) {
      throw new TypeError("Embedding rows must all have the same dimension.");
    }
    return row.map((value) => {
      if (typeof value !== "number" || !Number.isFinite(value)) {
        throw new TypeError("Embedding values must be finite numbers.");
      }
      return value;
    });
  });
}

export function compareEmbeddings(vectors: number[][]): { scores: number[]; nearestCandidateIndex: number } {
  if (vectors.length < 2) {
    throw new TypeError("Comparison needs a query vector plus at least one candidate.");
  }
  const query = vectors[0] as number[];
  const scores = vectors.slice(1).map((candidate) => cosineSimilarity(query, candidate));
  let nearestCandidateIndex = 0;
  scores.forEach((score, index) => {
    if (score > (scores[nearestCandidateIndex] as number)) nearestCandidateIndex = index;
  });
  return { scores, nearestCandidateIndex };
}

/**
 * Try session factories in order (e.g. WebGPU, then CPU/WASM). The
 * first session that initializes wins and its engine label is
 * reported truthfully; if every factory fails, throw one error
 * carrying each attempt's message — never a silent fallback claim.
 */
export async function createEmbeddingSessionWithFallback(
  factories: ReadonlyArray<() => Promise<EmbeddingEngineSession>>,
): Promise<EmbeddingEngineSession> {
  if (factories.length === 0) {
    throw new TypeError("At least one embedding session factory is required.");
  }
  const failures: string[] = [];
  for (const factory of factories) {
    try {
      const session = await factory();
      if (!session || typeof session.extract !== "function" || typeof session.engine !== "string") {
        throw new TypeError("Embedding session factory returned an invalid session.");
      }
      return session;
    } catch (error) {
      failures.push(error instanceof Error ? error.message : String(error));
    }
  }
  throw new Error(`All embedding engines failed: ${failures.join(" | ")}`);
}

export async function runEmbeddingComparison(input: {
  texts: unknown;
  session: EmbeddingEngineSession;
}): Promise<EmbeddingComparison> {
  const texts = validateEmbeddingTexts(input.texts);
  const raw = await input.session.extract(texts);
  const vectors = normalizeEmbeddingRows(raw);
  if (vectors.length !== texts.length) {
    throw new TypeError(`Extractor returned ${vectors.length} rows for ${texts.length} texts.`);
  }
  const { scores, nearestCandidateIndex } = compareEmbeddings(vectors);
  return {
    vectors,
    scores,
    nearestCandidateIndex,
    engine: input.session.engine,
    model: PRETRAINED_EMBEDDING_MODEL,
  };
}
