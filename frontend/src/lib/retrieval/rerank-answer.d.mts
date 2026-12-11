export declare const RERANK_METHOD: Readonly<{ name: string; description: string }>;

export interface RerankRow {
  chunk: {
    id: string;
    documentId: string;
    title: string;
    start: number;
    end: number;
    text: string;
    [key: string]: unknown;
  };
  baseScore: number;
  rankBefore: number;
  rankAfter: number;
  coverage: number;
  phraseMatch: boolean;
  proximity: number;
  lexicalScore: number;
  rerankScore: number;
}

export declare function rerankCandidates(
  results: Array<{ chunk: RerankRow["chunk"]; score: number }>,
  query: string,
  options?: { topK?: number },
): { method: typeof RERANK_METHOD; queryTerms: string[]; rows: RerankRow[] };

export interface AnswerCitation {
  index: number;
  documentId: string;
  chunkId: string;
  title: string;
  start: number;
  end: number;
  sentence: string;
}

export declare function composeExtractiveAnswer(
  rows: RerankRow[],
  query: string,
  options?: { maxSentences?: number; minCoverage?: number },
): {
  status: "answered-extractive" | "insufficient-evidence";
  answer: string | null;
  citations: AnswerCitation[];
  reason: string;
};

export declare function evaluateReranking(
  beforeRows: Array<{ chunk: RerankRow["chunk"] }>,
  afterRows: RerankRow[],
  relevantDocumentIds: string[],
  k: number,
): { k: number; before: unknown; after: unknown };
