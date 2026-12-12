export interface DenseSearchResult {
  chunk: Record<string, unknown>;
  score: number;
}

export interface HybridEntry {
  documentId: string;
  chunk: Record<string, unknown>;
  fusedScore: number;
  bm25Rank: number | null;
  denseRank: number | null;
}

export interface HybridComparison {
  queryTerms: string[];
  bm25: Array<{ chunk: Record<string, unknown>; score: number; contributions?: unknown }>;
  dense: DenseSearchResult[];
  hybrid: HybridEntry[];
  bm25RankByDocument: Record<string, number>;
  denseRankByDocument: Record<string, number>;
  embedding: { kind: string; dimensions: number };
}

export function embedText(text: string, dimensions?: number): number[];
export function cosineSimilarity(left: number[], right: number[]): number;
export function searchDense(
  chunks: Array<Record<string, unknown>>,
  query: string,
  options?: { topK?: number; dimensions?: number },
): { queryVector: number[]; candidates: number; results: DenseSearchResult[] };
export function reciprocalRankFusion(
  rankings: string[][],
  options?: { constant?: number; topK?: number },
): Array<{ chunkId: string; score: number; ranks: Record<number, number> }>;
export function compareHybrid(
  chunks: Array<Record<string, unknown>>,
  query: string,
  options?: { topK?: number; dimensions?: number },
): HybridComparison;
export const EMBEDDING_LIMITS: Readonly<{ dimensions: 64; maxTopK: 10; rrfConstant: 60 }>;
