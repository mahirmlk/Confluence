export interface BpeMerge {
  id: number;
  left: number;
  right: number;
  bytes: number[];
  count: number;
}

export interface BpeTraceToken {
  id: number;
  start: number;
  end: number;
  bytes: number[];
}

export interface BpeStep {
  rank: number;
  merge: BpeMerge;
  topPairs: Array<{ left: number; right: number; count: number }>;
  before: BpeTraceToken[];
  after: BpeTraceToken[];
}

export interface BpeModel {
  merges: BpeMerge[];
  steps: BpeStep[];
  vocabBytes: Map<number, number[]>;
  corpusBytes: number;
}

export interface TokenRecord extends BpeTraceToken {
  byteStart: number;
  byteEnd: number;
  byteText: string;
  isWholeUtf8: boolean;
}

export const TOKENIZER_CORPUS: string;
export const MAX_INPUT_BYTES: number;
export const MAX_MERGES: number;
export function learnBpe(corpus: string, requestedMerges?: number): BpeModel;
export function tokenize(text: string, model: BpeModel, maxBytes?: number): TokenRecord[];
export function buildContextVectors(tokens: Array<{ id: number }>, radius?: number): Map<number, Map<number, number>>;
export function cosineSimilarity(left: Map<number, number>, right: Map<number, number>): number;
export function compareContextVectors(left: Map<number, number>, right: Map<number, number>): {
  dot: number;
  leftNorm: number;
  rightNorm: number;
  cosine: number;
  euclidean: number;
};
export function nearestContextTokens(vectors: Map<number, Map<number, number>>, selectedId: number, limit?: number): Array<{ id: number; cosine: number }>;
export function sinusoidalPosition(position: number, dimension?: number): number[];
export function rotateWithPosition(vector: number[], position: number, base?: number): number[];
