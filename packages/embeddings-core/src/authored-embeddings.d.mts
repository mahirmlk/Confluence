export declare const EMBEDDING_FEATURES: readonly string[];
export declare const EMBEDDING_MODEL_CARD: Readonly<{
  name: string;
  kind: string;
  dimensions: number;
  vocabularySize: number;
}>;
export declare const AUTHORED_VOCABULARY: readonly Readonly<{ word: string; vector: readonly number[] }>[];
export declare function vectorNorm(vector: readonly number[]): number;
export declare function cosineSimilarity(left: readonly number[], right: readonly number[]): number;
export declare function dotProduct(left: readonly number[], right: readonly number[]): number;
export declare function euclideanDistance(left: readonly number[], right: readonly number[]): number;
export declare function nearestNeighbors(word: string, metric?: string, k?: number): {
  query: string;
  metric: string;
  queryNorm: number;
  neighbors: Array<{ word: string; score: number; cosine: number; euclidean: number; norm: number }>;
};
export declare function pearsonCorrelation(left: readonly number[], right: readonly number[]): number;
export declare function projectVocabulary2d(): {
  projections: Array<{ word: string; x: number; y: number }>;
  explainedVarianceRatio: [number, number];
  distanceCorrelation: number;
  dimensions: string[];
};
