export declare const MULTIMODAL_FEATURES: readonly string[];
export declare const MULTIMODAL_LIMITS: Readonly<{ maxQueryChars: number; maxK: number }>;

export declare function imageFeatures(pixels: number[]): number[];
export declare function textFeatures(query: string): number[];

export interface MultimodalGalleryItem {
  id: string;
  label: number;
  pixels: number[];
  embedding: number[];
}

export declare function makeMultimodalGallery(seed?: number): MultimodalGalleryItem[];
export declare function retrieveByText(
  gallery: MultimodalGalleryItem[],
  query: string,
  k?: number,
): {
  query: string;
  queryEmbedding: number[];
  results: Array<{ id: string; label: number; score: number }>;
};
export declare function evaluateTextQuery(
  gallery: MultimodalGalleryItem[],
  query: string,
  expectedLabel: number,
  k?: number,
): { query: string; expectedLabel: number; k: number; precisionAtK: number; recallAtK: number; hits: number; relevantTotal: number };
