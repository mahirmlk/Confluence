export interface VectorInspection {
  vectorA: [number, number];
  vectorB: [number, number];
  dot: number;
  normA: number;
  normB: number;
  cosineSimilarity: number | null;
  angleRadians: number | null;
  angleDegrees: number | null;
  distance: number;
  projectionScale: number | null;
  projectionOnB: [number, number] | null;
  rejectionFromB: [number, number] | null;
}

export function inspectVectors(vectorA: number[], vectorB: number[]): VectorInspection;
export function formatVector(vector: number[]): string;
export const VECTOR_LIMITS: Readonly<{ dimension: 2; componentMagnitude: 5 }>;
