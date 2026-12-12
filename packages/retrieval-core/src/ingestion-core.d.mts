export interface UploadedSourceDocument {
  id: string;
  title: string;
  topic: string;
  content: string;
  source: string;
  contentVersion: string;
}

export interface UserCorpusSearch {
  index: Array<Record<string, unknown>>;
  search: {
    queryTerms: string[];
    candidates: number;
    results: Array<{
      chunk: Record<string, unknown>;
      score: number;
      contributions: Array<Record<string, unknown>>;
    }>;
  };
  stats: { sourceCharacters: number; indexedCharacters: number; duplicationPercent: number };
}

export function parseUploadedDocument(input: { name: string; text: string }): UploadedSourceDocument;
export function addDocument(
  documents: UploadedSourceDocument[],
  document: UploadedSourceDocument,
): { documents: UploadedSourceDocument[]; added: boolean };
export function removeDocument(documents: UploadedSourceDocument[], documentId: string): UploadedSourceDocument[];
export function buildUserIndex(
  documents: UploadedSourceDocument[],
  options?: { size?: number; overlap?: number },
): Array<Record<string, unknown>>;
export function searchUserCorpus(
  documents: UploadedSourceDocument[],
  query: string,
  options?: { chunkSize?: number; overlap?: number; topK?: number },
): UserCorpusSearch;
export const SAMPLE_DOCUMENT: Readonly<{ name: string; text: string }>;
export const INGESTION_LIMITS: Readonly<{
  maxDocuments: 5;
  maxCharactersPerDocument: number;
  maxNameLength: number;
  allowedExtensions: readonly string[];
}>;
