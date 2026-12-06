import type { DatasetListV2Response, DatasetMetaV2 } from "@/lib/api/client";

const DATABASE_NAME = "confluence-dataset-catalog";
const STORE_NAME = "catalog";
const CACHE_KEY = "registered-v2";
const CACHE_SCHEMA_VERSION = 1;
const MAX_CATALOG_ENTRIES = 500;
const MAX_CACHE_AGE_MS = 30 * 24 * 60 * 60 * 1000;

interface CatalogCacheRecord {
  key: typeof CACHE_KEY;
  schema_version: typeof CACHE_SCHEMA_VERSION;
  saved_at: number;
  response: DatasetListV2Response;
}

function openDatabase(): Promise<IDBDatabase> {
  if (typeof indexedDB === "undefined") return Promise.reject(new Error("IndexedDB is unavailable."));
  return new Promise((resolve, reject) => {
    const request = indexedDB.open(DATABASE_NAME, 1);
    request.onupgradeneeded = () => {
      if (!request.result.objectStoreNames.contains(STORE_NAME)) {
        request.result.createObjectStore(STORE_NAME, { keyPath: "key" });
      }
    };
    request.onsuccess = () => {
      request.result.onversionchange = () => request.result.close();
      resolve(request.result);
    };
    request.onerror = () => reject(request.error ?? new Error("Could not open the local dataset catalog cache."));
    request.onblocked = () => reject(new Error("The local dataset catalog cache is blocked by another tab."));
  });
}

function isDatasetMeta(value: unknown): value is DatasetMetaV2 {
  if (!value || typeof value !== "object") return false;
  const entry = value as Partial<DatasetMetaV2>;
  return typeof entry.name === "string" && entry.name.length > 0 && entry.name.length <= 128
    && typeof entry.display_name === "string" && typeof entry.description === "string"
    && typeof entry.story === "string" && typeof entry.source === "string"
    && typeof entry.family === "string" && typeof entry.category === "string"
    && (entry.target_column === null || typeof entry.target_column === "string")
    && Number.isSafeInteger(entry.n_rows) && (entry.n_rows as number) >= 0
    && Number.isSafeInteger(entry.n_features) && (entry.n_features as number) >= 0
    && (entry.n_classes === null || (Number.isSafeInteger(entry.n_classes) && (entry.n_classes as number) >= 0))
    && Array.isArray(entry.feature_names) && entry.feature_names.every((item) => typeof item === "string")
    && Array.isArray(entry.feature_types) && entry.feature_types.every((item) => typeof item === "string")
    && typeof entry.missing_values === "boolean" && typeof entry.difficulty === "string"
    && Array.isArray(entry.recommended_algorithms) && entry.recommended_algorithms.every((item) => typeof item === "string")
    && Array.isArray(entry.tags) && entry.tags.every((item) => typeof item === "string")
    && (entry.license === null || typeof entry.license === "string")
    && ["unverified", "verified", "restricted", "not-applicable"].includes(String(entry.provenance_status))
    && [entry.source_url, entry.publisher, entry.source_version, entry.retrieved_at, entry.license_url,
      entry.attribution, entry.source_sha256, entry.derived_sha256, entry.preprocessing_notes]
      .every((item) => item === null || typeof item === "string");
}

function validateRecord(value: unknown): CatalogCacheRecord | null {
  if (!value || typeof value !== "object") return null;
  const record = value as Partial<CatalogCacheRecord>;
  const now = Date.now();
  if (record.key !== CACHE_KEY || record.schema_version !== CACHE_SCHEMA_VERSION
    || !Number.isFinite(record.saved_at) || (record.saved_at as number) > now + 60_000
    || now - (record.saved_at as number) > MAX_CACHE_AGE_MS
    || !record.response || !Array.isArray(record.response.datasets)
    || record.response.datasets.length > MAX_CATALOG_ENTRIES
    || !record.response.datasets.every(isDatasetMeta)
    || record.response.total !== record.response.datasets.length) return null;
  return record as CatalogCacheRecord;
}

/** Read non-sensitive catalog declarations cached locally for offline discovery. */
export async function readDatasetCatalogCache(): Promise<DatasetListV2Response | null> {
  const database = await openDatabase();
  try {
    return await new Promise((resolve, reject) => {
      const transaction = database.transaction(STORE_NAME, "readonly");
      const request = transaction.objectStore(STORE_NAME).get(CACHE_KEY);
      request.onsuccess = () => {
        const record = validateRecord(request.result);
        resolve(record ? record.response : null);
      };
      request.onerror = () => reject(request.error ?? new Error("Could not read the local dataset catalog cache."));
      transaction.onabort = () => reject(transaction.error ?? new Error("The local dataset catalog cache read was canceled."));
    });
  } finally {
    database.close();
  }
}

/** Cache the API's current metadata-only catalog response; dataset contents are never stored here. */
export async function writeDatasetCatalogCache(response: DatasetListV2Response): Promise<void> {
  if (!response || !Array.isArray(response.datasets) || response.datasets.length > MAX_CATALOG_ENTRIES
    || response.total !== response.datasets.length || !response.datasets.every(isDatasetMeta)) {
    throw new Error("The registered dataset catalog response is invalid.");
  }
  const database = await openDatabase();
  try {
    await new Promise<void>((resolve, reject) => {
      const transaction = database.transaction(STORE_NAME, "readwrite");
      transaction.objectStore(STORE_NAME).put({
        key: CACHE_KEY,
        schema_version: CACHE_SCHEMA_VERSION,
        saved_at: Date.now(),
        response,
      } satisfies CatalogCacheRecord);
      transaction.oncomplete = () => resolve();
      transaction.onerror = () => reject(transaction.error ?? new Error("Could not save the local dataset catalog cache."));
      transaction.onabort = () => reject(transaction.error ?? new Error("The local dataset catalog cache write was canceled."));
    });
  } finally {
    database.close();
  }
}
