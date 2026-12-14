import type { DatasetDetailV2Response, DatasetListV2Response, DatasetMetaV2 } from "@confluence/api-core/client";

const DATABASE_NAME = "confluence-dataset-catalog";
const STORE_NAME = "catalog";
const CACHE_KEY = "registered-v2";
const CACHE_SCHEMA_VERSION = 1;
const MAX_CATALOG_ENTRIES = 500;
const MAX_CATALOG_CACHE_BYTES = 1024 * 1024;
const MAX_CACHE_AGE_MS = 30 * 24 * 60 * 60 * 1000;
const MAX_CACHED_DETAILS = 16;
const MAX_DETAIL_CACHE_BYTES = 256 * 1024;

interface CatalogCacheRecord {
  key: typeof CACHE_KEY;
  schema_version: typeof CACHE_SCHEMA_VERSION;
  saved_at: number;
  response: DatasetListV2Response;
}

interface DatasetDetailCacheRecord {
  key: string;
  schema_version: typeof CACHE_SCHEMA_VERSION;
  saved_at: number;
  response: DatasetDetailV2Response;
}

function openDatabase(): Promise<IDBDatabase> {
  if (typeof indexedDB === "undefined") return Promise.reject(new Error("IndexedDB is unavailable."));
  return new Promise((resolve, reject) => {
    const request = indexedDB.open(DATABASE_NAME, 1);
    let settled = false;
    const fail = (error: unknown) => {
      if (settled) return;
      settled = true;
      reject(error);
    };
    request.onupgradeneeded = () => {
      // A blocked open can settle as a rejection before another tab closes. If
      // the upgrade event arrives late, abort it rather than changing the DB
      // after the caller has already moved on.
      if (settled) {
        request.transaction?.abort();
        return;
      }
      if (!request.result.objectStoreNames.contains(STORE_NAME)) {
        request.result.createObjectStore(STORE_NAME, { keyPath: "key" });
      }
    };
    request.onsuccess = () => {
      const database = request.result;
      if (settled) {
        database.close();
        return;
      }
      settled = true;
      database.onversionchange = () => database.close();
      resolve(database);
    };
    request.onerror = () => fail(request.error ?? new Error("Could not open the local dataset catalog cache."));
    request.onblocked = () => fail(new Error("The local dataset catalog cache is blocked by another tab."));
  });
}

function isDatasetMeta(value: unknown): value is DatasetMetaV2 {
  if (!value || typeof value !== "object") return false;
  const entry = value as Partial<DatasetMetaV2>;
  return typeof entry.name === "string" && entry.name.length > 0 && entry.name.length <= 128
    && typeof entry.display_name === "string" && entry.display_name.length <= 256
    && typeof entry.description === "string" && entry.description.length <= 4096
    && typeof entry.story === "string" && entry.story.length <= 4096
    && typeof entry.source === "string" && entry.source.length <= 128
    && typeof entry.family === "string" && entry.family.length <= 128
    && typeof entry.category === "string" && entry.category.length <= 128
    && (entry.target_column === null || (typeof entry.target_column === "string" && entry.target_column.length <= 256))
    && Number.isSafeInteger(entry.n_rows) && (entry.n_rows as number) >= 0
    && Number.isSafeInteger(entry.n_features) && (entry.n_features as number) >= 0
    && (entry.n_classes === null || (Number.isSafeInteger(entry.n_classes) && (entry.n_classes as number) >= 0))
    && Array.isArray(entry.feature_names) && entry.feature_names.length <= 128
    && entry.feature_names.every((item) => typeof item === "string" && item.length <= 256)
    && Array.isArray(entry.feature_types) && entry.feature_types.length <= 128
    && entry.feature_types.every((item) => typeof item === "string" && item.length <= 128)
    && typeof entry.missing_values === "boolean" && typeof entry.difficulty === "string" && entry.difficulty.length <= 128
    && Array.isArray(entry.recommended_algorithms) && entry.recommended_algorithms.length <= 128
    && entry.recommended_algorithms.every((item) => typeof item === "string" && item.length <= 128)
    && Array.isArray(entry.tags) && entry.tags.length <= 128
    && entry.tags.every((item) => typeof item === "string" && item.length <= 128)
    && (entry.license === null || (typeof entry.license === "string" && entry.license.length <= 256))
    && ["unverified", "verified", "restricted", "not-applicable"].includes(String(entry.provenance_status))
    && [entry.source_url, entry.publisher, entry.source_version, entry.retrieved_at, entry.license_url,
      entry.attribution, entry.source_sha256, entry.derived_sha256, entry.preprocessing_notes]
      .every((item) => item === null || (typeof item === "string" && item.length <= 4096));
}

function isBoundedJson(value: unknown, maxBytes: number): boolean {
  return new TextEncoder().encode(JSON.stringify(value)).byteLength <= maxBytes;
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
    || record.response.total !== record.response.datasets.length
    || !isBoundedJson(record.response, MAX_CATALOG_CACHE_BYTES)) return null;
  return record as CatalogCacheRecord;
}

function validateDetailRecord(value: unknown, datasetName: string): DatasetDetailCacheRecord | null {
  if (!value || typeof value !== "object") return null;
  const record = value as Partial<DatasetDetailCacheRecord>;
  const now = Date.now();
  const expectedKey = `detail:${datasetName}`;
  if (record.key !== expectedKey || record.schema_version !== CACHE_SCHEMA_VERSION
    || !Number.isFinite(record.saved_at) || (record.saved_at as number) > now + 60_000
    || now - (record.saved_at as number) > MAX_CACHE_AGE_MS
    || !record.response || !isDatasetMeta(record.response.metadata)
    || record.response.metadata.name !== datasetName
    || !Array.isArray(record.response.sample) || record.response.sample.length < 1 || record.response.sample.length > 5
    || !record.response.sample.every((row) => Array.isArray(row)
      && row.length === record.response!.metadata.feature_names.length + 1
      && row.every((cell) => typeof cell === "string" && cell.length <= 256))) return null;
  if (!isBoundedJson(record.response, MAX_DETAIL_CACHE_BYTES)) return null;
  return record as DatasetDetailCacheRecord;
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
    || response.total !== response.datasets.length || !response.datasets.every(isDatasetMeta)
    || !isBoundedJson(response, MAX_CATALOG_CACHE_BYTES)) {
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

/** Read the five-row preview previously returned for one registered catalog entry. */
export async function readDatasetDetailCache(datasetName: string): Promise<DatasetDetailV2Response | null> {
  if (!/^[A-Za-z0-9_-]{1,128}$/.test(datasetName)) return null;
  const database = await openDatabase();
  try {
    return await new Promise((resolve, reject) => {
      const transaction = database.transaction(STORE_NAME, "readonly");
      const request = transaction.objectStore(STORE_NAME).get(`detail:${datasetName}`);
      request.onsuccess = () => {
        const record = validateDetailRecord(request.result, datasetName);
        resolve(record ? record.response : null);
      };
      request.onerror = () => reject(request.error ?? new Error("Could not read the local dataset preview cache."));
      transaction.onabort = () => reject(transaction.error ?? new Error("The local dataset preview cache read was canceled."));
    });
  } finally {
    database.close();
  }
}

/** Cache only the bounded sample rows returned by the registered dataset detail API. */
export async function writeDatasetDetailCache(response: DatasetDetailV2Response): Promise<void> {
  if (!response || !isDatasetMeta(response.metadata) || !/^[A-Za-z0-9_-]{1,128}$/.test(response.metadata.name)
    || !Array.isArray(response.sample) || response.sample.length < 1 || response.sample.length > 5
    || !response.sample.every((row) => Array.isArray(row)
      && row.length === response.metadata.feature_names.length + 1
      && row.every((cell) => typeof cell === "string" && cell.length <= 256))
    || !isBoundedJson(response, MAX_DETAIL_CACHE_BYTES)) {
    throw new Error("The registered dataset preview response exceeds its local cache contract.");
  }
  const database = await openDatabase();
  try {
    await new Promise<void>((resolve, reject) => {
      const transaction = database.transaction(STORE_NAME, "readwrite");
      const store = transaction.objectStore(STORE_NAME);
      const key = `detail:${response.metadata.name}`;
      const existingRequest = store.getAll();
      existingRequest.onsuccess = () => {
        const existingDetails = (existingRequest.result as Array<Partial<DatasetDetailCacheRecord>>)
          .filter((record) => typeof record.key === "string" && record.key.startsWith("detail:")
            && record.key !== key)
          .sort((left, right) => (Number.isFinite(left.saved_at) ? left.saved_at as number : -Infinity)
            - (Number.isFinite(right.saved_at) ? right.saved_at as number : -Infinity));
        const keep = new Set(existingDetails.slice(-(MAX_CACHED_DETAILS - 1)).map((record) => record.key));
        for (const record of existingDetails) {
          if (!keep.has(record.key)) store.delete(record.key!);
        }
        store.put({
          key,
          schema_version: CACHE_SCHEMA_VERSION,
          saved_at: Date.now(),
          response,
        } satisfies DatasetDetailCacheRecord);
      };
      existingRequest.onerror = () => reject(existingRequest.error ?? new Error("Could not inspect the local dataset preview cache."));
      transaction.oncomplete = () => resolve();
      transaction.onerror = () => reject(transaction.error ?? new Error("Could not save the local dataset preview cache."));
      transaction.onabort = () => reject(transaction.error ?? new Error("The local dataset preview cache write was canceled."));
    });
  } finally {
    database.close();
  }
}
