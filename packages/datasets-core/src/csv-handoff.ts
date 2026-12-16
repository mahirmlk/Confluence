const DATABASE_NAME = "confluence-local-csv-handoff";
const STORE_NAME = "handoff";
const HANDOFF_KEY = "pending";
const HANDOFF_TTL_MS = 15 * 60 * 1000;
const MAX_FILE_BYTES = 10 * 1024 * 1024;
const ACCEPTED_MIME = new Set(["", "text/csv", "application/csv", "application/vnd.ms-excel", "text/plain", "text/tab-separated-values", "application/json", "text/json"]);
const ACCEPTED_EXTENSIONS = new Set(["csv", "tsv", "txt", "json"]);
let expiryCleanupTimer: number | null = null;

interface HandoffRecord {
  key: typeof HANDOFF_KEY;
  blob: Blob;
  fileName: string;
  mimeType: string;
  targetName: string;
  featureNames: string[];
  expiresAt: number;
}

function openDatabase(): Promise<IDBDatabase> {
  if (typeof indexedDB === "undefined") return Promise.reject(new Error("This browser does not support local dataset handoff storage."));
  return new Promise((resolve, reject) => {
    const request = indexedDB.open(DATABASE_NAME, 1);
    request.onupgradeneeded = () => request.result.createObjectStore(STORE_NAME, { keyPath: "key" });
    request.onsuccess = () => {
      const database = request.result;
      pruneExpiredHandoff(database).then(() => resolve(database), (error: unknown) => {
        database.close();
        reject(error instanceof Error ? error : new Error("Could not clean up an expired local dataset handoff."));
      });
    };
    request.onerror = () => reject(request.error ?? new Error("Could not open local handoff storage."));
    request.onblocked = () => reject(new Error("Local handoff storage is blocked by another open database connection."));
  });
}

/** Prune expired or unversioned pending blobs whenever this local store is opened. */
function pruneExpiredHandoff(database: IDBDatabase): Promise<void> {
  return new Promise((resolve, reject) => {
    const transaction = database.transaction(STORE_NAME, "readwrite");
    const store = transaction.objectStore(STORE_NAME);
    const request = store.get(HANDOFF_KEY);
    request.onsuccess = () => {
      const record = request.result as Partial<HandoffRecord> | undefined;
      if (record !== undefined && (!record || typeof record !== "object" || Array.isArray(record)
        || !Number.isFinite(record.expiresAt) || (record.expiresAt as number) <= Date.now())) {
        store.delete(HANDOFF_KEY);
      } else if (record && typeof record.expiresAt === "number") {
        scheduleExpiryCleanup(record.expiresAt);
      }
    };
    request.onerror = () => reject(request.error ?? new Error("Could not inspect the local dataset handoff expiry."));
    transaction.oncomplete = () => resolve();
    transaction.onerror = () => reject(transaction.error ?? new Error("Could not clean up an expired local dataset handoff."));
    transaction.onabort = () => reject(transaction.error ?? new Error("The local dataset handoff cleanup was canceled."));
  });
}

/** Clean this one handoff once it expires; store-open cleanup covers closed/suspended tabs. */
function scheduleExpiryCleanup(expiresAt: number): void {
  if (typeof window === "undefined" || typeof window.setTimeout !== "function") return;
  if (expiryCleanupTimer !== null) window.clearTimeout(expiryCleanupTimer);
  expiryCleanupTimer = window.setTimeout(() => {
    expiryCleanupTimer = null;
    void openDatabase().then((database) => database.close()).catch(() => undefined);
  }, Math.max(0, expiresAt - Date.now()));
}

function cancelExpiryCleanup(): void {
  if (typeof window !== "undefined" && expiryCleanupTimer !== null) window.clearTimeout(expiryCleanupTimer);
  expiryCleanupTimer = null;
}

function validateFile(file: File) {
  const extension = file.name.toLowerCase().split(".").at(-1);
  if (!extension || !ACCEPTED_EXTENSIONS.has(extension) || !ACCEPTED_MIME.has(file.type.toLowerCase())) {
    throw new Error("Only a CSV, TSV, delimited TXT or row-object JSON file with an accepted browser MIME type can be handed to a lab.");
  }
  if (file.size < 1 || file.size > MAX_FILE_BYTES) throw new Error("The local dataset handoff must be between 1 byte and 10 MiB.");
}

/** Store a user-requested, short-lived, same-origin local transfer. No server or provider is contacted. */
export async function saveCsvHandoff(file: File, targetName: string, featureNames: string[]): Promise<void> {
  validateFile(file);
  if (!targetName || targetName.length > 128) throw new Error("Choose a target column before continuing to the ML lab.");
  if (!Array.isArray(featureNames) || featureNames.length < 2 || featureNames.length > 10
    || featureNames.some((name) => typeof name !== "string" || name.length < 1 || name.length > 128 || name === targetName)
    || new Set(featureNames).size !== featureNames.length) {
    throw new Error("Choose 2–10 distinct numeric feature columns that do not include the target.");
  }
  const database = await openDatabase();
  const expiresAt = Date.now() + HANDOFF_TTL_MS;
  try {
    await new Promise<void>((resolve, reject) => {
      const transaction = database.transaction(STORE_NAME, "readwrite");
      transaction.objectStore(STORE_NAME).put({
        key: HANDOFF_KEY,
        blob: file.slice(0, file.size, file.type),
        fileName: file.name,
        mimeType: file.type,
        targetName,
        featureNames: [...featureNames],
        expiresAt,
      } satisfies HandoffRecord);
      transaction.oncomplete = () => resolve();
      transaction.onerror = () => reject(transaction.error ?? new Error("Could not save the local CSV handoff."));
      transaction.onabort = () => reject(transaction.error ?? new Error("The local CSV handoff was canceled."));
    });
    scheduleExpiryCleanup(expiresAt);
  } finally {
    database.close();
  }
}

/** Remove any stale or pending transfer when the user replaces or clears a profile. */
export async function clearCsvHandoff(): Promise<void> {
  const database = await openDatabase();
  try {
    await new Promise<void>((resolve, reject) => {
      const transaction = database.transaction(STORE_NAME, "readwrite");
      transaction.objectStore(STORE_NAME).delete(HANDOFF_KEY);
      transaction.oncomplete = () => resolve();
      transaction.onerror = () => reject(transaction.error ?? new Error("Could not clear the local CSV handoff."));
      transaction.onabort = () => reject(transaction.error ?? new Error("The local CSV handoff clear was canceled."));
    });
    cancelExpiryCleanup();
  } finally {
    database.close();
  }
}

/** Consume and delete the one-time record; expired or malformed payloads are discarded. */
export async function consumeCsvHandoff(): Promise<{ file: File; targetName: string; featureNames: string[] } | null> {
  const database = await openDatabase();
  try {
    const record = await new Promise<HandoffRecord | undefined>((resolve, reject) => {
      const transaction = database.transaction(STORE_NAME, "readwrite");
      const store = transaction.objectStore(STORE_NAME);
      const request = store.get(HANDOFF_KEY);
      let result: HandoffRecord | undefined;
      request.onsuccess = () => {
        result = request.result as HandoffRecord | undefined;
        store.delete(HANDOFF_KEY);
      };
      transaction.oncomplete = () => resolve(result);
      transaction.onerror = () => reject(transaction.error ?? new Error("Could not read the local CSV handoff."));
      transaction.onabort = () => reject(transaction.error ?? new Error("The local CSV handoff could not be consumed."));
    });
    cancelExpiryCleanup();
    if (!record || !Number.isFinite(record.expiresAt) || record.expiresAt < Date.now() || !(record.blob instanceof Blob)
      || record.blob.size < 1 || record.blob.size > MAX_FILE_BYTES
      || typeof record.fileName !== "string" || !ACCEPTED_EXTENSIONS.has(record.fileName.toLowerCase().split(".").at(-1) ?? "")
      || typeof record.targetName !== "string" || record.targetName.length < 1 || record.targetName.length > 128
      || !Array.isArray(record.featureNames) || record.featureNames.length < 2 || record.featureNames.length > 10
      || record.featureNames.some((name) => typeof name !== "string" || name.length < 1 || name.length > 128 || name === record.targetName)
      || new Set(record.featureNames).size !== record.featureNames.length
      || typeof record.mimeType !== "string" || !ACCEPTED_MIME.has(record.mimeType.toLowerCase())) return null;
    return { file: new File([record.blob], record.fileName, { type: record.mimeType }), targetName: record.targetName, featureNames: [...record.featureNames] };
  } finally {
    database.close();
  }
}
