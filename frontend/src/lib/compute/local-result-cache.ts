/**
 * Bump this revision whenever a fixed worker command changes its result semantics.
 * The cache is session-local and private; it never writes experiment data to disk.
 */
export const LOCAL_RESULT_CACHE_REVISION = "worker-ml-core-0.1.68-r1";

export const LOCAL_RESULT_CACHE_LIMITS = {
  entries: 16,
  entryBytes: 2 * 1024 * 1024,
  totalBytes: 8 * 1024 * 1024,
} as const;

function stableValue(value: unknown): unknown {
  if (Array.isArray(value)) return value.map(stableValue);
  if (typeof value === "object" && value !== null) {
    return Object.fromEntries(Object.keys(value).sort().map((key) => [key, stableValue((value as Record<string, unknown>)[key])]));
  }
  return value;
}

/** Build a content address from the complete validated fixed-command request. */
export async function localResultCacheKey(request: unknown, scope: string): Promise<string | null> {
  try {
    if (!globalThis.crypto?.subtle || typeof TextEncoder === "undefined") return null;
    const serialized = JSON.stringify({ scope, request: stableValue(request) });
    if (typeof serialized !== "string") return null;
    const digest = await globalThis.crypto.subtle.digest("SHA-256", new TextEncoder().encode(serialized));
    const hex = [...new Uint8Array(digest)].map((byte) => byte.toString(16).padStart(2, "0")).join("");
    return `${scope}:${hex}`;
  } catch {
    // Caching is an optimization only. Unsupported or non-serializable requests
    // continue through the normal worker validation path.
    return null;
  }
}

function cloneJsonValue<T>(value: T): T {
  return JSON.parse(JSON.stringify(value)) as T;
}

/** Small, byte-bounded LRU for deterministic results in one browser session. */
export class LocalResultCache<T> {
  private entries = new Map<string, { value: T; bytes: number }>();
  private totalBytes = 0;

  get(key: string): T | null {
    const entry = this.entries.get(key);
    if (!entry) return null;
    this.entries.delete(key);
    this.entries.set(key, entry);
    try { return cloneJsonValue(entry.value); } catch {
      this.remove(key, entry);
      return null;
    }
  }

  set(key: string, value: T): boolean {
    let serialized: string;
    let bytes: number;
    try {
      serialized = JSON.stringify(value);
      if (typeof serialized !== "string") return false;
      bytes = new TextEncoder().encode(serialized).byteLength;
    } catch { return false; }
    if (bytes > LOCAL_RESULT_CACHE_LIMITS.entryBytes || bytes > LOCAL_RESULT_CACHE_LIMITS.totalBytes) return false;

    const existing = this.entries.get(key);
    if (existing) this.remove(key, existing);
    while (this.entries.size >= LOCAL_RESULT_CACHE_LIMITS.entries || this.totalBytes + bytes > LOCAL_RESULT_CACHE_LIMITS.totalBytes) {
      const oldest = this.entries.entries().next().value as [string, { value: T; bytes: number }] | undefined;
      if (!oldest) break;
      this.remove(oldest[0], oldest[1]);
    }
    try {
      this.entries.set(key, { value: JSON.parse(serialized) as T, bytes });
      this.totalBytes += bytes;
      return true;
    } catch { return false; }
  }

  clear(): void {
    this.entries.clear();
    this.totalBytes = 0;
  }

  private remove(key: string, entry: { value: T; bytes: number }): void {
    if (this.entries.delete(key)) this.totalBytes = Math.max(0, this.totalBytes - entry.bytes);
  }
}
