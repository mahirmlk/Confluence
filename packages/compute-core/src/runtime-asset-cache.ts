const CACHE_WORKER_URL = "/runtime-cache-sw.js";
const RUNTIME_CACHE_PREFIX = "confluence-local-runtime-";

/** Remove only versioned Pyodide caches; guest runs and other origin caches are untouched. */
export async function clearRuntimeAssetCache(): Promise<{ supported: boolean; found: number; removed: number }> {
  if (typeof caches === "undefined") return { supported: false, found: 0, removed: 0 };
  const names = await caches.keys();
  const runtimeNames = names.filter((name) => name.startsWith(RUNTIME_CACHE_PREFIX));
  const outcomes = await Promise.all(runtimeNames.map((name) => caches.delete(name)));
  return { supported: true, found: runtimeNames.length, removed: outcomes.filter(Boolean).length };
}

async function waitWithin<T>(promise: Promise<T>, timeoutMs: number): Promise<T | null> {
  let timer: number | undefined;
  try {
    return await Promise.race([
      promise,
      new Promise<null>((resolve) => { timer = window.setTimeout(() => resolve(null), timeoutMs); }),
    ]);
  } finally {
    if (timer !== undefined) window.clearTimeout(timer);
  }
}

/**
 * Install the versioned same-origin runtime asset cache before creating Pyodide's
 * worker. The service worker fetches allowlisted assets from the pinned upstream
 * only on a cache miss; once fetched, they can be reused without a network.
 */
export async function prepareRuntimeAssetCache(): Promise<boolean> {
  if (typeof navigator === "undefined" || !("serviceWorker" in navigator)) return false;

  try {
    const registration = await waitWithin(
      navigator.serviceWorker.register(CACHE_WORKER_URL, { scope: "/", updateViaCache: "none" }),
      1500,
    );
    if (!registration) return false;
    const ready = await waitWithin(navigator.serviceWorker.ready, 1500);
    if (!ready) return false;
    if (navigator.serviceWorker.controller) return true;

    return await new Promise<boolean>((resolve) => {
      const timeout = window.setTimeout(() => finish(false), 1500);
      const finish = (controlled: boolean) => {
        window.clearTimeout(timeout);
        navigator.serviceWorker.removeEventListener("controllerchange", onControllerChange);
        resolve(controlled);
      };
      const onControllerChange = () => finish(Boolean(navigator.serviceWorker.controller));
      navigator.serviceWorker.addEventListener("controllerchange", onControllerChange);
      if (navigator.serviceWorker.controller) finish(true);
    });
  } catch {
    // The worker keeps the pinned CDN path as a fallback when SW/cache access is
    // unavailable (private mode, unsupported browser, or registration failure).
    return false;
  }
}
