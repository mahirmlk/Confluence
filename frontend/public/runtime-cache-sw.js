/* Cache only the pinned Pyodide runtime and packages used by the fixed local worker. */
const PYODIDE_VERSION = "0.27.7";
const ASSET_PREFIX = `/pyodide/v${PYODIDE_VERSION}/full/`;
const UPSTREAM_PREFIX = `https://cdn.jsdelivr.net/pyodide/v${PYODIDE_VERSION}/full/`;
const CORE_WHEEL_PATH = "/ml-core/v0.1.42/confluence_ml_core-0.1.42-py3-none-any.whl";
const CACHE_NAME = `confluence-local-runtime-pyodide-${PYODIDE_VERSION}-core-0.1.42`;
const ASSET_PATH = /^[A-Za-z0-9][A-Za-z0-9._/-]{0,240}$/;

self.addEventListener("install", (event) => {
  event.waitUntil(self.skipWaiting());
});

self.addEventListener("activate", (event) => {
  event.waitUntil((async () => {
    const names = await caches.keys();
    await Promise.all(names
      .filter((name) => name.startsWith("confluence-local-runtime-") && name !== CACHE_NAME)
      .map((name) => caches.delete(name)));
    await self.clients.claim();
  })());
});

self.addEventListener("fetch", (event) => {
  const requestUrl = new URL(event.request.url);
  if (event.request.method !== "GET" || requestUrl.origin !== self.location.origin
    || requestUrl.search || (!requestUrl.pathname.startsWith(ASSET_PREFIX) && requestUrl.pathname !== CORE_WHEEL_PATH)) return;

  const isCoreWheel = requestUrl.pathname === CORE_WHEEL_PATH;
  const relativePath = isCoreWheel ? null : requestUrl.pathname.slice(ASSET_PREFIX.length);
  if (!isCoreWheel && (!relativePath || relativePath.split("/").some((part) => !part || part === "." || part === "..")
    || !ASSET_PATH.test(relativePath))) return;

  event.respondWith((async () => {
    let cache;
    let cached;
    try {
      cache = await caches.open(CACHE_NAME);
      cached = await cache.match(event.request);
    } catch {
      // Cache Storage can be denied or exhausted; online local compute still works.
    }
    if (cached) return cached;

    const upstreamUrl = isCoreWheel ? event.request : `${UPSTREAM_PREFIX}${relativePath}`;
    const response = isCoreWheel
      ? await fetch(upstreamUrl, { credentials: "same-origin", cache: "force-cache" })
      : await fetch(upstreamUrl, { credentials: "omit", mode: "cors", cache: "no-cache" });
    if (!response.ok || response.type === "opaque") return response;
    try {
      if (cache) await cache.put(event.request, response.clone());
    } catch {
      // Quota/private-mode failures must not prevent an online local computation.
    }
    return response;
  })());
});
