/* Cache only the pinned Pyodide runtime and packages used by the fixed local worker. */
const PYODIDE_VERSION = "0.27.7";
const ASSET_PREFIX = `/pyodide/v${PYODIDE_VERSION}/full/`;
const UPSTREAM_PREFIX = `https://cdn.jsdelivr.net/pyodide/v${PYODIDE_VERSION}/full/`;
const CORE_WHEEL_PATH = "/ml-core/v0.1.61/confluence_ml_core-0.1.61-py3-none-any.whl";
const CLASSICAL_ML_VALIDATOR_PATH = "/workers/classical-ml-workspace-validator.js";
const VALIDATOR_CACHE_VERSION = "f34ec6e0332456f28fb43926cf196c16f52e37d6bc1cbe564ef5bfe70f485e44";
const CACHE_NAME = `confluence-local-runtime-pyodide-${PYODIDE_VERSION}-core-0.1.61`;
const VALIDATOR_CACHE_NAME = `confluence-local-validator-${VALIDATOR_CACHE_VERSION}`;
const ASSET_PATH = /^[A-Za-z0-9][A-Za-z0-9._/-]{0,240}$/;

self.addEventListener("install", (event) => {
  event.waitUntil((async () => {
    // The fixed compute worker imports this file before it can validate or run.
    // Do not activate this cache worker unless that offline dependency is stored.
    // A failed install leaves the previous worker active and online requests still work.
    const validatorCache = await caches.open(VALIDATOR_CACHE_NAME);
    await validatorCache.add(CLASSICAL_ML_VALIDATOR_PATH);
    await self.skipWaiting();
  })());
});

self.addEventListener("activate", (event) => {
  event.waitUntil((async () => {
    const names = await caches.keys();
    await Promise.all(names
      .filter((name) => (name.startsWith("confluence-local-runtime-") && name !== CACHE_NAME)
        || (name.startsWith("confluence-local-validator-") && name !== VALIDATOR_CACHE_NAME))
      .map((name) => caches.delete(name)));
    await self.clients.claim();
  })());
});

self.addEventListener("fetch", (event) => {
  const requestUrl = new URL(event.request.url);
  if (event.request.method !== "GET" || requestUrl.origin !== self.location.origin
    || requestUrl.search || (!requestUrl.pathname.startsWith(ASSET_PREFIX)
      && requestUrl.pathname !== CORE_WHEEL_PATH
      && requestUrl.pathname !== CLASSICAL_ML_VALIDATOR_PATH)) return;

  const isCoreWheel = requestUrl.pathname === CORE_WHEEL_PATH;
  const isValidator = requestUrl.pathname === CLASSICAL_ML_VALIDATOR_PATH;
  const relativePath = isCoreWheel || isValidator ? null : requestUrl.pathname.slice(ASSET_PREFIX.length);
  if (!isCoreWheel && !isValidator && (!relativePath || relativePath.split("/").some((part) => !part || part === "." || part === "..")
    || !ASSET_PATH.test(relativePath))) return;

  event.respondWith((async () => {
    let cache;
    let cached;
    try {
      cache = await caches.open(isValidator ? VALIDATOR_CACHE_NAME : CACHE_NAME);
      cached = await cache.match(event.request);
    } catch {
      // Cache Storage can be denied or exhausted; online local compute still works.
    }
    if (cached) return cached;

    const upstreamUrl = isCoreWheel || isValidator ? event.request : `${UPSTREAM_PREFIX}${relativePath}`;
    const response = isCoreWheel || isValidator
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
