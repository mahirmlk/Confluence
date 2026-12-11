/* Cache only the pinned Pyodide runtime and packages used by the fixed local worker. */
const PYODIDE_VERSION = "0.27.7";
const ASSET_PREFIX = `/pyodide/v${PYODIDE_VERSION}/full/`;
const UPSTREAM_PREFIX = `https://cdn.jsdelivr.net/pyodide/v${PYODIDE_VERSION}/full/`;
const CORE_WHEEL_PATH = "/ml-core/v0.1.70/confluence_ml_core-0.1.70-py3-none-any.whl";
const CLASSICAL_ML_VALIDATOR_PATH = "/workers/classical-ml-workspace-validator.js";
const COMPUTE_WORKER_PATH = "/workers/ml-core.worker.js";
const COMPUTE_WORKER_SHA256 = "d70189762ac3b93e15f4c53ce6eb0979afbb6f07b778fcee7232c75cd2cfbe12";
const MAX_COMPUTE_WORKER_BYTES = 256 * 1024;
const VALIDATOR_CACHE_VERSION = "fe5fa895ba37165ac0187db3417408501b025b0b492a6f4430ba3773ab4ee119";
const CACHE_NAME = `confluence-local-runtime-pyodide-${PYODIDE_VERSION}-core-0.1.70`;
const COMPUTE_WORKER_CACHE_NAME = `confluence-local-runtime-worker-${COMPUTE_WORKER_SHA256}`;
const VALIDATOR_CACHE_NAME = `confluence-local-validator-${VALIDATOR_CACHE_VERSION}`;
const ASSET_PATH = /^[A-Za-z0-9][A-Za-z0-9._/-]{0,240}$/;

async function verifyPinnedComputeWorker(response) {
  if (!response.ok || response.type === "opaque") throw new Error("The local compute worker entry could not be cached.");
  const declaredLength = Number(response.headers.get("content-length"));
  if (Number.isFinite(declaredLength) && declaredLength > MAX_COMPUTE_WORKER_BYTES) {
    throw new Error("The local compute worker entry exceeds its size limit.");
  }
  const bytes = await response.clone().arrayBuffer();
  if (bytes.byteLength > MAX_COMPUTE_WORKER_BYTES) throw new Error("The local compute worker entry exceeds its size limit.");
  const digest = await crypto.subtle.digest("SHA-256", bytes);
  const actualHash = Array.from(new Uint8Array(digest), (byte) => byte.toString(16).padStart(2, "0")).join("");
  if (actualHash !== COMPUTE_WORKER_SHA256) throw new Error("The local compute worker entry did not match its pinned version.");
  return response;
}

async function cachePinnedComputeWorker(cache) {
  const response = await fetch(COMPUTE_WORKER_PATH, { credentials: "same-origin", cache: "reload" });
  await verifyPinnedComputeWorker(response);
  await cache.put(COMPUTE_WORKER_PATH, response);
}

self.addEventListener("install", (event) => {
  event.waitUntil((async () => {
    // The fixed compute worker imports this file before it can validate or run.
    // Do not activate this cache worker unless that offline dependency is stored.
    // A failed install leaves the previous worker active and online requests still work.
    const validatorCache = await caches.open(VALIDATOR_CACHE_NAME);
    await validatorCache.add(CLASSICAL_ML_VALIDATOR_PATH);
    const computeWorkerCache = await caches.open(COMPUTE_WORKER_CACHE_NAME);
    await cachePinnedComputeWorker(computeWorkerCache);
    await self.skipWaiting();
  })());
});

self.addEventListener("activate", (event) => {
  event.waitUntil((async () => {
    const names = await caches.keys();
    await Promise.all(names
      .filter((name) => (name.startsWith("confluence-local-runtime-pyodide-") && name !== CACHE_NAME)
        || (name.startsWith("confluence-local-runtime-worker-") && name !== COMPUTE_WORKER_CACHE_NAME)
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
      && requestUrl.pathname !== CLASSICAL_ML_VALIDATOR_PATH
      && requestUrl.pathname !== COMPUTE_WORKER_PATH)) return;

  const isCoreWheel = requestUrl.pathname === CORE_WHEEL_PATH;
  const isValidator = requestUrl.pathname === CLASSICAL_ML_VALIDATOR_PATH;
  const isComputeWorker = requestUrl.pathname === COMPUTE_WORKER_PATH;
  const isPinnedSameOriginAsset = isCoreWheel || isValidator || isComputeWorker;
  const relativePath = isPinnedSameOriginAsset ? null : requestUrl.pathname.slice(ASSET_PREFIX.length);
  if (!isPinnedSameOriginAsset && (!relativePath || relativePath.split("/").some((part) => !part || part === "." || part === "..")
    || !ASSET_PATH.test(relativePath))) return;

  event.respondWith((async () => {
    let cache;
    let cached;
    try {
      cache = await caches.open(isComputeWorker ? COMPUTE_WORKER_CACHE_NAME : isValidator ? VALIDATOR_CACHE_NAME : CACHE_NAME);
      cached = await cache.match(event.request);
    } catch {
      // Cache Storage can be denied or exhausted; online local compute still works.
    }
    if (cached) return cached;

    const upstreamUrl = isPinnedSameOriginAsset ? event.request : `${UPSTREAM_PREFIX}${relativePath}`;
    let response = isPinnedSameOriginAsset
      ? await fetch(upstreamUrl, { credentials: "same-origin", cache: "force-cache" })
      : await fetch(upstreamUrl, { credentials: "omit", mode: "cors", cache: "no-cache" });
    if (!response.ok || response.type === "opaque") return response;
    if (isComputeWorker) {
      try {
        response = await verifyPinnedComputeWorker(response);
      } catch {
        return new Response("The local compute worker failed its pinned integrity check.", {
          status: 502,
          headers: { "Content-Type": "text/plain; charset=utf-8", "Cache-Control": "no-store" },
        });
      }
    }
    try {
      if (cache) await cache.put(event.request, response.clone());
    } catch {
      // Quota/private-mode failures must not prevent an online local computation.
    }
    return response;
  })());
});
