const test = require("node:test");
const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const crypto = require("node:crypto");

const read = (file) => fs.readFileSync(path.join(__dirname, file), "utf8");
const serviceWorker = read("../public/runtime-cache-sw.js");
const worker = read("../public/workers/ml-core.worker.js");
const client = read("../src/lib/compute/local-ml.ts");
const cacheHelper = read("../src/lib/compute/runtime-asset-cache.ts");
const validator = fs.readFileSync(path.join(__dirname, "../../packages/module-registry/classical-ml-workspace-validator.cjs"));
const validatorHash = crypto.createHash("sha256").update(validator).digest("hex");

test("runtime asset cache is pinned to Pyodide and the versioned shared core wheel", () => {
  assert.match(serviceWorker, /PYODIDE_VERSION = "0\.27\.7"/);
  assert.match(serviceWorker, /CORE_WHEEL_PATH = "\/ml-core\/v0\.1\.61\/confluence_ml_core-0\.1\.61-py3-none-any\.whl"/);
  assert.match(worker, /MAX_CORE_WHEEL_BYTES = 128 \* 1024/u);
  assert.match(worker, /readBoundedResponse\(wheelResponse, MAX_CORE_WHEEL_BYTES\)/u);
  assert.match(serviceWorker, /CLASSICAL_ML_VALIDATOR_PATH = "\/workers\/classical-ml-workspace-validator\.js"/);
  assert.ok(serviceWorker.includes(`const VALIDATOR_CACHE_VERSION = "${validatorHash}";`));
  assert.match(serviceWorker, /await validatorCache\.add\(CLASSICAL_ML_VALIDATOR_PATH\)/);
  assert.match(serviceWorker, /Do not activate this cache worker unless that offline dependency is stored/);
  assert.match(serviceWorker, /requestUrl\.origin !== self\.location\.origin/);
  assert.match(serviceWorker, /ASSET_PATH = \//);
  assert.match(serviceWorker, /if \(cached\) return cached/);
  assert.match(serviceWorker, /cdn\.jsdelivr\.net\/pyodide\/v\$\{PYODIDE_VERSION\}\/full/);
  assert.match(serviceWorker, /cache\.match\(event\.request\)/);
  assert.match(serviceWorker, /cache\.put\(event\.request, response\.clone\(\)\)/);
  assert.match(serviceWorker, /Cache Storage can be denied or exhausted/);
  assert.match(serviceWorker, /if \(cache\) await cache\.put/);
  assert.match(serviceWorker, /confluence-local-runtime-pyodide-\$\{PYODIDE_VERSION\}-core-0\.1\.61/);
  assert.match(serviceWorker, /name\.startsWith\("confluence-local-runtime-"\)/);
  assert.match(serviceWorker, /const CACHE_NAME = `confluence-local-runtime-pyodide-\$\{PYODIDE_VERSION\}-core-0\.1\.61`/);
  assert.match(serviceWorker, /const VALIDATOR_CACHE_NAME = `confluence-local-validator-\$\{VALIDATOR_CACHE_VERSION\}`/);
  assert.match(serviceWorker, /caches\.open\(isValidator \? VALIDATOR_CACHE_NAME : CACHE_NAME\)/);
  assert.match(serviceWorker, /response\.type === "opaque"/);
  assert.match(serviceWorker, /isCoreWheel \|\| isValidator\s*\? await fetch\(upstreamUrl, \{ credentials: "same-origin", cache: "force-cache" \}\)/);
});

test("local compute waits briefly for the cache controller and retains an online fallback", () => {
  assert.match(cacheHelper, /navigator\.serviceWorker\.register\(CACHE_WORKER_URL, \{ scope: "\/"/);
  assert.match(cacheHelper, /navigator\.serviceWorker\.ready/);
  assert.match(cacheHelper, /setTimeout\(\(\) => finish\(false\), 1500\)/);
  assert.match(cacheHelper, /waitWithin\(navigator\.serviceWorker\.ready, 1500\)/);
  assert.match(cacheHelper, /return false;/);
  assert.match(client, /prepareRuntimeAssetCache\(\)/);
  assert.match(client, /const offlineCacheReady = await prepareRuntimeAssetCache\(\)/);
  assert.match(client, /Browser-managed runtime cache is ready; cached assets may support offline startup after the full runtime has been fetched/u);
  assert.match(client, /Browser-managed runtime cache is unavailable; local computation may need network access to fetch pinned runtime assets/u);
  assert.ok(client.indexOf("await prepareRuntimeAssetCache()") < client.indexOf("this.getWorker().postMessage"));
});

test("Pyodide uses a same-origin versioned asset path with the pinned CDN fallback", () => {
  assert.match(worker, /const INDEX_URL = new URL\(`\/pyodide\/v\$\{PYODIDE_VERSION\}\/full\/`, self\.location\.origin\)\.href/);
  assert.match(worker, /const UPSTREAM_INDEX_URL = `https:\/\/cdn\.jsdelivr\.net\/pyodide\/v\$\{PYODIDE_VERSION\}\/full\/`/);
  assert.match(worker, /importScripts\(`\$\{INDEX_URL\}pyodide\.js`\)/);
  assert.match(worker, /importScripts\(`\$\{UPSTREAM_INDEX_URL\}pyodide\.js`\)/);
  assert.match(worker, /loadPyodide\(\{ indexURL: INDEX_URL \}\)/);
  assert.match(worker, /loadPyodide\(\{ indexURL: UPSTREAM_INDEX_URL \}\)/);
});
