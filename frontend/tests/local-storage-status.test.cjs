const test = require("node:test");
const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");

const read = (file) => fs.readFileSync(path.join(__dirname, file), "utf8");
const component = read("../src/components/workspace/LocalStorageStatus.tsx");
const workspace = read("../src/components/workspace/GuestRunWorkspace.tsx");
const runtimeCache = read("../../packages/compute-core/src/runtime-asset-cache.ts");

test("local storage status reports approximate origin usage and never requests persistence automatically", () => {
  assert.match(component, /storage\.estimate\(\)/);
  assert.match(component, /This browser estimates \$\{formatBytes\(summary\.usage\)\} used of \$\{formatBytes\(summary\.quota\)\} for this origin/u);
  assert.match(component, /estimate can include other Confluence data and may be approximate/u);
  assert.match(component, /Browser storage can be cleared or evicted/u);
  assert.equal((component.match(/navigator\.storage\.persist\(\)/gu) ?? []).length, 1);
  assert.match(component, /onClick=\{\(\) => void requestPersistence\(\)\}/u);
  assert.match(component, /Ask browser to reduce automatic eviction/u);
  assert.doesNotMatch(component, /fetch\(|sendBeacon|XMLHttpRequest/u);
});

test("the storage controls are in the local guest workspace beside export and clear actions", () => {
  assert.match(workspace, /import \{ LocalStorageStatus \} from "\.\/LocalStorageStatus"/u);
  assert.match(workspace, /<LocalStorageStatus \/>/u);
  assert.match(workspace, /Clear local runs, experiments, and drafts/u);
  assert.match(workspace, /Reset all local guest data/u);
  assert.match(workspace, /clearGuestWorkspace\(\)/u);
  assert.match(workspace, /Existing private cloud copies and exported files will not be affected/u);
  assert.match(workspace, /Export .* as JSON/u);
});

test("runtime cache removal is scoped to Confluence Pyodide assets and preserves guest data", () => {
  assert.match(runtimeCache, /RUNTIME_CACHE_PREFIX = "confluence-local-runtime-"/u);
  assert.match(runtimeCache, /names\.filter\(\(name\) => name\.startsWith\(RUNTIME_CACHE_PREFIX\)\)/u);
  assert.match(runtimeCache, /caches\.delete\(name\)/u);
  assert.doesNotMatch(runtimeCache, /caches\.delete\(\s*\)/u);
  assert.match(component, /clearRuntimeAssetCache/u);
  assert.match(component, /Remove cached local Python runtime/u);
  assert.match(component, /versioned Pyodide assets and local compute worker entry cache/u);
  assert.match(component, /does not clear saved runs or drafts/u);
  assert.match(component, /next local run may need to download pinned assets again/u);
  assert.doesNotMatch(component, /indexedDB\.deleteDatabase|fetch\(|sendBeacon/u);
});
