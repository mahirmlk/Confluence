import test from "node:test";
import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";

const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "../..");
const source = fs.readFileSync(path.join(root, "../packages/storage-core/src/cloud-sync.ts"), "utf8");

test("cloud experiment metadata API is explicit, bounded, revision-aware, and excludes run payloads", () => {
  assert.match(source, /interface CloudExperimentManifest/u);
  assert.match(source, /parseCloudExperimentList\(await cloudRequest<unknown>/u);
  assert.match(source, /hasOnlyKeys\(value, CLOUD_EXPERIMENT_KEYS\)/u);
  assert.match(source, /MAX_CLOUD_EXPERIMENT_PAGES = 100/u);
  assert.match(source, /MAX_CLOUD_EXPERIMENTS = 5000/u);
  assert.match(source, /value\.nextCursor\.length >= 1 && value\.nextCursor\.length <= 128/u);
  assert.match(source, /new URLSearchParams\(\{ projectId, limit: "50" \}\)/u);
  assert.match(source, /experiment\.project_id !== projectId/u);
  assert.match(source, /syncCloudExperimentMetadata/u);
  assert.match(source, /expected_revision: expectedRevision/u);
  assert.match(source, /method: "PUT"/u);
  assert.match(source, /deleteCloudExperimentMetadata/u);
  assert.match(source, /expectedRevision: String\(expectedRevision\)/u);
  assert.match(source, /deleted_at: string \| null/u);
  assert.match(source, /module_id: "classical-ml-workspace"/u);
  assert.match(source, /value\.module_id === "classical-ml-workspace"/u);
});
