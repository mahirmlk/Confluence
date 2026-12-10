import test from "node:test";
import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";

const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "../..");
const source = fs.readFileSync(path.join(root, "src/components/workspace/GuestRunWorkspace.tsx"), "utf8");
const cloudClient = fs.readFileSync(path.join(root, "src/lib/workspace/cloud-sync.ts"), "utf8");

test("cloud experiment controls keep metadata sync explicit, revision-aware, and separate from run payloads", () => {
  assert.match(source, /cloudExperimentMetadataEnabled/);
  assert.match(source, /capabilities\.experimentMetadata === "configured-private-metadata"/);
  assert.match(source, /selectedCloudProject\.id === projectId && projectId !== DEFAULT_GUEST_PROJECT_ID/);
  assert.match(source, /onClick=\{\(\) => void syncExperimentMetadata\(experiment\)\}/);
  assert.match(source, /syncCloudExperimentMetadata\(experiment, experiment\.cloud_revision \?\? null\)/);
  assert.match(source, /markGuestExperimentCloudSynced\(experiment\.id, submittedUpdatedAt, saved\.revision\)/);
  assert.match(source, /local version remains unsynced and is preserved/);
  assert.match(source, /onClick=\{\(\) => void importCloudExperimentMetadata\(remote\)\}/);
  assert.match(source, /if \(remote\.deleted_at\) return/);
  assert.match(source, /deleteCloudExperimentMetadata\(experiment\.id, experiment\.revision\)/);
  assert.match(source, /Add this project locally/);
  assert.match(source, /Runs and artifacts were not downloaded/);
  assert.match(source, /Run snapshots and artifacts are never sent by these controls/);

  const syncHandler = source.slice(source.indexOf("const syncExperimentMetadata"), source.indexOf("const importCloudExperimentMetadata"));
  assert.doesNotMatch(syncHandler, /syncCloudRuns|downloadCloudRun|importGuestRunSnapshot/u);
  assert.match(cloudClient, /expected_revision: expectedRevision/);
});
