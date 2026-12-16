import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { dirname, resolve } from "node:path";
import { fileURLToPath } from "node:url";
import test from "node:test";

const root = resolve(dirname(fileURLToPath(import.meta.url)), "../..");
const read = (path) => readFileSync(resolve(root, path), "utf8");
const api = read("../packages/storage-core/src/cloud-sync.ts");
const apiTypes = read("src/lib/api/cloud-types.ts");
const workspace = read("src/components/workspace/GuestRunWorkspace.tsx");
const guestRuns = read("../packages/storage-core/src/guest-runs.ts");

test("guest workspace does not contact cloud until the user checks optional sync", () => {
  assert.doesNotMatch(workspace, /useEffect\(\(\) => \{ void refreshCloud\(\); \}, \[refreshCloud\]\)/u);
  assert.match(workspace, /const discoverCloud = async \(\) => \{[\s\S]*?await refreshCloud\(\);[\s\S]*?setCloudDiscoveryChecked\(true\);/u);
  assert.match(workspace, /No cloud request has been made\. Check availability only if you want to connect an account\./u);
  assert.match(workspace, /onClick=\{\(\) => void discoverCloud\(\)\}[\s\S]*?Check optional sync/u);
  assert.match(workspace, /getCloudCapabilities\(\);[\s\S]*?getCloudSession\(\);/u);
  assert.doesNotMatch(workspace, /getCloudCapabilities\([^)]*(?:run|dataset|sourceData)/iu);
  assert.doesNotMatch(workspace, /getCloudSession\([^)]*(?:run|dataset|sourceData)/iu);
});

test("unsupported guest drafts stay local and can be exported for recovery", () => {
  assert.match(workspace, /listGuestRunDraftRecoveryRecords\(\)/u);
  assert.match(workspace, /draftRecoveries\.map\(\(record, index\)/u);
  assert.match(workspace, /Export original JSON/u);
  assert.match(workspace, /confluence-draft-recovery-/u);
  assert.match(guestRuns, /export async function listGuestRunDraftRecoveryRecords/u);
  assert.match(guestRuns, /raw: record/u);
});

test("private cloud project CRUD carries revisions and stays explicit", () => {
  assert.match(api, /import type \{ components, operations \} from "\.\.\/\.\.\/\.\.\/frontend\/src\/lib\/api\/cloud-types"/u);
  assert.match(api, /parseCloudProjectList\(await cloudRequest<unknown>/u);
  assert.match(api, /parseCloudProjectCreate\(await cloudRequest<unknown>/u);
  assert.match(api, /parseCloudProjectRename\(await cloudRequest<unknown>/u);
  assert.match(api, /parseCloudProjectDelete\(await cloudRequest<unknown>/u);
  assert.match(apiTypes, /"\/workspace\/projects"/u);
  assert.match(apiTypes, /WorkspaceProjectCreateResult/u);
  assert.match(apiTypes, /WorkspaceProjectRenameResult/u);
  assert.match(apiTypes, /WorkspaceProjectDeleteResult/u);
  assert.match(api, /revision: number/u);
  assert.match(api, /createCloudProjectMetadata/u);
  assert.match(api, /method: "POST"/u);
  assert.match(api, /renameCloudProjectMetadata/u);
  assert.match(api, /method: "PATCH"/u);
  assert.match(api, /expectedRevision, name/u);
  assert.match(api, /deleteCloudProjectMetadata/u);
  assert.match(api, /expectedRevision: String\(expectedRevision\)/u);
  assert.match(api, /method: "DELETE"/u);
  assert.match(workspace, /Create cloud project from selected local project/u);
  assert.match(workspace, /Sync \$\{projectRuns\.length\} saved runs in this project/u);
});
test("project mutation conflicts refresh the selected revision and deletion remains bounded", () => {
  assert.match(workspace, /PROJECT_REVISION_CONFLICT/u);
  assert.match(workspace, /Its latest revision has been refreshed/u);
  assert.match(workspace, /PROJECT_NOT_EMPTY/u);
  assert.match(workspace, /Another device added cloud runs after this list loaded/u);
  assert.match(workspace, /refreshCloud\(selected\.id\)/u);
  assert.match(workspace, /The project and its run list have been refreshed/u);
  assert.match(workspace, /could not be refreshed\. Retry Refresh cloud projects and runs/u);
  assert.match(workspace, /Refresh cloud projects and runs/u);
  assert.match(workspace, /selectedCloudProject\.id === DEFAULT_GUEST_PROJECT_ID/u);
  assert.match(workspace, /selected\.runCount !== 0/u,
    "nonempty projects cannot be deleted");
  assert.match(workspace, /const deleteSelectedCloudProject = async \(\) => \{[\s\S]*?const selected = cloudProjects\.find\(\(project\) => project\.id === cloudProjectId\);[\s\S]*?if \(!selected \|\| selected\.id === DEFAULT_GUEST_PROJECT_ID \|\| selected\.runCount !== 0\) return/u,
    "the mutation guard re-resolves the currently selected project and refuses the built-in or nonempty project");
  assert.match(workspace, /Delete the empty cloud project/u);
  assert.match(workspace, /Local project metadata, runs, and exports in this browser remain/u);
  assert.match(workspace, /Creating or renaming a cloud project does not upload runs/u);
  assert.match(workspace, /Deleting a cloud project requires that it contain no runs or active experiment metadata; local data remains/u);
  assert.match(workspace, /renameGuestProject\(selected\.id, name\)/u);
  assert.match(workspace, /remoteNameSaved = selected\.name === name/u);
  assert.match(workspace, /if \(!remoteNameSaved\)/u);
  assert.match(workspace, /Retry Rename cloud project to finish local alignment/u);
  assert.match(workspace, /!selectedCloudLocalAlignmentNeeded/u);
  assert.match(workspace, /setSyncOutbox\(await listGuestSyncOutbox\(\)\)/u);
  assert.match(guestRuns, /export async function renameGuestProject/u);
  assert.match(guestRuns, /entry\.project_id === projectId[\s\S]*project_name: normalizedName/u);
});

test("ambiguous create and delete responses reconcile against the refreshed owner project list", () => {
  assert.match(workspace, /Cloud project creation was confirmed after refreshing/u);
  assert.match(workspace, /latest\.find\(\(project\) => project\.id === localProject\.id && project\.name === localProject\.name\)/u);
  assert.match(workspace, /deleteError\.code === "PROJECT_NOT_FOUND"[\s\S]*?The cloud project was already deleted; a refresh confirmed that it is gone/u);
  assert.match(workspace, /The project may have been deleted, but this browser could not confirm it/u);
});

test("account deletion validates its exact response before local sync intents can be cleared", () => {
  assert.match(api, /function parseCloudAccountDeletion\(value: unknown, status: number\)/u);
  assert.match(api, /hasOnlyKeys\(value, \["accountDeleted", "cleanupPending", "syncsInFlight"\]\)/u);
  assert.match(api, /value\.accountDeleted && \(value\.cleanupPending !== 0 \|\| value\.syncsInFlight !== 0\)/u);
  assert.match(api, /!value\.accountDeleted && value\.cleanupPending === 0 && value\.syncsInFlight === 0/u);
  assert.match(api, /status !== \(value\.accountDeleted \? 200 : 202\)/u);
  assert.match(api, /cloudRequest\("\/account", \{ method: "DELETE" \}, parseCloudAccountDeletion\)/u);
  assert.match(api, /parseResponse\(body, response\.status\)/u,
    "the response parser receives the HTTP status used by the deletion contract");
  assert.match(workspace, /if \(result\.accountDeleted\) \{[\s\S]*?await clearGuestSyncOutbox\(\)/u);
});
