import assert from "node:assert/strict";
import { readFile } from "node:fs/promises";
import { fileURLToPath } from "node:url";
import { dirname, resolve } from "node:path";
import test from "node:test";

const here = dirname(fileURLToPath(import.meta.url));
const read = (path) => readFile(resolve(here, path), "utf8");

test("experiment detail route loads one experiment from the guest store", async () => {
  const [page, detail, browser] = await Promise.all([
    read("../../src/app/experiments/[id]/page.tsx"),
    read("../../src/components/workspace/ExperimentDetail.tsx"),
    read("../../src/components/workspace/WorkspaceBrowser.tsx"),
  ]);

  assert.match(page, /await params/u);
  assert.match(page, /decodeURIComponent/u);
  assert.match(detail, /listGuestExperiments/u);
  assert.match(detail, /saveGuestExperimentNotes/u);
  assert.match(detail, /setGuestExperimentBaseline/u);
  assert.match(detail, /createGuestExperimentManifest/u);
  assert.match(detail, /parent_experiment_id/u);
  assert.match(detail, /Experiment not found/u);
  assert.match(browser, /\/experiments\/\$\{experiment\.id\}/u);
  assert.doesNotMatch(detail, /fetch\(|XMLHttpRequest/u);
});
