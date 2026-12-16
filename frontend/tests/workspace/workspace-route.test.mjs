import assert from "node:assert/strict";
import { readFile } from "node:fs/promises";
import { fileURLToPath } from "node:url";
import { dirname, resolve } from "node:path";
import test from "node:test";

const here = dirname(fileURLToPath(import.meta.url));
const read = (path) => readFile(resolve(here, path), "utf8");

test("workspace route browses the existing guest store without network calls", async () => {
  const [page, browser] = await Promise.all([
    read("../../src/app/workspace/page.tsx"),
    read("../../src/components/workspace/WorkspaceBrowser.tsx"),
  ]);

  assert.match(page, /WorkspaceBrowser/u);
  assert.match(browser, /listGuestRuns/u);
  assert.match(browser, /listGuestProjects/u);
  assert.match(browser, /listGuestExperiments/u);
  assert.match(browser, /listGuestRunLineage/u);
  assert.match(browser, /compareGuestRuns/u);
  assert.match(browser, /setGuestBaselineRun/u);
  assert.match(browser, /createGuestExperimentManifest/u);
  assert.match(browser, /clearGuestWorkspace/u);
  assert.doesNotMatch(browser, /fetch\(|XMLHttpRequest/u);
});
