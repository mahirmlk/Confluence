import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { fileURLToPath } from "node:url";
import test from "node:test";

const here = new URL(".", import.meta.url);
const handoffSource = readFileSync(fileURLToPath(new URL("../../packages/datasets-core/src/csv-handoff.ts", here)), "utf8");
const workspaceSource = readFileSync(fileURLToPath(new URL("../../packages/storage-core/src/guest-runs.ts", here)), "utf8");

test("permanent guest reset clears the separate local CSV handoff store", () => {
  const resetStart = workspaceSource.indexOf("export async function clearGuestWorkspace");
  const resetEnd = workspaceSource.indexOf("export function compareGuestRuns", resetStart);
  const reset = workspaceSource.slice(resetStart, resetEnd);
  const historyStart = workspaceSource.indexOf("export async function clearGuestRuns");
  const historyEnd = workspaceSource.indexOf("export async function clearGuestWorkspace", historyStart);
  const historyClear = workspaceSource.slice(historyStart, historyEnd);

  assert.match(reset, /await clearCsvHandoff\(\)/u);
  assert.doesNotMatch(historyClear, /clearCsvHandoff/u);
});

test("expired and malformed handoff records are pruned on store open and after the saved handoff TTL", () => {
  assert.match(handoffSource, /const HANDOFF_TTL_MS = 15 \* 60 \* 1000/u);
  assert.match(handoffSource, /function pruneExpiredHandoff\(database: IDBDatabase\)/u);
  assert.match(handoffSource, /!Number\.isFinite\(record\.expiresAt\)[\s\S]*?record\.expiresAt as number\) <= Date\.now\(\)/u);
  assert.match(handoffSource, /pruneExpiredHandoff\(database\)\.then/u);
  assert.match(handoffSource, /function scheduleExpiryCleanup\(expiresAt: number\)/u);
  assert.match(handoffSource, /window\.setTimeout\([\s\S]*?Math\.max\(0, expiresAt - Date\.now\(\)\)/u);
  assert.doesNotMatch(handoffSource, /window\.setInterval/u);
});
