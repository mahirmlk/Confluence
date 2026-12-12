import assert from "node:assert/strict";
import { createHash } from "node:crypto";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import test from "node:test";

const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");
const FILES = [
  "guest-runs.ts",
  "guest-run-svg.ts",
  "grounded-copilot.mjs",
  "grounded-copilot.d.mts",
  "cloud-sync.ts",
  "storage-errors.ts",
];
const SPECIFIER_PAIRS = [
  ["../../compute-core/src/local-classifier-capabilities.ts", "../compute/local-classifier-capabilities.ts"],
  ["../../compute-core/src/local-dataset-capabilities.ts", "../compute/local-dataset-capabilities.ts"],
  ["../../compute-core/src/lab-artifact-contract.ts", "../compute/lab-artifact-contract.ts"],
  ["../../schemas/src/run-artifact-envelope.ts", "../compute/run-artifact-envelope.ts"],
  ["../../datasets-core/src/csv-handoff.ts", "../datasets/csv-handoff.ts"],
  ["../../visualization/src/colors.ts", "../visualization/colors.ts"],
  ["../../../frontend/src/lib/api/cloud-types", "../api/cloud-types"],
];
const normalize = (text) => SPECIFIER_PAIRS.reduce(
  (acc, [pkg, front], index) => acc.replaceAll(pkg, `SPEC${index}`).replaceAll(front, `SPEC${index}`),
  text.replace(/\r\n/gu, "\n"),
);
const hash = (buf) => createHash("sha256").update(normalize(buf.toString("utf8"))).digest("hex");

test("every synced file matches its frontend copy (EOL + specifier normalized)", () => {
  for (const file of FILES) {
    const source = fs.readFileSync(path.join(root, "src", file));
    const copy = fs.readFileSync(path.resolve(root, "../../frontend/src/lib/workspace", file));
    assert.equal(hash(copy), hash(source), file);
  }
});

test("package metadata declares exports and sync entry point", () => {
  const pkg = JSON.parse(fs.readFileSync(path.join(root, "package.json"), "utf8"));
  assert.equal(pkg.name, "@confluence/storage-core");
  assert.equal(pkg.private, true);
  for (const sub of ["guest-runs", "guest-run-svg", "grounded-copilot", "cloud-sync", "storage-errors"]) {
    assert.ok(pkg.exports[`./${sub}`], `missing export ./${sub}`);
  }
  assert.match(pkg.scripts.sync, /sync-storage-core/u);
});

test("storage-errors translations run standalone (quota guidance, passthrough, no eviction)", async () => {
  const errors = await import("../src/storage-errors.ts");
  const quota = Object.assign(new Error("full"), { name: "QuotaExceededError" });
  const wrapped = errors.actionableGuestStorageError(quota, "Saving runs failed.");
  assert.ok(wrapped instanceof errors.GuestStorageError);
  assert.match(wrapped.message, /Browser storage is full/u);
  assert.match(wrapped.message, /did not automatically remove saved runs/u);
  assert.match(wrapped.message, /Browser detail: full/u);
  assert.equal(wrapped.storageErrorName, "QuotaExceededError");

  const plain = new Error("boom");
  assert.equal(errors.actionableGuestStorageError(plain, "op"), plain, "ordinary errors pass through untouched");

  const nonError = errors.actionableGuestStorageError("string-failure", "op");
  assert.equal(nonError.message, "op");
  assert.equal(nonError.cause, "string-failure");

  const aborted = errors.actionableGuestTransactionError(null, null, "Writing failed.");
  assert.match(aborted.message, /canceled this local storage change/u);
  assert.match(aborted.message, /IndexedDB transaction aborted before commit/u);
});

test("guest-runs constructors and grounded-copilot run standalone (cross-package imports)", async () => {
  const runs = await import("../src/guest-runs.ts");
  assert.equal(runs.GUEST_RUN_LIMIT, 25);
  assert.equal(runs.GUEST_RUN_BYTES_LIMIT, 2 * 1024 * 1024);
  assert.equal(runs.GUEST_WORKSPACE_BYTES_LIMIT, 10 * 1024 * 1024);
  assert.equal(runs.GUEST_PROJECT_LIMIT, 10);

  const project = runs.createGuestProject("  Alpha  ");
  assert.equal(project.name, "Alpha", "project names are trimmed");
  assert.match(project.id, /^[0-9a-f-]{36}$/u);
  assert.equal(project.schema_version, 1);

  const experiment = runs.createGuestExperiment("default", "Exp 1");
  assert.equal(experiment.project_id, "default");
  assert.equal(experiment.module_id, "classical-ml-workspace");
  assert.equal(experiment.title, "Exp 1");
  assert.equal(experiment.parent_experiment_id, null);

  assert.equal(runs.migrateGuestRunDraftRecord(null).status, "unsupported");
  assert.equal(
    runs.migrateGuestRunDraftRecord(null).recovery.reason,
    "Draft data is not a supported object.",
  );

  const baselineId = "00000000-0000-4000-8000-0000000000aa";
  assert.equal(runs.createGuestWorkspaceSettings(baselineId).baseline_run_id, baselineId);
  assert.throws(() => runs.createGuestWorkspaceSettings("not-a-run"), /valid saved run/u);

  const copilot = await import("../src/grounded-copilot.mjs");
  assert.equal(copilot.MAX_QUESTION_CHARS, 240);
  assert.match(copilot.COPILOT_PROVENANCE, /no model or network request/u);
  assert.deepEqual(copilot.validateGuestRunSnapshot(null), { valid: false, reason: "Snapshot must be an object." });
  const answer = copilot.answerGroundedQuestion(null, "why?");
  assert.equal(answer.status, "unavailable");
  assert.deepEqual(answer.facts, []);
  assert.equal(answer.provenance, copilot.COPILOT_PROVENANCE);

  const svg = await import("../src/guest-run-svg.ts");
  assert.equal(typeof svg.guestRunSvg, "function");
});

test("cloud-sync fails closed standalone (no configured base URL in Node)", async () => {
  const cloud = await import("../src/cloud-sync.ts");
  assert.equal(cloud.isCloudSyncAvailable(), false);
  const error = new cloud.CloudRequestError(418, "teapot", "short");
  assert.equal(error.name, "CloudRequestError");
  assert.equal(error.status, 418);
  assert.equal(error.code, "teapot");
  assert.equal(error.message, "short");
  assert.deepEqual(await cloud.getCloudSession(), { status: "not-configured", session: null });
  await assert.rejects(cloud.getCloudCapabilities(), /not configured for this site/u);
});
