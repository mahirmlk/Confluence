import assert from "node:assert/strict";
import { spawn } from "node:child_process";
import { randomBytes, randomUUID } from "node:crypto";
import { mkdtemp, rm, writeFile } from "node:fs/promises";
import net from "node:net";
import { tmpdir } from "node:os";
import { dirname, resolve } from "node:path";
import { fileURLToPath } from "node:url";
import { makeSignature } from "better-auth/crypto";

const apiDir = resolve(dirname(fileURLToPath(import.meta.url)), "..");
const wrangler = resolve(apiDir, "node_modules/wrangler/bin/wrangler.js");
const config = resolve(apiDir, "wrangler.jsonc");
const database = "confluence-local";
const allowedOrigin = "http://localhost:3000";
const authBase = "http://localhost:8787";
const authSecret = randomBytes(32).toString("hex");
const baseArgs = ["--config", config, "--local"];
const stateDir = await mkdtemp(resolve(tmpdir(), "confluence-worker-integration-"));
const sqlFile = resolve(stateDir, "seed.sql");
let worker;
let workerOutput = "";
let workerSpawnError = null;

function runWrangler(args) {
  return new Promise((resolvePromise, rejectPromise) => {
    const child = spawn(process.execPath, [wrangler, ...args], { cwd: apiDir, windowsHide: true });
    let output = "";
    child.stdout.setEncoding("utf8").on("data", (chunk) => { output += chunk; });
    child.stderr.setEncoding("utf8").on("data", (chunk) => { output += chunk; });
    child.once("error", rejectPromise);
    child.once("close", (code) => code === 0
      ? resolvePromise(output)
      : rejectPromise(new Error(`wrangler ${args[0]} exited ${code}:\n${output}`)));
  });
}

async function freePort() {
  const server = net.createServer();
  await new Promise((resolvePromise, rejectPromise) => {
    server.once("error", rejectPromise);
    server.listen(0, "127.0.0.1", resolvePromise);
  });
  const address = server.address();
  assert.ok(address && typeof address !== "string");
  await new Promise((resolvePromise, rejectPromise) => server.close((error) => error ? rejectPromise(error) : resolvePromise()));
  return address.port;
}

async function stopWorker() {
  if (!worker || worker.exitCode !== null || worker.signalCode !== null) return;
  worker.kill("SIGTERM");
  await Promise.race([
    new Promise((resolvePromise) => worker.once("close", resolvePromise)),
    new Promise((resolvePromise) => setTimeout(resolvePromise, 5_000)),
  ]);
  if (worker.exitCode === null && worker.signalCode === null) worker.kill("SIGKILL");
}

function startWorker(port) {
  const args = [
    wrangler, "dev", "--local", "--ip", "127.0.0.1", "--port", String(port),
    "--persist-to", stateDir, "--config", config,
    "--var", `BETTER_AUTH_SECRET:${authSecret}`,
    "--var", "GITHUB_CLIENT_ID:local-integration-client",
    "--var", "GITHUB_CLIENT_SECRET:local-integration-secret",
    "--var", `AUTH_BASE_URL:${authBase}`,
    "--var", `ALLOWED_ORIGINS:${allowedOrigin}`,
  ];
  worker = spawn(process.execPath, args, { cwd: apiDir, windowsHide: true });
  worker.stdout.setEncoding("utf8").on("data", (chunk) => { workerOutput += chunk; });
  worker.stderr.setEncoding("utf8").on("data", (chunk) => { workerOutput += chunk; });
  worker.once("error", (error) => {
    workerSpawnError = error;
    workerOutput += `\n${error.message}`;
  });
}

async function waitForHealth(baseUrl) {
  const deadline = Date.now() + 60_000;
  let lastError = "Worker did not start";
  while (Date.now() < deadline) {
    if (workerSpawnError) throw new Error(`Wrangler could not start: ${workerSpawnError.message}`);
    if (worker?.exitCode !== null) throw new Error(`Wrangler exited before becoming ready:\n${workerOutput}`);
    try {
      const response = await fetch(`${baseUrl}/v1/health`, { signal: AbortSignal.timeout(1_500) });
      if (response.ok) return;
      lastError = `health returned HTTP ${response.status}`;
    } catch (error) {
      lastError = error instanceof Error ? error.message : String(error);
    }
    await new Promise((resolvePromise) => setTimeout(resolvePromise, 250));
  }
  throw new Error(`Wrangler did not become ready (${lastError}):\n${workerOutput}`);
}

async function signedCookie(sessionToken) {
  return `better-auth.session_token=${sessionToken}.${await makeSignature(sessionToken, authSecret)}`;
}

const userA = randomUUID();
const sessionA = randomUUID();
const userB = randomUUID();
const sessionB = randomUUID();
const now = Date.now();
const expiry = now + 60 * 60 * 1000;
const seedSql = `
INSERT INTO "user" (id, name, email, emailVerified, image, createdAt, updatedAt)
VALUES ('${userA}', 'Local Integration A', '${userA}@integration.invalid', 1, NULL, ${now}, ${now});
INSERT INTO "user" (id, name, email, emailVerified, image, createdAt, updatedAt)
VALUES ('${userB}', 'Local Integration B', '${userB}@integration.invalid', 1, NULL, ${now}, ${now});
INSERT INTO "session" (id, expiresAt, token, createdAt, updatedAt, ipAddress, userAgent, userId)
VALUES ('${sessionA}', ${expiry}, '${sessionA}', ${now}, ${now}, NULL, 'confluence-local-integration', '${userA}');
INSERT INTO "session" (id, expiresAt, token, createdAt, updatedAt, ipAddress, userAgent, userId)
VALUES ('${sessionB}', ${expiry}, '${sessionB}', ${now}, ${now}, NULL, 'confluence-local-integration', '${userB}');
`;

try {
  await writeFile(sqlFile, seedSql, "utf8");
  await runWrangler([
    "d1", "migrations", "apply", database,
    ...baseArgs, "--persist-to", stateDir, "--force",
  ]);
  await runWrangler([
    "d1", "execute", database,
    ...baseArgs, "--persist-to", stateDir, "--file", sqlFile,
  ]);

  const port = await freePort();
  const baseUrl = `http://127.0.0.1:${port}`;
  startWorker(port);
  await waitForHealth(baseUrl);

  const unauthenticated = async (path, init = {}) => fetch(`${baseUrl}${path}`, {
    ...init,
    headers: { Origin: allowedOrigin, ...(init.headers ?? {}) },
  });
  const asUser = (cookie) => async (path, init = {}) => fetch(`${baseUrl}${path}`, {
    ...init,
    headers: {
      Origin: allowedOrigin,
      Cookie: cookie,
      ...(init.body ? { "Content-Type": "application/json" } : {}),
      ...(init.headers ?? {}),
    },
  });
  const userARequest = asUser(await signedCookie(sessionA));
  const userBRequest = asUser(await signedCookie(sessionB));

  const health = await unauthenticated("/v1/health");
  assert.equal(health.status, 200, "health route is served by the Wrangler Worker");
  assert.equal(health.headers.get("x-content-type-options"), "nosniff");
  const capabilities = await (await unauthenticated("/v1/capabilities")).json();
  assert.equal(capabilities.scientificCompute, "browser-only");
  assert.equal(capabilities.persistence, "configured-private-runs");
  assert.equal(capabilities.identity, "configured");
  const modules = await unauthenticated("/v1/modules");
  assert.equal(modules.status, 200);
  assert.ok((await modules.json()).modules.length > 0);

  const noSession = await unauthenticated("/v1/workspace/runs");
  assert.equal(noSession.status, 401, "private routes reject a missing session");
  const badSession = await unauthenticated("/v1/workspace/runs", { headers: { Cookie: "better-auth.session_token=invalid" } });
  assert.equal(badSession.status, 401, "private routes reject an invalid session cookie");

  const projectId = randomUUID();
  const projectBody = { id: projectId, name: "Local integration project" };
  const createProject = await userARequest("/v1/workspace/projects", { method: "POST", body: JSON.stringify(projectBody) });
  assert.equal(createProject.status, 201, "project create writes through the actual D1 binding");
  const retryProject = await userARequest("/v1/workspace/projects", { method: "POST", body: JSON.stringify(projectBody) });
  assert.equal(retryProject.status, 200, "project create retry is idempotent");
  const userBProjects = await userBRequest("/v1/workspace/projects");
  assert.equal(userBProjects.status, 200);
  assert.equal((await userBProjects.json()).projects.some((project) => project.id === projectId), false,
    "another authenticated account cannot list the first account's project");

  const runId = randomUUID();
  // Route/storage fixture only. It satisfies the bounded snapshot envelope and
  // is not evidence of a Pyodide computation or scientific output correctness.
  const run = {
    schema_version: 1,
    id: runId,
    created_at: "2026-11-30T12:00:00.000Z",
    title: "Local integration logistic regression",
    config: {
      family: "classification", algorithm: "logistic-regression", dataset_name: "blobs",
      hyperparameters: { C: 1 }, noise: 0.5, n_samples: 10, resolution: 10, seed: 42,
    },
    result: {
      grid: Array.from({ length: 10 }, (_, row) => Array.from({ length: 10 }, (_, column) => (row + column) / 20)),
      contour_lines: [], algorithm: "logistic-regression", cache_hit: false,
      points: { X: Array.from({ length: 10 }, (_, index) => [index, index]), y: Array.from({ length: 10 }, (_, index) => index % 2) },
      grid_bounds: { x_min: -1, x_max: 1, y_min: -1, y_max: 1 },
    },
    provenance: {
      engine: "Pyodide Web Worker", pyodide_version: "0.27.7", python_version: "3.12.7",
      scikit_learn_version: "1.6.1", scikit_image_version: null, numpy_version: "2.0.2",
      seed: 42, ml_core_sha256: "a".repeat(64),
    },
    byte_length: 2048,
  };
  const syncBody = { project: projectBody, runs: [{ run, parentRunId: null }] };
  const firstSync = await userARequest("/v1/workspace/sync", { method: "POST", body: JSON.stringify(syncBody) });
  assert.equal(firstSync.status, 201, "first sync writes metadata to D1 and the snapshot to local R2 emulation");
  const firstSyncBody = await firstSync.json();
  assert.equal(firstSyncBody.results[0]?.status, "synced");

  const retrySync = await userARequest("/v1/workspace/sync", { method: "POST", body: JSON.stringify(syncBody) });
  assert.equal(retrySync.status, 200, "identical run sync is idempotent");
  assert.equal((await retrySync.json()).results[0]?.status, "already-synced");

  const survivingRunId = randomUUID();
  const survivingRun = { ...run, id: survivingRunId, title: "Local integration run retained for account deletion" };
  const survivingSync = await userARequest("/v1/workspace/sync", {
    method: "POST",
    body: JSON.stringify({ project: projectBody, runs: [{ run: survivingRun, parentRunId: null }] }),
  });
  assert.equal(survivingSync.status, 201, "one R2-backed run remains live for the account-deletion cleanup check");
  assert.equal((await survivingSync.json()).results[0]?.status, "synced");

  const conflictBody = { ...syncBody, runs: [{ run: { ...run, title: "Changed immutable run" }, parentRunId: null }] };
  const conflict = await userARequest("/v1/workspace/sync", { method: "POST", body: JSON.stringify(conflictBody) });
  assert.equal(conflict.status, 409, "an edited payload cannot replace the same immutable run ID");
  assert.equal((await conflict.json()).error.code, "RUN_ID_CONFLICT");

  const runList = await userARequest(`/v1/workspace/runs?projectId=${encodeURIComponent(projectId)}`);
  assert.equal(runList.status, 200);
  const listedRuns = (await runList.json()).runs;
  assert.equal(listedRuns.some((item) => item.id === runId), true);
  assert.equal(listedRuns.some((item) => item.id === survivingRunId), true);

  const ownerRead = await userARequest(`/v1/workspace/runs/${runId}`);
  assert.equal(ownerRead.status, 200, "owner reads the validated object through the Worker");
  assert.equal((await ownerRead.json()).id, runId);
  const foreignRead = await userBRequest(`/v1/workspace/runs/${runId}`);
  assert.equal(foreignRead.status, 404, "a second account cannot fetch the first account's R2-backed run");

  const deleted = await userARequest(`/v1/workspace/runs/${runId}`, { method: "DELETE" });
  assert.equal(deleted.status, 200, "owner deletes the R2 object and D1 manifest through the Worker");
  assert.equal((await deleted.json()).objectDeleted, true);
  const afterDelete = await userARequest(`/v1/workspace/runs/${runId}`);
  assert.equal(afterDelete.status, 404, "deleted run is hidden after cleanup");

  const survivorBeforeAccountDelete = await userARequest(`/v1/workspace/runs/${survivingRunId}`);
  assert.equal(survivorBeforeAccountDelete.status, 200,
    "the account-deletion case starts with one independently surviving R2-backed private run");
  assert.equal((await survivorBeforeAccountDelete.json()).id, survivingRunId);
  const foreignSurvivorBeforeAccountDelete = await userBRequest(`/v1/workspace/runs/${survivingRunId}`);
  assert.equal(foreignSurvivorBeforeAccountDelete.status, 404,
    "the live run remains private to its owner before account deletion begins");

  const deletionLeaseId = randomUUID();
  const leaseCreatedAt = Date.now();
  await writeFile(sqlFile, `INSERT INTO workspace_sync_leases (ownerId, leaseId, expiresAt, createdAt) VALUES ('${userA}', '${deletionLeaseId}', ${leaseCreatedAt + 60_000}, ${leaseCreatedAt});`, "utf8");
  await runWrangler([
    "d1", "execute", database,
    ...baseArgs, "--persist-to", stateDir, "--file", sqlFile,
  ]);

  const accountDeletePending = await userARequest("/v1/account", { method: "DELETE" });
  assert.equal(accountDeletePending.status, 202, "account deletion waits for the live sync lease before cleaning R2");
  assert.deepEqual(await accountDeletePending.json(), {
    accountDeleted: false,
    cleanupPending: 1,
    syncsInFlight: 1,
  }, "the Worker reports the deferred live object and active D1 lease");
  const ownerReadWhileDeleting = await userARequest(`/v1/workspace/runs/${survivingRunId}`);
  assert.equal(ownerReadWhileDeleting.status, 409,
    "the owner's run is inaccessible while account deletion is pending");
  assert.equal((await ownerReadWhileDeleting.json()).error.code, "ACCOUNT_DELETION_IN_PROGRESS");
  const foreignReadWhileDeleting = await userBRequest(`/v1/workspace/runs/${survivingRunId}`);
  assert.equal(foreignReadWhileDeleting.status, 404,
    "a second account cannot access the run while its owner is deleting the account");

  await writeFile(sqlFile, `DELETE FROM workspace_sync_leases WHERE ownerId = '${userA}' AND leaseId = '${deletionLeaseId}';`, "utf8");
  await runWrangler([
    "d1", "execute", database,
    ...baseArgs, "--persist-to", stateDir, "--file", sqlFile,
  ]);

  const accountDelete = await userARequest("/v1/account", { method: "DELETE" });
  assert.equal(accountDelete.status, 200, "account deletion completes after the in-flight sync lease is released and private R2 objects are removed");
  assert.deepEqual(await accountDelete.json(), {
    accountDeleted: true,
    cleanupPending: 0,
    syncsInFlight: 0,
  }, "the API confirms that deletion and object cleanup both completed");

  const deletedSessionRead = await userARequest("/v1/workspace/runs");
  assert.equal(deletedSessionRead.status, 401,
    "the deleted account's formerly valid session can no longer access private routes");
  const otherOwnerReadAfterDelete = await userBRequest(`/v1/workspace/runs/${survivingRunId}`);
  assert.equal(otherOwnerReadAfterDelete.status, 404,
    "account cleanup does not make its former private run available to another account");

  console.log("Local Wrangler integration passed: D1 migrations, Worker routes, session ownership, R2 sync/read/delete, idempotency, immutable conflict, and lease-aware retryable account cleanup of one live run object.");
  console.log("Evidence is local-emulator only; OAuth provider callback, remote bindings, cross-device browser flow, failure injection and remote cost are not covered.");
} catch (error) {
  const detail = error instanceof Error ? error.stack ?? error.message : String(error);
  console.error(`Local Wrangler integration failed:\n${detail}\n\nWrangler output:\n${workerOutput}`);
  process.exitCode = 1;
} finally {
  await stopWorker();
  await rm(stateDir, { recursive: true, force: true });
}
