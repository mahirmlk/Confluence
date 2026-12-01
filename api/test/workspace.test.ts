import assert from "node:assert/strict";
import test from "node:test";
import type { AuthEnvironment, D1Binding, D1PreparedStatement } from "../src/auth.js";
import { deletePrivateAccount, deleteRun, getRun, parseSyncBatch, syncBatch, WorkspaceError } from "../src/workspace.js";

const runId = "d73cb2f2-46bf-4af4-8f21-a26a3c778e01";
const parentId = "8ef2444e-44cc-4d87-b934-0e58886ee100";

function makeRun(id = runId, title = "Local logistic regression") {
  return {
    schema_version: 1 as const, id, created_at: "2026-11-30T12:00:00.000Z", title,
    config: { family: "classification" as const, algorithm: "logistic-regression" as const, dataset_name: "blobs" as const,
      hyperparameters: { C: 1 }, noise: 0.5, n_samples: 10, resolution: 10, seed: 42 },
    result: {
      grid: Array.from({ length: 10 }, (_, row) => Array.from({ length: 10 }, (_, col) => (row + col) / 20)),
      contour_lines: [], algorithm: "logistic-regression", cache_hit: false,
      points: { X: Array.from({ length: 10 }, (_, index) => [index, index]), y: Array.from({ length: 10 }, (_, index) => index % 2) },
      grid_bounds: { x_min: -1, x_max: 1, y_min: -1, y_max: 1 },
    },
    provenance: { engine: "Pyodide Web Worker" as const, pyodide_version: "0.27.7", python_version: "3.12.7",
      scikit_learn_version: "1.6.1", scikit_image_version: null, numpy_version: "2.0.2", seed: 42, ml_core_sha256: "a".repeat(64) },
    byte_length: 2048,
  };
}

class MemoryD1 implements D1Binding {
  readonly projects = new Map<string, { name: string; deletedAt: number | null }>();
  readonly runs = new Map<string, Record<string, unknown>>();
  readonly accountStates = new Map<string, string>();
  readonly leases = new Map<string, { ownerId: string; expiresAt: number }>();
  accountDeleted = false;

  prepare(query: string): D1PreparedStatement {
    const sql = query.replace(/\s+/g, " ").trim();
    let values: unknown[] = [];
    const statement = {
      bind: (...bound: unknown[]) => { values = bound; return statement as unknown as D1PreparedStatement; },
      first: async <T>() => {
        if (sql.startsWith("SELECT name, deletedAt FROM workspace_projects")) return (this.projects.get(String(values[1])) ?? null) as T | null;
        if (sql.startsWith("SELECT status FROM workspace_account_state")) return (this.accountStates.has(String(values[0])) ? { status: this.accountStates.get(String(values[0])) } : null) as T | null;
        if (sql.startsWith("SELECT projectId, status FROM workspace_runs")) {
          const row = this.runs.get(String(values[1]));
          return row && row.ownerId === values[0] ? { projectId: row.projectId, status: row.status } as T : null;
        }
        if (sql.startsWith("SELECT status FROM workspace_runs")) {
          const row = this.runs.get(String(values[1]));
          return row && row.ownerId === values[0] ? { status: row.status } as T : null;
        }
        if (sql.startsWith("SELECT payloadSha256, status FROM workspace_runs")) {
          const row = this.runs.get(String(values[1]));
          return row && row.ownerId === values[0] ? { payloadSha256: row.payloadSha256, status: row.status } as T : null;
        }
        if (sql.startsWith("SELECT * FROM workspace_runs")) {
          const row = this.runs.get(String(values[1]));
          return (row && row.ownerId === values[0] ? row : null) as T | null;
        }
        return null;
      },
      all: async <T>() => {
        if (sql.startsWith("SELECT id, objectKey FROM workspace_runs")) {
          return { results: [...this.runs.values()].filter((row) => row.ownerId === values[0] && row.status !== "deleted").map((row) => ({ id: row.id, objectKey: row.objectKey })) as T[], meta: { changes: 0, last_row_id: 0 } };
        }
        if (sql.startsWith("SELECT id FROM workspace_runs")) {
          return { results: [...this.runs.values()].filter((row) => row.ownerId === values[0] && row.status !== "deleted").map((row) => ({ id: row.id })) as T[], meta: { changes: 0, last_row_id: 0 } };
        }
        if (sql.startsWith("SELECT leaseId, expiresAt FROM workspace_sync_leases")) {
          return { results: [...this.leases.entries()].filter(([, lease]) => lease.ownerId === values[0] && lease.expiresAt > Number(values[1])).map(([leaseId, lease]) => ({ leaseId, expiresAt: lease.expiresAt })) as T[], meta: { changes: 0, last_row_id: 0 } };
        }
        return { results: [] as T[], meta: { changes: 0, last_row_id: 0 } };
      },
      run: async <T>() => {
        let changes = 0;
        if (sql.startsWith("INSERT INTO workspace_projects")) {
          const id = String(values[1]);
          if (!this.projects.has(id)) { this.projects.set(id, { name: String(values[2]), deletedAt: null }); changes = 1; }
        } else if (sql.startsWith("INSERT INTO workspace_runs")) {
          const id = String(values[1]);
          if (this.runs.has(id)) throw new Error("unique constraint failed");
          this.runs.set(id, {
            ownerId: values[0], id, projectId: values[2], parentRunId: values[3], title: values[4], schemaVersion: 1,
            payloadSha256: values[5], payloadBytes: values[6], objectKey: values[7], status: "pending",
            createdAt: values[8], syncedAt: values[9], deletedAt: null,
          });
          changes = 1;
        } else if (sql.startsWith("INSERT INTO workspace_account_state")) {
          const ownerId = String(values[0]);
          if (sql.includes("DO UPDATE SET status")) this.accountStates.set(ownerId, "deleting");
          else if (!this.accountStates.has(ownerId)) this.accountStates.set(ownerId, "active");
        } else if (sql.startsWith("INSERT INTO workspace_sync_leases")) {
          const ownerId = String(values[0]);
          const active = [...this.leases.values()].filter((lease) => lease.ownerId === ownerId && lease.expiresAt > Number(values[6])).length;
          if (this.accountStates.get(ownerId) === "active" && active < Number(values[7])) {
            this.leases.set(`${ownerId}:${String(values[1])}`, { ownerId, expiresAt: Number(values[2]) });
            changes = 1;
          }
        } else if (sql.startsWith("UPDATE workspace_sync_leases")) {
          const key = `${String(values[1])}:${String(values[2])}`;
          const lease = this.leases.get(key);
          if (lease && lease.expiresAt > Number(values[3]) && this.accountStates.get(lease.ownerId) === "active") {
            lease.expiresAt = Number(values[0]);
            changes = 1;
          }
        } else if (sql.startsWith("DELETE FROM workspace_sync_leases") && sql.includes("expiresAt <= ?")) {
          for (const [key, lease] of this.leases) if (lease.ownerId === values[0] && lease.expiresAt <= Number(values[1])) this.leases.delete(key);
        } else if (sql.startsWith("DELETE FROM workspace_sync_leases")) {
          this.leases.delete(`${String(values[0])}:${String(values[1])}`);
        } else if (sql.startsWith("UPDATE workspace_runs SET status = 'deleting'") && sql.includes("status != 'deleted'")) {
          for (const row of this.runs.values()) if (row.ownerId === values[2] && row.status !== "deleted") { row.status = "deleting"; row.deletedAt = values[0]; row.syncedAt = values[1]; changes++; }
        } else if (sql.startsWith("UPDATE workspace_runs SET status = 'ready'")) {
          const row = this.runs.get(String(values[2]));
          if (row && row.ownerId === values[1] && row.payloadSha256 === values[3] && row.status === "pending") { row.status = "ready"; row.syncedAt = values[0]; changes = 1; }
        } else if (sql.startsWith("UPDATE workspace_runs SET status = 'deleting'")) {
          const row = this.runs.get(String(values[3]));
          if (row && row.ownerId === values[2] && ["pending", "ready"].includes(String(row.status))) { row.status = "deleting"; row.deletedAt = values[0]; row.syncedAt = values[1]; changes = 1; }
        } else if (sql.startsWith("UPDATE workspace_runs SET status = 'deleted'")) {
          const row = this.runs.get(String(values[2]));
          if (row && row.ownerId === values[1]) { row.status = "deleted"; row.syncedAt = values[0]; changes = 1; }
        } else if (sql.startsWith('DELETE FROM "user"')) {
          this.accountDeleted = true;
          changes = 1;
        }
        return { success: true, results: [] as T[], meta: { changes, last_row_id: 0 } };
      },
    };
    return statement as unknown as D1PreparedStatement;
  }

  async batch<T = unknown>(): Promise<Array<{ results: T[]; meta: { changes: number; last_row_id: number } }>> { return []; }
  async exec(): Promise<unknown> { return undefined; }
}

class MemoryR2 {
  readonly objects = new Map<string, { value: string; customMetadata: Record<string, string> }>();
  failDeletes = 0;
  async put(key: string, value: string | ArrayBuffer | ArrayBufferView, options?: { customMetadata?: Record<string, string> }) {
    const content = typeof value === "string" ? value : new TextDecoder().decode(value instanceof ArrayBuffer ? value : value as ArrayBufferView);
    this.objects.set(key, { value: content, customMetadata: options?.customMetadata ?? {} });
  }
  async get(key: string) {
    const value = this.objects.get(key);
    return value ? { customMetadata: value.customMetadata, text: async () => value.value } : null;
  }
  async delete(key: string) {
    if (this.failDeletes > 0) { this.failDeletes--; throw new Error("temporary R2 fault"); }
    this.objects.delete(key);
  }
}

function memoryEnv() {
  const DB = new MemoryD1();
  const WORKSPACE_RUNS = new MemoryR2();
  return { DB, WORKSPACE_RUNS, env: { DB, WORKSPACE_RUNS } as AuthEnvironment & { DB: D1Binding; WORKSPACE_RUNS: AuthEnvironment["WORKSPACE_RUNS"] & {} } };
}

function batch(run: ReturnType<typeof makeRun>, parentRunId: string | null = null) {
  return parseSyncBatch({ project: { id: "default", name: "My experiments" }, runs: [{ run, parentRunId }] });
}

test("validates scientific run bounds and rejects mismatched payloads before storage", () => {
  const valid = batch(makeRun());
  assert.equal(valid.runs[0].run.id, runId);
  assert.throws(() => batch({ ...makeRun(), result: { ...makeRun().result, grid: [[Number.NaN]] } }), WorkspaceError);
  assert.throws(() => batch({ ...makeRun(), config: { ...makeRun().config, seed: 43 } }), WorkspaceError);
  assert.throws(() => batch({ ...makeRun(), config: { ...makeRun().config, hyperparameters: { C: 100_001 } } }), WorkspaceError);
});

test("sync retries are hash-idempotent and same-ID content edits conflict", async () => {
  const { env } = memoryEnv();
  const first = await syncBatch(env, "user-a", batch(makeRun()));
  const retry = await syncBatch(env, "user-a", batch(makeRun()));
  assert.equal(first.results[0].status, "synced");
  assert.equal(retry.results[0].status, "already-synced");
  await assert.rejects(syncBatch(env, "user-a", batch(makeRun(runId, "Edited content"))), (error: unknown) => error instanceof WorkspaceError && error.status === 409);
  assert.equal((await getRun(env, "user-a", runId)).title, "Local logistic regression");
});

test("run reads are scoped to the session owner and verify private object hashes", async () => {
  const { env, WORKSPACE_RUNS } = memoryEnv();
  await syncBatch(env, "user-a", batch(makeRun()));
  await assert.rejects(getRun(env, "user-b", runId), (error: unknown) => error instanceof WorkspaceError && error.status === 404);
  const object = [...WORKSPACE_RUNS.objects.values()][0]!;
  WORKSPACE_RUNS.objects.set([...WORKSPACE_RUNS.objects.keys()][0], { ...object, value: object.value.replace("Local logistic", "Changed logistic") });
  await assert.rejects(getRun(env, "user-a", runId), (error: unknown) => error instanceof WorkspaceError && error.code === "RUN_OBJECT_MISMATCH");
});

test("child runs require a ready parent in the same account project", async () => {
  const { env } = memoryEnv();
  await assert.rejects(syncBatch(env, "user-a", batch(makeRun(), parentId)), (error: unknown) => error instanceof WorkspaceError && error.code === "PARENT_NOT_SYNCED");
  await syncBatch(env, "user-a", batch(makeRun(parentId, "Parent")));
  await syncBatch(env, "user-a", batch(makeRun(runId, "Child"), parentId));
  assert.equal((await getRun(env, "user-a", runId)).title, "Child");
});

test("deletion hides a run immediately and leaves failed R2 cleanup retryable", async () => {
  const { env, WORKSPACE_RUNS } = memoryEnv();
  await syncBatch(env, "user-a", batch(makeRun()));
  WORKSPACE_RUNS.failDeletes = 1;
  assert.deepEqual(await deleteRun(env, "user-a", runId), { objectDeleted: false });
  await assert.rejects(getRun(env, "user-a", runId), (error: unknown) => error instanceof WorkspaceError && error.status === 404);
  assert.deepEqual(await deleteRun(env, "user-a", runId), { objectDeleted: true });
  await assert.rejects(getRun(env, "user-a", runId), (error: unknown) => error instanceof WorkspaceError && error.status === 404);
});

test("interrupted pending uploads remain deletable and release their quota", async () => {
  const { env } = memoryEnv();
  await syncBatch(env, "user-a", batch(makeRun()));
  env.DB.runs.get(runId)!.status = "pending";
  assert.deepEqual(await deleteRun(env, "user-a", runId), { objectDeleted: true });
  assert.equal(env.DB.runs.get(runId)?.status, "deleted");
});

test("account deletion locks new syncs and stays retryable when R2 cleanup is partial", async () => {
  const { env, DB, WORKSPACE_RUNS } = memoryEnv();
  await syncBatch(env, "user-a", batch(makeRun()));
  WORKSPACE_RUNS.failDeletes = 1;
  assert.deepEqual(await deletePrivateAccount(env, "user-a"), { accountDeleted: false, cleanupPending: 1, syncsInFlight: 0 });
  assert.equal(DB.accountStates.get("user-a"), "deleting");
  await assert.rejects(syncBatch(env, "user-a", batch(makeRun("b92e1cf2-8a77-48c8-95e2-ea2026ed5117"))), (error: unknown) => error instanceof WorkspaceError && error.code === "ACCOUNT_DELETION_IN_PROGRESS");
  assert.deepEqual(await deletePrivateAccount(env, "user-a"), { accountDeleted: true, cleanupPending: 0, syncsInFlight: 0 });
  assert.equal(DB.accountDeleted, true);
});

test("account cleanup waits for a live sync lease before deleting R2 objects", async () => {
  const { env, DB, WORKSPACE_RUNS } = memoryEnv();
  await syncBatch(env, "user-a", batch(makeRun()));
  DB.leases.set("user-a:in-flight", { ownerId: "user-a", expiresAt: Date.now() + 60_000 });
  assert.deepEqual(await deletePrivateAccount(env, "user-a"), { accountDeleted: false, cleanupPending: 1, syncsInFlight: 1 });
  assert.equal(WORKSPACE_RUNS.objects.size, 1);
  DB.leases.delete("user-a:in-flight");
  assert.deepEqual(await deletePrivateAccount(env, "user-a"), { accountDeleted: true, cleanupPending: 0, syncsInFlight: 0 });
});
