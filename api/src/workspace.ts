import { z } from "zod";
import type { AuthEnvironment, D1Binding } from "./auth.js";

export const MAX_SYNC_BATCH_RUNS = 25;
export const MAX_SYNC_BATCH_BYTES = 12 * 1024 * 1024;
export const MAX_SYNC_RUN_BYTES = 2 * 1024 * 1024;
export const MAX_ACCOUNT_RUN_BYTES = 10 * 1024 * 1024;
export const MAX_ACCOUNT_RUNS = 25;
const SYNC_LEASE_TTL_MS = 30 * 60 * 1000;
const MAX_ACTIVE_SYNC_LEASES = 2;

const Finite = z.number().finite();
const Uuid = z.uuid();
const Point = z.tuple([Finite, Finite]);
const Grid = z.array(z.array(Finite).max(120)).max(120);
const ClassConfig = z.strictObject({
  family: z.literal("classification"), algorithm: z.enum(["logistic-regression", "gaussian-nb", "decision-tree", "knn", "random-forest"]),
  dataset_name: z.literal("blobs"), hyperparameters: z.record(z.string(), Finite), noise: Finite,
  n_samples: z.number().int(), resolution: z.number().int(), seed: z.number().int(),
});
const RegressionConfig = z.strictObject({
  family: z.literal("regression"), algorithm: z.enum(["linear-regression", "ridge", "lasso", "elastic-net", "svr-linear", "svr-rbf", "svr-poly", "decision-tree-regressor"]),
  dataset_name: z.literal("sine"), hyperparameters: z.record(z.string(), Finite), noise: Finite,
  n_samples: z.number().int(), resolution: z.number().int(), seed: z.number().int(),
});
const Config = z.discriminatedUnion("family", [ClassConfig, RegressionConfig]);
const Result = z.strictObject({
  grid: Grid,
  algorithm: z.string().min(1).max(80),
  cache_hit: z.boolean(),
  points: z.strictObject({ X: z.array(Point).max(1000), y: z.array(Finite).max(1000) }),
  grid_bounds: z.strictObject({ x_min: Finite, x_max: Finite, y_min: Finite, y_max: Finite }),
  viz_metadata: z.strictObject({
    original_features: z.number().int().positive(), displayed_dimensions: z.number().int().positive(), scaled: z.boolean(),
    pca_applied: z.boolean(), explained_variance_ratio: z.array(Finite).max(32).nullable(),
    total_variance_explained: Finite.nullable(), class_names: z.array(z.string().max(80)).max(32).optional(),
  }).nullable().optional(),
  contour_lines: z.array(z.array(Point).max(5000)).max(5000).optional(),
  uncertainty_grid: Grid.nullable().optional(),
});
const Snapshot = z.strictObject({
  schema_version: z.literal(1), id: Uuid, created_at: z.iso.datetime(), title: z.string().trim().min(1).max(80),
  config: Config, result: Result,
  provenance: z.strictObject({
    engine: z.literal("Pyodide Web Worker"), pyodide_version: z.string().min(1).max(40), python_version: z.string().min(1).max(40),
    scikit_learn_version: z.string().min(1).max(40), scikit_image_version: z.string().max(40).nullable(),
    numpy_version: z.string().min(1).max(40), seed: z.number().int(), ml_core_sha256: z.string().regex(/^[a-f0-9]{64}$/i),
  }), byte_length: z.number().int().positive().max(MAX_SYNC_RUN_BYTES),
});

export const SyncBatchSchema = z.strictObject({
  project: z.strictObject({ id: z.union([z.literal("default"), Uuid]), name: z.string().trim().min(1).max(60).refine((name) => !/[\u0000-\u001f\u007f]/.test(name)) }),
  runs: z.array(z.strictObject({ run: Snapshot, parentRunId: Uuid.nullable() })).min(1).max(MAX_SYNC_BATCH_RUNS),
});

export const RunManifestSchema = z.strictObject({
  id: Uuid, projectId: z.union([z.literal("default"), Uuid]), parentRunId: Uuid.nullable(), title: z.string().min(1).max(80),
  schemaVersion: z.literal(1), payloadSha256: z.string().regex(/^[a-f0-9]{64}$/), payloadBytes: z.number().int().positive().max(MAX_SYNC_RUN_BYTES),
  createdAt: z.iso.datetime(), syncedAt: z.iso.datetime(), status: z.enum(["pending", "ready", "deleting"]),
});
export const RunListSchema = z.strictObject({ runs: z.array(RunManifestSchema).max(25), nextCursor: z.string().nullable() });
export const SyncBatchResultSchema = z.strictObject({
  results: z.array(z.strictObject({ id: Uuid, status: z.enum(["synced", "already-synced"]), payloadSha256: z.string().regex(/^[a-f0-9]{64}$/) })).max(MAX_SYNC_BATCH_RUNS),
});
export const WorkspaceProjectListSchema = z.strictObject({
  projects: z.array(z.strictObject({
    id: z.union([z.literal("default"), Uuid]), name: z.string().min(1).max(60), createdAt: z.iso.datetime(),
    runCount: z.number().int().nonnegative(),
  })).max(11),
});

export type WorkspaceRun = z.infer<typeof Snapshot>;
export type SyncBatch = z.infer<typeof SyncBatchSchema>;
export type RunManifest = z.infer<typeof RunManifestSchema>;

export class WorkspaceError extends Error {
  constructor(readonly status: number, readonly code: string, message: string, readonly retryable = false) {
    super(message);
  }
}

function verifyRun(run: WorkspaceRun): void {
  const { config, result, provenance } = run;
  if (run.byte_length > MAX_SYNC_RUN_BYTES || JSON.stringify(run).length > MAX_SYNC_RUN_BYTES) {
    throw new WorkspaceError(413, "RUN_TOO_LARGE", "A run snapshot exceeds the 2 MiB limit.");
  }
  if (config.n_samples < 10 || config.n_samples > 1000 || config.resolution < 10 || config.resolution > 120
    || config.noise < 0 || config.noise > 5 || config.seed !== 42) {
    throw new WorkspaceError(422, "RUN_OUT_OF_BOUNDS", "The run configuration is outside the supported local preview limits.");
  }
  const h = config.hyperparameters;
  const allowed = config.family === "classification"
    ? config.algorithm === "logistic-regression" ? ["C"]
      : config.algorithm === "gaussian-nb" ? ["var_smoothing"]
        : config.algorithm === "decision-tree" ? ["max_depth"]
          : config.algorithm === "knn" ? ["n_neighbors"] : ["n_estimators"]
    : config.algorithm === "ridge" || config.algorithm === "lasso" ? ["alpha"]
      : config.algorithm === "elastic-net" ? ["alpha", "l1_ratio"]
        : config.algorithm === "svr-poly" ? ["C", "degree"]
          : config.algorithm === "decision-tree-regressor" ? ["max_depth"]
            : ["svr-linear", "svr-rbf"].includes(config.algorithm) ? ["C"] : [];
  if (Object.keys(h).some((key) => !allowed.includes(key))) throw new WorkspaceError(422, "INVALID_HYPERPARAMETERS", "Run hyperparameters do not match the selected algorithm.");
  const inRange = (key: string, min: number, max: number, integer = false) => {
    const value = h[key];
    return value !== undefined && value >= min && value <= max && (!integer || Number.isInteger(value));
  };
  const badParameters = config.family === "classification"
    ? config.algorithm === "logistic-regression" ? !inRange("C", Number.EPSILON, 10_000)
      : config.algorithm === "gaussian-nb" ? !inRange("var_smoothing", 0, 1)
        : config.algorithm === "decision-tree" ? !inRange("max_depth", 1, 20, true)
          : config.algorithm === "knn" ? !inRange("n_neighbors", 1, Math.min(30, config.n_samples - 1), true)
            : !inRange("n_estimators", 1, 100, true)
    : config.algorithm === "ridge" ? !inRange("alpha", Number.EPSILON, 100)
      : config.algorithm === "lasso" ? !inRange("alpha", 0.01, 100)
        : config.algorithm === "elastic-net" ? !inRange("alpha", 0.01, 100) || !inRange("l1_ratio", 0, 1)
          : config.algorithm === "svr-poly" ? !inRange("C", 0.01, 100) || !inRange("degree", 2, 5, true)
            : config.algorithm === "svr-linear" || config.algorithm === "svr-rbf" ? !inRange("C", 0.01, 100)
              : !inRange("max_depth", 1, 20, true);
  if (badParameters) throw new WorkspaceError(422, "INVALID_HYPERPARAMETERS", "Run hyperparameters are outside the supported bounds.");
  if (config.family === "regression" && ["svr-linear", "svr-rbf", "svr-poly"].includes(config.algorithm)
    && config.n_samples * config.resolution * config.resolution * 2 > 15_000_000) {
    throw new WorkspaceError(422, "RUN_OUT_OF_BOUNDS", "The saved SVR preview exceeds its validated prediction-work limit.");
  }
  if (result.algorithm !== config.algorithm || result.grid.length !== config.resolution
    || result.grid.some((row) => row.length !== config.resolution)
    || result.points.X.length !== config.n_samples || result.points.y.length !== config.n_samples
    || result.grid_bounds.x_min >= result.grid_bounds.x_max || result.grid_bounds.y_min >= result.grid_bounds.y_max
    || provenance.seed !== config.seed) {
    throw new WorkspaceError(422, "RUN_INCONSISTENT", "Run inputs, output shapes, and provenance do not match.");
  }
  if ((config.family === "classification") !== Array.isArray(result.contour_lines)
    || (config.family === "regression" && result.contour_lines !== undefined)
    || (config.family === "classification" && result.uncertainty_grid !== undefined)) {
    throw new WorkspaceError(422, "RUN_INCONSISTENT", "The result representation does not match its task family.");
  }
  if (config.family === "classification"
    ? result.grid.some((row) => row.some((value) => value < 0 || value > 1)) || result.points.y.some((value) => value !== 0 && value !== 1)
    : result.points.y.some((value) => !Number.isFinite(value))
      || (result.uncertainty_grid != null && (result.uncertainty_grid.length !== config.resolution
        || result.uncertainty_grid.some((row) => row.length !== config.resolution)))) {
    throw new WorkspaceError(422, "RUN_INVALID_VALUES", "The run contains values outside its supported scientific output range.");
  }
}

export function parseSyncBatch(input: unknown): SyncBatch {
  const parsed = SyncBatchSchema.safeParse(input);
  if (!parsed.success) throw new WorkspaceError(422, "INVALID_SYNC_BATCH", "The sync batch does not match the supported workspace schema.");
  for (const entry of parsed.data.runs) verifyRun(entry.run);
  const ids = new Set<string>();
  for (const { run } of parsed.data.runs) {
    if (ids.has(run.id)) throw new WorkspaceError(422, "DUPLICATE_RUN_ID", "A sync batch cannot contain a run ID more than once.");
    ids.add(run.id);
  }
  return parsed.data;
}

async function digest(value: string): Promise<string> {
  const bytes = await crypto.subtle.digest("SHA-256", new TextEncoder().encode(value));
  return [...new Uint8Array(bytes)].map((byte) => byte.toString(16).padStart(2, "0")).join("");
}

type DbRun = {
  id: string; projectId: string; parentRunId: string | null; title: string; schemaVersion: number;
  payloadSha256: string; payloadBytes: number; objectKey: string; status: "pending" | "ready" | "deleting" | "deleted";
  createdAt: number; syncedAt: number; deletedAt: number | null;
};

function assertStorage(env: AuthEnvironment): asserts env is AuthEnvironment & { DB: D1Binding; WORKSPACE_RUNS: NonNullable<AuthEnvironment["WORKSPACE_RUNS"]> } {
  if (!env.DB || !env.WORKSPACE_RUNS) throw new WorkspaceError(503, "PERSISTENCE_NOT_CONFIGURED", "Private workspace sync is not configured for this environment.", true);
}

async function ensureProject(env: AuthEnvironment & { DB: D1Binding }, ownerId: string, project: SyncBatch["project"]): Promise<void> {
  const now = Date.now();
  try {
    await env.DB.prepare(`INSERT INTO workspace_projects (ownerId, id, name, revision, createdAt, updatedAt)
      VALUES (?, ?, ?, 1, ?, ?) ON CONFLICT(ownerId, id) DO NOTHING`).bind(ownerId, project.id, project.name, now, now).run();
  } catch (error) {
    if (await accountIsDeleting(env, ownerId)) throw accountDeletionConflict();
    if (error instanceof Error && error.message.includes("workspace project quota exceeded")) {
      throw new WorkspaceError(409, "PROJECT_LIMIT_REACHED", "The account project limit has been reached.");
    }
    throw error;
  }
  const saved = await env.DB.prepare("SELECT name, deletedAt FROM workspace_projects WHERE ownerId = ? AND id = ?")
    .bind(ownerId, project.id).first<{ name: string; deletedAt: number | null }>();
  if (!saved || saved.deletedAt !== null || saved.name !== project.name) {
    throw new WorkspaceError(409, "PROJECT_CONFLICT", "The cloud project ID already belongs to different project metadata.");
  }
}

async function accountIsDeleting(env: AuthEnvironment & { DB: D1Binding }, ownerId: string): Promise<boolean> {
  const state = await env.DB.prepare("SELECT status FROM workspace_account_state WHERE ownerId = ?")
    .bind(ownerId).first<{ status: string }>();
  return state?.status === "deleting";
}

function accountDeletionConflict(): WorkspaceError {
  return new WorkspaceError(409, "ACCOUNT_DELETION_IN_PROGRESS", "Private workspace deletion is in progress. Retry account deletion to finish removing stored data.");
}

async function ensureAccountActive(env: AuthEnvironment & { DB: D1Binding }, ownerId: string): Promise<void> {
  await env.DB.prepare(`INSERT INTO workspace_account_state (ownerId, status, updatedAt) VALUES (?, 'active', ?)
    ON CONFLICT(ownerId) DO NOTHING`).bind(ownerId, Date.now()).run();
  if (await accountIsDeleting(env, ownerId)) throw accountDeletionConflict();
}

async function readParent(env: AuthEnvironment & { DB: D1Binding }, ownerId: string, parentRunId: string, projectId: string): Promise<void> {
  const parent = await env.DB.prepare("SELECT projectId, status FROM workspace_runs WHERE ownerId = ? AND id = ?")
    .bind(ownerId, parentRunId).first<{ projectId: string; status: string }>();
  if (!parent || parent.status !== "ready" || parent.projectId !== projectId) {
    throw new WorkspaceError(409, "PARENT_NOT_SYNCED", "Sync the parent run in the same project before syncing this child run.");
  }
}

async function acquireSyncLease(env: AuthEnvironment & { DB: D1Binding }, ownerId: string): Promise<string> {
  const leaseId = crypto.randomUUID();
  const now = Date.now();
  await env.DB.prepare("DELETE FROM workspace_sync_leases WHERE ownerId = ? AND expiresAt <= ?").bind(ownerId, now).run();
  const result = await env.DB.prepare(`INSERT INTO workspace_sync_leases (ownerId, leaseId, expiresAt, createdAt)
    SELECT ?, ?, ?, ? WHERE EXISTS (SELECT 1 FROM workspace_account_state WHERE ownerId = ? AND status = 'active')
    AND (SELECT count(*) FROM workspace_sync_leases WHERE ownerId = ? AND expiresAt > ?) < ?`)
    .bind(ownerId, leaseId, now + SYNC_LEASE_TTL_MS, now, ownerId, ownerId, now, MAX_ACTIVE_SYNC_LEASES).run();
  if (result.meta.changes !== 1) {
    if (await accountIsDeleting(env, ownerId)) throw accountDeletionConflict();
    throw new WorkspaceError(429, "SYNC_CONCURRENCY_LIMIT", "Two private sync batches are already active for this account. Retry after one completes.", true);
  }
  return leaseId;
}

async function renewSyncLease(env: AuthEnvironment & { DB: D1Binding }, ownerId: string, leaseId: string): Promise<void> {
  const result = await env.DB.prepare(`UPDATE workspace_sync_leases SET expiresAt = ? WHERE ownerId = ? AND leaseId = ?
    AND expiresAt > ? AND EXISTS (SELECT 1 FROM workspace_account_state WHERE ownerId = ? AND status = 'active')`)
    .bind(Date.now() + SYNC_LEASE_TTL_MS, ownerId, leaseId, Date.now(), ownerId).run();
  if (result.meta.changes !== 1) throw accountDeletionConflict();
}

async function releaseSyncLease(env: AuthEnvironment & { DB: D1Binding }, ownerId: string, leaseId: string): Promise<void> {
  await env.DB.prepare("DELETE FROM workspace_sync_leases WHERE ownerId = ? AND leaseId = ?").bind(ownerId, leaseId).run();
}

export async function syncBatch(env: AuthEnvironment, ownerId: string, batch: SyncBatch): Promise<{ results: Array<{ id: string; status: "synced" | "already-synced"; payloadSha256: string }> }> {
  assertStorage(env);
  await ensureAccountActive(env, ownerId);
  const leaseId = await acquireSyncLease(env, ownerId);
  try {
    await ensureProject(env, ownerId, batch.project);
    const results: Array<{ id: string; status: "synced" | "already-synced"; payloadSha256: string }> = [];
    for (const { run, parentRunId } of batch.runs) {
      await renewSyncLease(env, ownerId, leaseId);
      if (parentRunId) await readParent(env, ownerId, parentRunId, batch.project.id);
      const payload = JSON.stringify(run);
      const payloadBytes = new TextEncoder().encode(payload).byteLength;
      if (payloadBytes > MAX_SYNC_RUN_BYTES) throw new WorkspaceError(413, "RUN_TOO_LARGE", "A run snapshot exceeds the 2 MiB limit.");
      const payloadSha256 = await digest(payload);
      const objectKey = `private/${ownerId}/runs/${run.id}/${payloadSha256}.json`;
      let existing = await env.DB.prepare("SELECT * FROM workspace_runs WHERE ownerId = ? AND id = ?")
        .bind(ownerId, run.id).first<DbRun>();
      if (existing?.status === "deleted") throw new WorkspaceError(410, "RUN_DELETED", "A deleted cloud run ID cannot be reused.");
      if (existing?.status === "deleting") throw new WorkspaceError(409, "RUN_DELETING", "This run is being removed from private storage; retry deletion before syncing it again.");
      if (existing && existing.payloadSha256 !== payloadSha256) {
        throw new WorkspaceError(409, "RUN_ID_CONFLICT", "This immutable run ID already exists with different content.");
      }
      if (!existing) {
        const now = Date.now();
        try {
          await env.DB.prepare(`INSERT INTO workspace_runs
            (ownerId, id, projectId, parentRunId, title, schemaVersion, payloadSha256, payloadBytes, objectKey, status, createdAt, syncedAt)
            VALUES (?, ?, ?, ?, ?, 1, ?, ?, ?, 'pending', ?, ?)`)
            .bind(ownerId, run.id, batch.project.id, parentRunId, run.title, payloadSha256, payloadBytes, objectKey, Date.parse(run.created_at), now).run();
        } catch {
          const raced = await env.DB.prepare("SELECT payloadSha256, status FROM workspace_runs WHERE ownerId = ? AND id = ?")
            .bind(ownerId, run.id).first<{ payloadSha256: string; status: string }>();
          if (await accountIsDeleting(env, ownerId)) throw accountDeletionConflict();
          if (!raced || raced.payloadSha256 !== payloadSha256 || raced.status === "deleted" || raced.status === "deleting") {
            throw new WorkspaceError(409, "SYNC_CONFLICT", "The account quota was reached or another device saved conflicting run content.");
          }
        }
        existing = await env.DB.prepare("SELECT * FROM workspace_runs WHERE ownerId = ? AND id = ?")
          .bind(ownerId, run.id).first<DbRun>();
      }
      if (!existing) throw new WorkspaceError(503, "SYNC_METADATA_UNAVAILABLE", "The run metadata could not be confirmed; retry this sync.", true);
      const storedObject = await env.WORKSPACE_RUNS.get(existing.objectKey);
      if (existing.status !== "ready" || !storedObject) {
        await env.WORKSPACE_RUNS.put(objectKey, payload, {
          httpMetadata: { contentType: "application/json", cacheControl: "private, no-store" },
          customMetadata: { sha256: payloadSha256, ownerId, runId: run.id },
        });
        await env.DB.prepare("UPDATE workspace_runs SET status = 'ready', syncedAt = ? WHERE ownerId = ? AND id = ? AND payloadSha256 = ? AND status = 'pending'")
          .bind(Date.now(), ownerId, run.id, payloadSha256).run();
        const ready = await env.DB.prepare("SELECT status FROM workspace_runs WHERE ownerId = ? AND id = ?").bind(ownerId, run.id).first<{ status: string }>();
        if (ready?.status !== "ready") {
          await env.WORKSPACE_RUNS.delete(objectKey);
          throw new WorkspaceError(409, "RUN_DELETE_RACE", "This run was deleted while sync was in progress.");
        }
        results.push({ id: run.id, status: "synced", payloadSha256 });
      } else {
        results.push({ id: run.id, status: "already-synced", payloadSha256 });
      }
    }
    return SyncBatchResultSchema.parse({ results });
  } finally {
    await releaseSyncLease(env, ownerId, leaseId);
  }
}

export async function listRuns(env: AuthEnvironment, ownerId: string, url: URL): Promise<{ runs: RunManifest[]; nextCursor: string | null }> {
  assertStorage(env);
  const allowedQueryKeys = new Set(["projectId", "limit", "cursor"]);
  for (const key of url.searchParams.keys()) {
    if (!allowedQueryKeys.has(key) || url.searchParams.getAll(key).length !== 1) {
      throw new WorkspaceError(400, "INVALID_QUERY", "Run listing accepts one projectId, limit, and cursor value at most.");
    }
  }
  const projectId = url.searchParams.get("projectId");
  if (projectId !== null && projectId !== "default" && !Uuid.safeParse(projectId).success) throw new WorkspaceError(400, "INVALID_PROJECT_ID", "The project filter is invalid.");
  const rawLimit = url.searchParams.get("limit") ?? "25";
  if (!/^\d{1,2}$/.test(rawLimit) || Number(rawLimit) < 1 || Number(rawLimit) > 25) throw new WorkspaceError(400, "INVALID_PAGE_SIZE", "Page size must be from 1 to 25.");
  const limit = Number(rawLimit);
  const cursor = url.searchParams.get("cursor");
  let cursorDate: number | null = null;
  let cursorId: string | null = null;
  if (cursor) {
    const match = /^([0-9]{1,16}):([0-9a-f-]{36})$/i.exec(cursor);
    if (!match) throw new WorkspaceError(400, "INVALID_CURSOR", "The run page cursor is invalid.");
    cursorDate = Number(match[1]); cursorId = match[2];
  }
  const rows = projectId !== null
    ? await env.DB.prepare(`SELECT id, projectId, parentRunId, title, schemaVersion, payloadSha256, payloadBytes, createdAt, syncedAt, status
        FROM workspace_runs WHERE ownerId = ? AND projectId = ? AND status != 'deleted'
        AND (? IS NULL OR createdAt < ? OR (createdAt = ? AND id < ?)) ORDER BY createdAt DESC, id DESC LIMIT ?`)
      .bind(ownerId, projectId, cursorDate, cursorDate, cursorDate, cursorId, limit + 1).all<Record<string, unknown>>()
    : await env.DB.prepare(`SELECT id, projectId, parentRunId, title, schemaVersion, payloadSha256, payloadBytes, createdAt, syncedAt, status
        FROM workspace_runs WHERE ownerId = ? AND status != 'deleted'
        AND (? IS NULL OR createdAt < ? OR (createdAt = ? AND id < ?)) ORDER BY createdAt DESC, id DESC LIMIT ?`)
      .bind(ownerId, cursorDate, cursorDate, cursorDate, cursorId, limit + 1).all<Record<string, unknown>>();
  const more = rows.results.length > limit;
  const selected = rows.results.slice(0, limit).map((row) => ({
    id: String(row.id), projectId: String(row.projectId), parentRunId: row.parentRunId === null ? null : String(row.parentRunId),
    title: String(row.title), schemaVersion: 1 as const, payloadSha256: String(row.payloadSha256), payloadBytes: Number(row.payloadBytes),
    createdAt: new Date(Number(row.createdAt)).toISOString(), syncedAt: new Date(Number(row.syncedAt)).toISOString(),
    status: String(row.status) as "pending" | "ready" | "deleting",
  }));
  const last = selected.at(-1);
  return RunListSchema.parse({ runs: selected, nextCursor: more && last ? `${Date.parse(last.createdAt)}:${last.id}` : null });
}

export async function listProjects(env: AuthEnvironment, ownerId: string): Promise<z.infer<typeof WorkspaceProjectListSchema>> {
  assertStorage(env);
  const rows = await env.DB.prepare(`SELECT p.id, p.name, p.createdAt, count(CASE WHEN r.status != 'deleted' THEN 1 END) AS runCount
    FROM workspace_projects AS p LEFT JOIN workspace_runs AS r ON r.ownerId = p.ownerId AND r.projectId = p.id
    WHERE p.ownerId = ? AND p.deletedAt IS NULL GROUP BY p.ownerId, p.id, p.name, p.createdAt ORDER BY p.createdAt ASC, p.id ASC LIMIT 11`)
    .bind(ownerId).all<Record<string, unknown>>();
  return WorkspaceProjectListSchema.parse({ projects: rows.results.map((row) => ({
    id: String(row.id), name: String(row.name), createdAt: new Date(Number(row.createdAt)).toISOString(), runCount: Number(row.runCount),
  })) });
}

async function findRun(env: AuthEnvironment & { DB: D1Binding }, ownerId: string, runId: string): Promise<DbRun> {
  if (!Uuid.safeParse(runId).success) throw new WorkspaceError(404, "RUN_NOT_FOUND", "No accessible run exists.");
  const row = await env.DB.prepare("SELECT * FROM workspace_runs WHERE ownerId = ? AND id = ?")
    .bind(ownerId, runId).first<DbRun>();
  if (!row) throw new WorkspaceError(404, "RUN_NOT_FOUND", "No accessible run exists.");
  return row;
}

export async function getRun(env: AuthEnvironment, ownerId: string, runId: string): Promise<WorkspaceRun> {
  assertStorage(env);
  const row = await findRun(env, ownerId, runId);
  if (row.status !== "ready" || row.deletedAt !== null) throw new WorkspaceError(404, "RUN_NOT_FOUND", "No accessible run exists.");
  const object = await env.WORKSPACE_RUNS.get(row.objectKey);
  if (!object) throw new WorkspaceError(503, "RUN_OBJECT_MISSING", "The private run artifact is temporarily unavailable.", true);
  if (object.customMetadata?.sha256 !== row.payloadSha256 || object.customMetadata?.ownerId !== ownerId || object.customMetadata?.runId !== runId) {
    throw new WorkspaceError(503, "RUN_OBJECT_MISMATCH", "The private run artifact could not be verified.", true);
  }
  const payload = await object.text();
  if (new TextEncoder().encode(payload).byteLength !== row.payloadBytes || await digest(payload) !== row.payloadSha256) {
    throw new WorkspaceError(503, "RUN_OBJECT_MISMATCH", "The private run artifact failed its integrity check.", true);
  }
  return Snapshot.parse(JSON.parse(payload));
}

export async function deleteRun(env: AuthEnvironment, ownerId: string, runId: string): Promise<{ objectDeleted: boolean }> {
  assertStorage(env);
  const row = await findRun(env, ownerId, runId);
  if (row.status !== "deleted" && row.status !== "deleting") {
    await env.DB.prepare("UPDATE workspace_runs SET status = 'deleting', deletedAt = ?, syncedAt = ? WHERE ownerId = ? AND id = ? AND status IN ('pending', 'ready')")
      .bind(Date.now(), Date.now(), ownerId, runId).run();
  }
  try {
    await env.WORKSPACE_RUNS.delete(row.objectKey);
    await env.DB.prepare("UPDATE workspace_runs SET status = 'deleted', syncedAt = ? WHERE ownerId = ? AND id = ? AND status = 'deleting'")
      .bind(Date.now(), ownerId, runId).run();
    return { objectDeleted: true };
  } catch {
    return { objectDeleted: false };
  }
}

export async function deletePrivateAccount(env: AuthEnvironment, ownerId: string): Promise<{ accountDeleted: boolean; cleanupPending: number; syncsInFlight: number }> {
  assertStorage(env);
  const now = Date.now();
  await env.DB.prepare(`INSERT INTO workspace_account_state (ownerId, status, updatedAt) VALUES (?, 'deleting', ?)
    ON CONFLICT(ownerId) DO UPDATE SET status = 'deleting', updatedAt = excluded.updatedAt`).bind(ownerId, now).run();
  await env.DB.prepare(`UPDATE workspace_runs SET status = 'deleting', deletedAt = COALESCE(deletedAt, ?), syncedAt = ?
    WHERE ownerId = ? AND status != 'deleted'`).bind(now, now, ownerId).run();
  await env.DB.prepare("DELETE FROM workspace_sync_leases WHERE ownerId = ? AND expiresAt <= ?").bind(ownerId, now).run();
  const leases = await env.DB.prepare("SELECT leaseId, expiresAt FROM workspace_sync_leases WHERE ownerId = ? AND expiresAt > ?")
    .bind(ownerId, now).all<{ leaseId: string; expiresAt: number }>();
  if (leases.results.length > 0) {
    const remaining = await env.DB.prepare("SELECT id FROM workspace_runs WHERE ownerId = ? AND status != 'deleted'")
      .bind(ownerId).all<{ id: string }>();
    return { accountDeleted: false, cleanupPending: remaining.results.length, syncsInFlight: leases.results.length };
  }
  const objects = await env.DB.prepare("SELECT id, objectKey FROM workspace_runs WHERE ownerId = ? AND status != 'deleted'")
    .bind(ownerId).all<{ id: string; objectKey: string }>();
  let cleanupPending = 0;
  for (const run of objects.results) {
    try {
      await env.WORKSPACE_RUNS.delete(run.objectKey);
      await env.DB.prepare("UPDATE workspace_runs SET status = 'deleted', syncedAt = ? WHERE ownerId = ? AND id = ?")
        .bind(Date.now(), ownerId, run.id).run();
    } catch {
      cleanupPending++;
    }
  }
  if (cleanupPending > 0) return { accountDeleted: false, cleanupPending, syncsInFlight: 0 };
  await env.DB.prepare('DELETE FROM "user" WHERE id = ?').bind(ownerId).run();
  return { accountDeleted: true, cleanupPending: 0, syncsInFlight: 0 };
}
