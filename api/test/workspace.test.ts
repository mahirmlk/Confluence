import assert from "node:assert/strict";
import test from "node:test";
import type { AuthEnvironment, D1Binding, D1PreparedStatement } from "../src/auth.js";
import { createProject, deleteExperiment, deletePrivateAccount, deleteProject, deleteRun, getRun, listProjects, listRuns, parseSyncBatch, renameProject, syncBatch, upsertExperiment, WorkspaceError, WorkspaceExperimentUpsertSchema, WorkspaceProjectCreateSchema, WorkspaceProjectListSchema } from "../src/workspace.js";

const runId = "d73cb2f2-46bf-4af4-8f21-a26a3c778e01";
const parentId = "8ef2444e-44cc-4d87-b934-0e58886ee100";
const secondParentId = "95ff3e3a-3b18-41cc-9033-53da840288c6";
const secondProjectId = "50c711f8-e3f7-4c6a-a4b0-d0a90f59b419";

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

function makeDimReductionRun(algorithm: "pca" | "tsne" = "pca") {
  const points = Array.from({ length: 12 }, (_, index) => [index / 4, Math.sin(index / 3)]);
  const labels = Array.from({ length: 12 }, (_, index) => index % 2);
  return {
    schema_version: 1 as const, id: runId, created_at: "2026-11-30T12:00:00.000Z", title: "Local embedding",
    config: { family: "dim-reduction" as const, algorithm, dataset_name: "moons" as const,
      hyperparameters: algorithm === "tsne" ? { perplexity: 5 } : {}, noise: 0.1, n_samples: 12, resolution: 10, seed: 42, n_components: 2 as const },
    result: {
      embedding: points.map(([x, y], index) => [x + index * 0.01, y - index * 0.02]),
      algorithm, cache_hit: false, points: { X: points, y: labels },
      info: algorithm === "pca" ? { explained_variance: [0.8, 0.2], components: [[1, 0], [0, 1]] } : { kl_divergence: 0.25 },
    },
    provenance: { engine: "Pyodide Web Worker" as const, pyodide_version: "0.27.7", python_version: "3.12.7",
      scikit_learn_version: "1.6.1", scikit_image_version: null, numpy_version: "2.0.2", seed: 42, ml_core_sha256: "a".repeat(64) },
    byte_length: 2048,
  };
}

function makeClusteringRun() {
  const points = Array.from({ length: 12 }, (_, index) => [index / 5, Math.cos(index / 4)]);
  const labels = Array.from({ length: 12 }, (_, index) => index % 3);
  return {
    schema_version: 1 as const, id: runId, created_at: "2026-11-30T12:00:00.000Z", title: "Local K-Means",
    config: { family: "clustering" as const, algorithm: "kmeans" as const, dataset_name: "blobs" as const,
      hyperparameters: { n_clusters: 3 }, noise: 0.5, n_samples: 12, resolution: 10, seed: 42 },
    result: {
      label_grid: Array.from({ length: 10 }, (_, row) => Array.from({ length: 10 }, (_, col) => (row + col) % 3)),
      algorithm: "kmeans" as const, cache_hit: false, points: { X: points, y: Array.from({ length: 12 }, (_, index) => index % 2) },
      metrics: { grid_assignment: "estimator predict()" as const, sample_cluster_labels: labels, silhouette: 0.42, davies_bouldin: 0.8, calinski_harabasz: 12, inertia: 4 },
      grid_bounds: { x_min: -1, x_max: 1, y_min: -1, y_max: 1 },
      viz_metadata: { original_features: 2, displayed_dimensions: 2, scaled: true, pca_applied: false, explained_variance_ratio: null, total_variance_explained: null, class_names: ["Class 0", "Class 1"] },
    },
    provenance: { engine: "Pyodide Web Worker" as const, pyodide_version: "0.27.7", python_version: "3.12.7",
      scikit_learn_version: "1.6.1", scikit_image_version: null, numpy_version: "2.0.2", seed: 42, ml_core_sha256: "a".repeat(64) },
    byte_length: 2048,
  };
}

class MemoryD1 implements D1Binding {
  readonly projects = new Map<string, { ownerId: string; id: string; name: string; revision: number; createdAt: number; updatedAt: number; deletedAt: number | null }>();
  readonly experiments = new Map<string, { ownerId: string; id: string; projectId: string; moduleId: string; title: string; notes: string; tagsJson: string; baselineRunId: string | null; parentExperimentId: string | null; revision: number; createdAt: number; updatedAt: number; deletedAt: number | null }>();
  readonly runs = new Map<string, Record<string, unknown>>();
  readonly accountStates = new Map<string, string>();
  readonly leases = new Map<string, { ownerId: string; expiresAt: number }>();
  readonly deletedAccounts = new Set<string>();
  accountDeleted = false;

  prepare(query: string): D1PreparedStatement {
    const sql = query.replace(/\s+/g, " ").trim();
    let values: unknown[] = [];
    const statement = {
      bind: (...bound: unknown[]) => { values = bound; return statement as unknown as D1PreparedStatement; },
      first: async <T>() => {
        if (sql.startsWith("SELECT id FROM workspace_projects WHERE ownerId = ? AND id = ? AND deletedAt IS NULL")) {
          const project = this.projects.get(`${String(values[0])}:${String(values[1])}`);
          return (project && project.deletedAt === null ? { id: project.id } : null) as T | null;
        }
        if (sql.startsWith("SELECT name, deletedAt, revision FROM workspace_projects")) return (this.projects.get(`${String(values[0])}:${String(values[1])}`) ?? null) as T | null;
        if (sql.startsWith("SELECT name, deletedAt FROM workspace_projects")) return (this.projects.get(`${String(values[0])}:${String(values[1])}`) ?? null) as T | null;
        if (sql.startsWith("SELECT count(*) AS count FROM workspace_projects")) return { count: [...this.projects.values()].filter((project) => project.ownerId === values[0] && project.deletedAt === null).length } as T;
        if (sql.startsWith("SELECT count(*) AS count FROM workspace_runs")) return { count: [...this.runs.values()].filter((row) => row.ownerId === values[0] && row.projectId === values[1] && row.status !== "deleted").length } as T;
        if (sql.startsWith("SELECT id, name, revision, createdAt, updatedAt, deletedAt FROM workspace_projects")) return (this.projects.get(`${String(values[0])}:${String(values[1])}`) ?? null) as T | null;
        if (sql.startsWith("SELECT status FROM workspace_account_state")) return (this.accountStates.has(String(values[0])) ? { status: this.accountStates.get(String(values[0])) } : null) as T | null;
        if (sql.startsWith("SELECT projectId, status FROM workspace_runs")) {
          const row = this.runs.get(String(values[1]));
          return row && row.ownerId === values[0] ? { projectId: row.projectId, status: row.status } as T : null;
        }
        if (sql.startsWith("SELECT projectId, deletedAt FROM workspace_experiments")) {
          const row = this.experiments.get(`${String(values[0])}:${String(values[1])}`);
          return row ? { projectId: row.projectId, deletedAt: row.deletedAt } as T : null;
        }
        if (sql.startsWith("SELECT id FROM workspace_experiments WHERE ownerId = ? AND projectId = ? AND lower(title) = lower(?)")) {
          const row = [...this.experiments.values()].find((item) => item.ownerId === values[0] && item.projectId === values[1]
            && item.title.toLowerCase() === String(values[2]).toLowerCase() && item.deletedAt === null);
          return (row ? { id: row.id } : null) as T | null;
        }
        if (sql.startsWith("SELECT revision, deletedAt FROM workspace_experiments")) {
          const row = this.experiments.get(`${String(values[0])}:${String(values[1])}`);
          return (row ? { revision: row.revision, deletedAt: row.deletedAt } : null) as T | null;
        }
        if (sql.startsWith("SELECT * FROM workspace_experiments")) {
          return (this.experiments.get(`${String(values[0])}:${String(values[1])}`) ?? null) as T | null;
        }
        if (sql.startsWith("SELECT status FROM workspace_runs")) {
          const row = this.runs.get(String(values[1]));
          return row && row.ownerId === values[0] ? { status: row.status } as T : null;
        }
        if (sql.startsWith("SELECT payloadSha256, projectId, parentRunId, status FROM workspace_runs")) {
          const row = this.runs.get(String(values[1]));
          return row && row.ownerId === values[0] ? {
            payloadSha256: row.payloadSha256, projectId: row.projectId,
            parentRunId: row.parentRunId, status: row.status,
          } as T : null;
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
        if (sql.startsWith("INSERT INTO workspace_experiments")) {
          const ownerId = String(values[0]);
          const id = String(values[1]);
          const projectId = String(values[2]);
          const rowKey = `${ownerId}:${id}`;
          const project = this.projects.get(`${ownerId}:${projectId}`);
          const baselineRunId = values[7] === null ? null : String(values[7]);
          const parentExperimentId = values[8] === null ? null : String(values[8]);
          const baseline = baselineRunId === null ? null : this.runs.get(baselineRunId);
          const parent = parentExperimentId === null ? null : this.experiments.get(`${ownerId}:${parentExperimentId}`);
          const duplicateTitle = [...this.experiments.values()].some((item) => item.ownerId === ownerId && item.projectId === projectId
            && item.title.toLowerCase() === String(values[4]).toLowerCase() && item.deletedAt === null);
          if (this.accountStates.get(ownerId) === "active" && project?.deletedAt === null && !this.experiments.has(rowKey)
            && !duplicateTitle && (baselineRunId === null || (baseline?.ownerId === ownerId && baseline.projectId === projectId && baseline.status === "ready"))
            && (parentExperimentId === null || (parent?.projectId === projectId && parent.deletedAt === null))) {
            this.experiments.set(rowKey, {
              ownerId, id, projectId, moduleId: String(values[3]), title: String(values[4]), notes: String(values[5]), tagsJson: String(values[6]),
              baselineRunId, parentExperimentId, revision: 1, createdAt: Number(values[9]), updatedAt: Number(values[10]), deletedAt: null,
            });
            changes = 1;
          }
        } else if (sql.startsWith("UPDATE workspace_experiments SET title =")) {
          const ownerId = String(values[6]);
          const experimentId = String(values[7]);
          const projectId = String(values[8]);
          const row = this.experiments.get(`${ownerId}:${experimentId}`);
          const project = this.projects.get(`${ownerId}:${projectId}`);
          const baselineRunId = values[3] === null ? null : String(values[3]);
          const parentExperimentId = values[4] === null ? null : String(values[4]);
          const baseline = baselineRunId === null ? null : this.runs.get(baselineRunId);
          const parent = parentExperimentId === null ? null : this.experiments.get(`${ownerId}:${parentExperimentId}`);
          const duplicateTitle = [...this.experiments.values()].some((item) => item.ownerId === ownerId && item.projectId === projectId
            && item.id !== experimentId && item.title.toLowerCase() === String(values[0]).toLowerCase() && item.deletedAt === null);
          if (this.accountStates.get(ownerId) === "active" && row && row.projectId === projectId && row.deletedAt === null
            && row.revision === Number(values[9]) && project?.deletedAt === null && !duplicateTitle
            && (baselineRunId === null || (baseline?.ownerId === ownerId && baseline.projectId === projectId && baseline.status === "ready"))
            && (parentExperimentId === null || (parent?.projectId === projectId && parent.deletedAt === null))) {
            row.title = String(values[0]); row.notes = String(values[1]); row.tagsJson = String(values[2]);
            row.baselineRunId = baselineRunId; row.parentExperimentId = parentExperimentId;
            row.updatedAt = Number(values[5]); row.revision++; changes = 1;
          }
        } else if (sql.startsWith("UPDATE workspace_experiments SET deletedAt =")) {
          const ownerId = String(values[2]);
          const experimentId = String(values[3]);
          const row = this.experiments.get(`${ownerId}:${experimentId}`);
          const hasChildren = [...this.experiments.values()].some((item) => item.ownerId === ownerId && item.parentExperimentId === experimentId && item.deletedAt === null);
          if (this.accountStates.get(ownerId) === "active" && row && row.deletedAt === null && row.revision === Number(values[4]) && !hasChildren) {
            row.deletedAt = Number(values[0]); row.updatedAt = Number(values[1]); row.revision++; changes = 1;
          }
        } else if (sql.startsWith("INSERT INTO workspace_projects")) {
          const ownerId = String(values[0]);
          const id = String(values[1]);
          const key = `${ownerId}:${id}`;
          if (this.accountStates.get(ownerId) !== "deleting" && !this.projects.has(key)) {
            const now = Number(values[3]);
            this.projects.set(key, { ownerId, id, name: String(values[2]), revision: 1, createdAt: now, updatedAt: now, deletedAt: null });
            changes = 1;
          }
        } else if (sql.startsWith("UPDATE workspace_projects SET deletedAt = NULL")) {
          const ownerId = String(values[1]);
          const projectId = String(values[2]);
          const project = this.projects.get(`${ownerId}:${projectId}`);
          const hasRuns = [...this.runs.values()].some((row) => row.ownerId === ownerId && row.projectId === projectId && row.status !== "deleted");
          const hasExperiments = [...this.experiments.values()].some((row) => row.ownerId === ownerId && row.projectId === projectId && row.deletedAt === null);
          const activeProjects = [...this.projects.values()].filter((item) => item.ownerId === ownerId && item.deletedAt === null).length;
          if (this.accountStates.get(ownerId) === "active" && project && project.name === values[3] && project.deletedAt !== null
            && project.revision === Number(values[4]) && !hasRuns && !hasExperiments && activeProjects < 11) {
            project.deletedAt = null; project.revision++; project.updatedAt = Number(values[0]); changes = 1;
          }
        } else if (sql.startsWith("UPDATE workspace_projects SET name =")) {
          const project = this.projects.get(`${String(values[2])}:${String(values[3])}`);
          if (this.accountStates.get(String(values[2])) === "active" && project && project.deletedAt === null && project.revision === Number(values[4])) {
            project.name = String(values[0]); project.revision++; project.updatedAt = Number(values[1]); changes = 1;
          }
        } else if (sql.startsWith("UPDATE workspace_projects SET deletedAt =")) {
          const ownerId = String(values[2]);
          const projectId = String(values[3]);
          const project = this.projects.get(`${ownerId}:${projectId}`);
          const hasRuns = [...this.runs.values()].some((row) => row.ownerId === ownerId && row.projectId === projectId && row.status !== "deleted");
          const hasExperiments = [...this.experiments.values()].some((row) => row.ownerId === ownerId && row.projectId === projectId && row.deletedAt === null);
          if (this.accountStates.get(ownerId) === "active" && project && project.deletedAt === null && project.revision === Number(values[4]) && !hasRuns && !hasExperiments) {
            project.deletedAt = Number(values[0]); project.revision++; project.updatedAt = Number(values[1]); changes = 1;
          }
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
          const ownerId = String(values[0]);
          this.accountDeleted = true;
          this.deletedAccounts.add(ownerId);
          for (const [key, project] of this.projects) if (project.ownerId === ownerId) this.projects.delete(key);
          for (const [key, experiment] of this.experiments) if (experiment.ownerId === ownerId) this.experiments.delete(key);
          for (const [key, run] of this.runs) if (run.ownerId === ownerId) this.runs.delete(key);
          for (const [key, lease] of this.leases) if (lease.ownerId === ownerId) this.leases.delete(key);
          this.accountStates.delete(ownerId);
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
  return { DB, WORKSPACE_RUNS, env: { DB, WORKSPACE_RUNS } as AuthEnvironment & { DB: MemoryD1; WORKSPACE_RUNS: MemoryR2 } };
}

function batch(
  run: unknown,
  parentRunId: string | null = null,
  project: { id: string; name: string } = { id: "default", name: "My experiments" },
) {
  return parseSyncBatch({ project, runs: [{ run, parentRunId }] });
}

function experimentInput(overrides: Record<string, unknown> = {}) {
  return {
    schema_version: 1,
    project_id: secondProjectId,
    module_id: "classical-ml-workspace",
    title: "Baseline",
    notes: "First local experiment",
    tags: ["baseline"],
    baseline_run_id: null,
    parent_experiment_id: null,
    created_at: "2026-12-10T12:00:00.000Z",
    updated_at: "2026-12-10T12:01:00.000Z",
    expected_revision: null,
    ...overrides,
  };
}

function makeUploadedRun(algorithm: string = "logistic-regression", hyperparameters: Record<string, number> = { C: 1 }) {
  const sha = "b".repeat(64);
  const y = Array.from({ length: 10 }, (_, index) => index % 2);
  return {
    ...makeRun(),
    config: { family: "classification" as const, algorithm, dataset_name: "uploaded-csv" as const,
      hyperparameters, noise: 0 as const, n_samples: 10, resolution: 20, seed: 42,
      source_sha256: sha, source_row_count: 10, excluded_row_count: 0,
      feature_names: ["feature A", "feature B"] as [string, string], target_name: "target", class_names: ["no", "yes"] },
    result: {
      ...makeRun().result,
      algorithm,
      grid: Array.from({ length: 20 }, (_, row) => Array.from({ length: 20 }, (_, col) => (row + col) / 40)),
      viz_metadata: { original_features: 2, displayed_dimensions: 2, scaled: true, pca_applied: false,
        explained_variance_ratio: null, total_variance_explained: null, feature_names: ["feature A", "feature B"], class_names: ["no", "yes"] },
      points: { X: Array.from({ length: 10 }, (_, index) => [index / 10, index / 20]), y },
    },
    source_data: {
      X: Array.from({ length: 10 }, (_, index) => [index, index * 2]), y,
      row_ids: Array.from({ length: 10 }, (_, index) => `${sha}:${index}`),
    },
  };
}

function makeCustomPointsRun() {
  const source_X = Array.from({ length: 12 }, (_, index) => [index / 3 - 2, Math.sin(index / 2)]);
  const source_y = Array.from({ length: 12 }, (_, index) => index % 2);
  const means = [0, 1].map((column) => source_X.reduce((sum, point) => sum + point[column], 0) / source_X.length);
  const scales = [0, 1].map((column) => Math.sqrt(source_X.reduce((sum, point) => sum + (point[column] - means[column]) ** 2, 0) / source_X.length) || 1);
  return {
    ...makeRun(),
    config: { family: "classification" as const, algorithm: "logistic-regression" as const, dataset_name: "custom-points" as const,
      hyperparameters: { C: 1 }, noise: 0 as const, n_samples: 12, resolution: 20, seed: 42 as const,
      source_X, source_y, feature_names: ["Feature 1", "Feature 2"] as ["Feature 1", "Feature 2"],
      class_names: ["Blue class", "Red class"] as ["Blue class", "Red class"] },
    result: {
      ...makeRun().result,
      algorithm: "logistic-regression",
      grid: Array.from({ length: 20 }, (_, row) => Array.from({ length: 20 }, (_, col) => (row + col) / 40)),
      viz_metadata: { original_features: 2, displayed_dimensions: 2, scaled: true, pca_applied: false,
        explained_variance_ratio: null, total_variance_explained: null,
        feature_names: ["Feature 1", "Feature 2"], class_names: ["Blue class", "Red class"] },
      points: { X: source_X.map((point) => point.map((value, column) => (value - means[column]) / scales[column])), y: source_y },
    },
  };
}

function makePcaUploadedRun() {
  const run = makeUploadedRun();
  return {
    ...run,
    config: { ...run.config, feature_names: ["feature A", "feature B", "feature C", "feature D"] },
    source_data: { ...run.source_data, X: run.source_data.X.map(([a, b]) => [a, b, a + b, a - b]) },
    result: { ...run.result, viz_metadata: { original_features: 4, displayed_dimensions: 2, scaled: true, pca_applied: true,
      explained_variance_ratio: [0.6, 0.3], total_variance_explained: 0.9, feature_names: ["feature A", "feature B", "feature C", "feature D"], class_names: ["no", "yes"] } },
  };
}

test("validates scientific run bounds and rejects mismatched payloads before storage", () => {
  const valid = batch(makeRun());
  assert.equal(valid.runs[0].run.id, runId);
  assert.throws(() => batch({ ...makeRun(), result: { ...makeRun().result, grid: [[Number.NaN]] } }), WorkspaceError);
  assert.throws(() => batch({ ...makeRun(), config: { ...makeRun().config, seed: 43 } }), WorkspaceError);
  assert.throws(() => batch({ ...makeRun(), config: { ...makeRun().config, hyperparameters: { C: 100_001 } } }), WorkspaceError);
});

test("sync accepts shared seeded synthetic classification fixtures", () => {
  const run = makeRun();
  for (const dataset_name of ["moons", "circles", "spirals", "xor", "linearly-separable", "checkerboard"] as const) {
    const syntheticRun = { ...run, config: { ...run.config, dataset_name } };
    assert.equal(batch(syntheticRun).runs[0].run.config.dataset_name, dataset_name);
  }
  const inheritedName = { ...run, config: { ...run.config, dataset_name: "__proto__" } };
  assert.throws(() => batch(inheritedName), WorkspaceError);
});

test("sync accepts bounded KNN regression and rejects invalid neighbor or grid budgets", () => {
  const base = makeRun();
  const knn = {
    ...base,
    config: { family: "regression" as const, algorithm: "knn-regressor" as const, dataset_name: "sine" as const,
      hyperparameters: { n_neighbors: 5 }, noise: 0.5, n_samples: 10, resolution: 10, seed: 42 },
    result: { grid: base.result.grid, uncertainty_grid: null, points: base.result.points,
      algorithm: "knn-regressor", cache_hit: false, grid_bounds: base.result.grid_bounds },
  };
  assert.equal(batch(knn).runs[0].run.config.algorithm, "knn-regressor");
  assert.throws(() => batch({ ...knn, config: { ...knn.config, hyperparameters: { n_neighbors: 11 } } }), WorkspaceError);
  assert.throws(() => batch({ ...knn, config: { ...knn.config, n_samples: 1000, resolution: 120 }, result: {
    ...knn.result,
    grid: Array.from({ length: 120 }, () => Array(120).fill(0.5)),
    points: { X: Array.from({ length: 1000 }, (_, index) => [index, index]), y: Array.from({ length: 1000 }, (_, index) => index / 1000) },
  } }), WorkspaceError);
});

test("sync accepts seeded tree ensemble regressors within the prediction-work budget", () => {
  const base = makeRun();
  for (const algorithm of ["random-forest-regressor", "gradient-boosting-regressor"] as const) {
    const ensemble = {
      ...base,
      config: { family: "regression" as const, algorithm, dataset_name: "sine" as const,
        hyperparameters: { n_estimators: 12 }, noise: 0.5, n_samples: 10, resolution: 10, seed: 42 },
      result: { grid: base.result.grid, uncertainty_grid: null, points: base.result.points,
        algorithm, cache_hit: false, grid_bounds: base.result.grid_bounds },
    };
    assert.equal(batch(ensemble).runs[0].run.config.algorithm, algorithm);
    assert.throws(() => batch({ ...ensemble, config: { ...ensemble.config, hyperparameters: { n_estimators: 101 } } }), WorkspaceError);
    assert.throws(() => batch({ ...ensemble, config: { ...ensemble.config, n_samples: 1000, resolution: 120, hyperparameters: { n_estimators: 100 } } }), WorkspaceError);
  }
});

test("sync accepts measured Gaussian Process uncertainty and enforces its scientific bounds", () => {
  const base = makeRun();
  const gaussianProcess = {
    ...base,
    config: { family: "regression" as const, algorithm: "gaussian-process-regressor" as const, dataset_name: "sine" as const,
      hyperparameters: { alpha: 0.02 }, noise: 0.5, n_samples: 10, resolution: 10, seed: 42 },
    result: { grid: base.result.grid, uncertainty_grid: Array.from({ length: 10 }, () => Array(10).fill(0.1)),
      points: base.result.points, algorithm: "gaussian-process-regressor", cache_hit: false, grid_bounds: base.result.grid_bounds },
  };
  assert.equal(batch(gaussianProcess).runs[0].run.config.algorithm, "gaussian-process-regressor");
  assert.throws(() => batch({ ...gaussianProcess, result: { ...gaussianProcess.result, uncertainty_grid: null } }), WorkspaceError);
  assert.throws(() => batch({ ...gaussianProcess, result: { ...gaussianProcess.result, uncertainty_grid: Array.from({ length: 10 }, () => Array(10).fill(-0.1)) } }), WorkspaceError);
  assert.throws(() => batch({ ...gaussianProcess, config: { ...gaussianProcess.config, hyperparameters: { alpha: 0 } } }), WorkspaceError);
  const overBudget = { ...gaussianProcess,
    config: { ...gaussianProcess.config, n_samples: 200, resolution: 60 },
    result: { ...gaussianProcess.result,
      grid: Array.from({ length: 60 }, () => Array(60).fill(0.25)),
      uncertainty_grid: Array.from({ length: 60 }, () => Array(60).fill(0.1)),
      points: { X: Array.from({ length: 200 }, (_, index) => [index / 200, index / 400]), y: Array.from({ length: 200 }, (_, index) => Math.sin(index / 2)) },
    },
  };
  assert.throws(() => batch(overBudget), WorkspaceError);
});

test("sync accepts seeded MLP regression within its hidden-unit and fit-work bounds", () => {
  const base = makeRun();
  const mlp = {
    ...base,
    config: { family: "regression" as const, algorithm: "mlp-regressor" as const, dataset_name: "sine" as const,
      hyperparameters: { hidden_layer_sizes: 32 }, noise: 0.5, n_samples: 10, resolution: 10, seed: 42 },
    result: { grid: base.result.grid, uncertainty_grid: null, points: base.result.points,
      algorithm: "mlp-regressor", cache_hit: false, grid_bounds: base.result.grid_bounds },
  };
  assert.equal(batch(mlp).runs[0].run.config.algorithm, "mlp-regressor");
  assert.throws(() => batch({ ...mlp, config: { ...mlp.config, hyperparameters: { hidden_layer_sizes: 101 } } }), WorkspaceError);
  assert.throws(() => batch({ ...mlp, config: { ...mlp.config, n_samples: 251 } }), WorkspaceError);
  const overBudget = { ...mlp,
    config: { ...mlp.config, n_samples: 250, resolution: 60, hyperparameters: { hidden_layer_sizes: 100 } },
    result: { ...mlp.result,
      grid: Array.from({ length: 60 }, () => Array(60).fill(0)),
      points: { X: Array.from({ length: 250 }, () => [0, 0]), y: Array(250).fill(0) },
    },
  };
  assert.throws(() => batch(overBudget), WorkspaceError);
});

test("sync accepts bounded sklearn Diabetes presets without synthetic noise", () => {
  const base = makeRun();
  for (const dataset_name of ["diabetes", "diabetes-full"] as const) {
    const diabetes = {
      ...base,
      config: { family: "regression" as const, algorithm: "linear-regression" as const, dataset_name,
        hyperparameters: {}, noise: 0, n_samples: 442, resolution: 10, seed: 42 },
      result: { grid: base.result.grid, uncertainty_grid: null,
        points: { X: Array.from({ length: 442 }, (_, index) => [index / 442, index / 884]), y: Array.from({ length: 442 }, (_, index) => index / 442) },
        algorithm: "linear-regression", cache_hit: false, grid_bounds: base.result.grid_bounds,
        viz_metadata: { original_features: dataset_name === "diabetes" ? 2 : 10, displayed_dimensions: 2, scaled: true,
          pca_applied: dataset_name === "diabetes-full", explained_variance_ratio: dataset_name === "diabetes-full" ? [0.4, 0.2] : null,
          total_variance_explained: dataset_name === "diabetes-full" ? 0.6 : null,
          feature_names: dataset_name === "diabetes-full" ? ["Principal component 1", "Principal component 2"] : ["BMI (standardized)", "S5 (standardized)"] } },
    };
    assert.equal(batch(diabetes).runs[0].run.config.dataset_name, dataset_name);
    assert.throws(() => batch({ ...diabetes, config: { ...diabetes.config, noise: 0.1 } }), WorkspaceError);
    assert.throws(() => batch({ ...diabetes, config: { ...diabetes.config, n_samples: 443 } }), WorkspaceError);
  }
});

test("sync validates bounded synthetic multiclass labels and integer prediction surfaces", () => {
  const base = makeRun();
  const classNames = ["Class 0", "Class 1", "Class 2"];
  const multi = {
    ...base,
    config: { ...base.config, dataset_name: "blobs-3class" as const, n_samples: 12 },
    result: {
      ...base.result,
      grid: Array.from({ length: 10 }, (_, row) => Array.from({ length: 10 }, (_, column) => (row + column) % 3)),
      points: { X: Array.from({ length: 12 }, (_, index) => [index / 10, index / 20]), y: Array.from({ length: 12 }, (_, index) => index % 3) },
      viz_metadata: { original_features: 2, displayed_dimensions: 2, scaled: true, pca_applied: false,
        explained_variance_ratio: null, total_variance_explained: null, class_names: classNames },
    },
  };
  assert.equal(batch(multi).runs[0].run.config.dataset_name, "blobs-3class");
  assert.throws(() => batch({ ...multi, result: { ...multi.result, grid: multi.result.grid.map((row) => row.map(() => 0.5)) } }), WorkspaceError);
  assert.throws(() => batch({ ...multi, result: { ...multi.result, viz_metadata: { ...multi.result.viz_metadata, class_names: ["Class 0", "Class 1"] } } }), WorkspaceError);
});

test("sync accepts bounded worker wall-time provenance and rejects invalid measurements", () => {
  const run = makeRun();
  assert.equal(batch({ ...run, provenance: { ...run.provenance, worker_elapsed_ms: 1250 } }).runs[0].run.provenance.worker_elapsed_ms, 1250);
  assert.throws(() => batch({ ...run, provenance: { ...run.provenance, worker_elapsed_ms: -1 } }), WorkspaceError);
  assert.throws(() => batch({ ...run, provenance: { ...run.provenance, worker_elapsed_ms: 86_400_001 } }), WorkspaceError);
});

test("workspace sync validates bounded embedding snapshots and reducer metadata", () => {
  assert.equal(batch(makeDimReductionRun()).runs[0].run.config.family, "dim-reduction");
  assert.equal(batch(makeDimReductionRun("tsne")).runs[0].run.config.algorithm, "tsne");
  const wrongRows = makeDimReductionRun();
  assert.throws(() => batch({ ...wrongRows, result: { ...wrongRows.result, embedding: wrongRows.result.embedding.slice(1) } }), WorkspaceError);
  const wrongLabels = makeDimReductionRun();
  assert.throws(() => batch({ ...wrongLabels, result: { ...wrongLabels.result, points: { ...wrongLabels.result.points, y: wrongLabels.result.points.y.map(() => 9) } } }), WorkspaceError);
  const oversized = makeDimReductionRun("tsne");
  assert.throws(() => batch({ ...oversized, config: { ...oversized.config, n_samples: 401 } }), WorkspaceError);
  const wrongInfo = makeDimReductionRun();
  assert.throws(() => batch({ ...wrongInfo, result: { ...wrongInfo.result, info: { kl_divergence: 0.25 } } }), WorkspaceError);
  const invalidVariance = makeDimReductionRun();
  assert.throws(() => batch({ ...invalidVariance, result: { ...invalidVariance.result, info: { ...invalidVariance.result.info, explained_variance: [0.8, 0.3] } } }), WorkspaceError);
  const invalidComponents = makeDimReductionRun();
  assert.throws(() => batch({ ...invalidComponents, result: { ...invalidComponents.result, info: { ...invalidComponents.result.info, components: [[1, 0], [1, 0]] } } }), WorkspaceError);
});

test("workspace sync accepts bounded local K-Means partitions and rejects invalid cluster labels", () => {
  assert.equal(batch(makeClusteringRun()).runs[0].run.config.family, "clustering");
  const threeClass = makeClusteringRun();
  const multiClass = {
    ...threeClass,
    config: { ...threeClass.config, dataset_name: "blobs-3class" },
    result: {
      ...threeClass.result,
      points: { ...threeClass.result.points, y: Array.from({ length: 12 }, (_, index) => index % 3) },
      viz_metadata: { ...threeClass.result.viz_metadata, class_names: ["Class 0", "Class 1", "Class 2"] },
    },
  };
  assert.equal(batch(multiClass).runs[0].run.config.dataset_name, "blobs-3class");
  assert.throws(() => batch({ ...multiClass, config: { ...multiClass.config, dataset_name: "mall-customers" } }), WorkspaceError);
  assert.throws(() => batch({ ...multiClass, result: { ...multiClass.result, points: { ...multiClass.result.points, y: Array.from({ length: 12 }, (_, index) => index % 4) } } }), WorkspaceError);
  assert.throws(() => batch({ ...multiClass, result: { ...multiClass.result, viz_metadata: { ...multiClass.result.viz_metadata, scaled: false } } }), WorkspaceError);
  assert.throws(() => batch({ ...multiClass, result: { ...multiClass.result, viz_metadata: { ...multiClass.result.viz_metadata, class_names: ["Class 0", "Class 1"] } } }), WorkspaceError);
  assert.throws(() => batch({ ...multiClass, result: { ...multiClass.result, viz_metadata: { ...multiClass.result.viz_metadata, class_names: ["Class 0", "  ", "Class 2"] } } }), WorkspaceError);
  assert.throws(() => batch({ ...multiClass, result: { ...multiClass.result, viz_metadata: { ...multiClass.result.viz_metadata, class_names: ["Class 0", "Class 1", " Class 1 "] } } }), WorkspaceError);
  assert.throws(() => batch({ ...multiClass, result: { ...multiClass.result, viz_metadata: { ...multiClass.result.viz_metadata, explained_variance_ratio: [0.5, 0.25], total_variance_explained: 0.75 } } }), WorkspaceError);
  const iris = { ...multiClass, config: { ...multiClass.config, dataset_name: "iris" } };
  assert.equal(batch(iris).runs[0].run.config.dataset_name, "iris");

  const wrongGrid = makeClusteringRun();
  assert.throws(() => batch({ ...wrongGrid, result: { ...wrongGrid.result, label_grid: wrongGrid.result.label_grid.map((row) => row.map(() => 3)) } }), WorkspaceError);
  const wrongSamples = makeClusteringRun();
  assert.throws(() => batch({ ...wrongSamples, result: { ...wrongSamples.result, metrics: { ...wrongSamples.result.metrics, sample_cluster_labels: wrongSamples.result.metrics.sample_cluster_labels.map(() => 10) } } }), WorkspaceError);
  const invalidMetric = makeClusteringRun();
  assert.throws(() => batch({ ...invalidMetric, result: { ...invalidMetric.result, metrics: { ...invalidMetric.result.metrics, silhouette: 1.2 } } }), WorkspaceError);
  const invalidView = makeClusteringRun();
  assert.throws(() => batch({ ...invalidView, result: { ...invalidView.result, viz_metadata: { ...invalidView.result.viz_metadata, pca_applied: true } } }), WorkspaceError);
  const wrongSource = makeClusteringRun();
  assert.throws(() => batch({ ...wrongSource, source_data: { X: [], y: [], row_ids: [] } }), WorkspaceError);
  const invalidBudget = makeClusteringRun();
  assert.throws(() => batch({ ...invalidBudget, config: { ...invalidBudget.config, hyperparameters: { n_clusters: 11 } } }), WorkspaceError);
});

test("workspace sync preserves bounded DBSCAN noise and surrogate semantics", () => {
  const base = makeClusteringRun();
  const dbscan = {
    ...base,
    config: { ...base.config, algorithm: "dbscan", hyperparameters: { eps: 0.5, min_samples: 5 } },
    result: { ...base.result, algorithm: "dbscan", metrics: {
      ...base.result.metrics, grid_assignment: "5-nearest-neighbor surrogate; DBSCAN noise is treated as a label",
      sample_cluster_labels: Array.from({ length: 12 }, (_, index) => index % 2 ? -1 : 0),
    }, label_grid: Array.from({ length: 10 }, () => Array.from({ length: 10 }, () => -1)),
      viz_metadata: { ...base.result.viz_metadata, scaled: false, class_names: undefined } },
  };
  assert.equal(batch(dbscan).runs[0].run.config.algorithm, "dbscan");
  assert.throws(() => batch({ ...dbscan, config: { ...dbscan.config, hyperparameters: { eps: 0.01, min_samples: 5 } } }), WorkspaceError);
});

test("sync accepts expanded synthetic classifiers within their per-model browser budgets", () => {
  const valid = makeRun();
  const svm = {
    ...valid,
    config: { ...valid.config, algorithm: "linear-svm", hyperparameters: { C: 1 } },
    result: { ...valid.result, algorithm: "linear-svm" },
  };
  assert.equal(batch(svm).runs[0].run.config.algorithm, "linear-svm");
  const tooLarge = {
    ...svm,
    config: { ...svm.config, n_samples: 401, resolution: 40 },
    result: { ...svm.result, grid: Array.from({ length: 40 }, () => Array.from({ length: 40 }, () => 0.5)), points: { X: Array.from({ length: 401 }, () => [0, 0]), y: Array.from({ length: 401 }, (_, index) => index % 2) } },
  };
  assert.throws(() => batch(tooLarge), WorkspaceError);
});

test("validates uploaded CSV rows, class mapping, row IDs, and target agreement before sync", () => {
  const valid = batch(makeUploadedRun());
  assert.equal(valid.runs[0].run.config.dataset_name, "uploaded-csv");
  const run = makeUploadedRun();
  assert.throws(() => batch({ ...run, source_data: undefined }), WorkspaceError);
  assert.throws(() => batch({ ...run, config: { ...run.config, excluded_row_count: 1 } }), WorkspaceError);
  assert.throws(() => batch({ ...run, config: { ...run.config, class_names: [" ", "yes"] } }), WorkspaceError);
  assert.throws(() => batch({ ...run, source_data: { ...run.source_data, row_ids: run.source_data.row_ids.slice(1) } }), WorkspaceError);
  assert.throws(() => batch({ ...run, source_data: { ...run.source_data, row_ids: run.source_data.row_ids.map((rowId, index) => index === 0 ? `${run.config.source_sha256}:10` : rowId) } }), WorkspaceError);
  assert.throws(() => batch({ ...run, result: { ...run.result, points: { ...run.result.points, y: run.result.points.y.map(() => 1) } } }), WorkspaceError);
  assert.throws(() => batch({ ...run, source_data: { ...run.source_data, y: run.source_data.y.map(() => 0) }, result: { ...run.result, points: { ...run.result.points, y: run.result.points.y.map(() => 0) } } }), WorkspaceError);
});

test("validates retained hand-drawn inputs and plotted labels before sync", () => {
  const run = makeCustomPointsRun();
  const valid = batch(run);
  assert.equal(valid.runs[0].run.config.dataset_name, "custom-points");
  assert.equal(valid.runs[0].run.config.source_X.length, 12);
  assert.throws(() => batch({ ...run, source_data: { X: run.config.source_X, y: run.config.source_y, row_ids: [] } }), WorkspaceError);
  assert.throws(() => batch({ ...run, config: { ...run.config, source_X: run.config.source_X.map((point, index) => index === 0 ? [5.1, point[1]] : point) } }), WorkspaceError);
  assert.throws(() => batch({ ...run, config: { ...run.config, source_y: run.config.source_y.map(() => 0) } }), WorkspaceError);
  assert.throws(() => batch({ ...run, result: { ...run.result, points: { ...run.result.points, y: run.result.points.y.map(() => 1) } } }), WorkspaceError);
  assert.throws(() => batch({ ...run, result: { ...run.result, points: { ...run.result.points, X: run.result.points.X.map((point, index) => index === 0 ? [point[0] + 0.01, point[1]] : point) } } }), WorkspaceError);
  assert.throws(() => batch({ ...run, result: { ...run.result, viz_metadata: { ...run.result.viz_metadata, pca_applied: true } } }), WorkspaceError);
});

test("sync accepts shared uploaded classifiers and enforces their local compute budgets", () => {
  const examples: [string, Record<string, number>][] = [
    ["linear-svm", { C: 1 }], ["poly-svm", { C: 1, degree: 3 }],
    ["extra-trees", { n_estimators: 50 }], ["qda", { reg_param: 0.01 }],
    ["gp-classifier", { length_scale: 1 }], ["perceptron", { alpha: 0.0001 }],
    ["mlp", { hidden_layer_sizes: 50 }],
  ];
  for (const [algorithm, hyperparameters] of examples) {
    assert.equal(batch(makeUploadedRun(algorithm, hyperparameters)).runs[0].run.config.algorithm, algorithm);
  }
  const svm = makeUploadedRun("linear-svm", { C: 1 });
  assert.throws(() => batch({ ...svm, config: { ...svm.config, n_samples: 401, source_row_count: 401, resolution: 20 }, source_data: { ...svm.source_data, X: Array.from({ length: 401 }, () => [1, 2]), y: Array.from({ length: 401 }, (_, index) => index % 2), row_ids: Array.from({ length: 401 }, (_, index) => `${svm.config.source_sha256}:${index}`) }, result: { ...svm.result, grid: Array.from({ length: 20 }, () => Array(20).fill(0.5)), points: { X: Array.from({ length: 401 }, () => [0, 0]), y: Array.from({ length: 401 }, (_, index) => index % 2) } } }), WorkspaceError);
  const gp = makeUploadedRun("gp-classifier", { length_scale: 1 });
  assert.throws(() => batch({ ...gp, config: { ...gp.config, class_names: ["a", "b", "c"] }, result: { ...gp.result, grid: Array.from({ length: 20 }, (_, row) => Array.from({ length: 20 }, (_, column) => (row + column) % 3)), points: { ...gp.result.points, y: gp.result.points.y.map((_, index) => index % 3) }, viz_metadata: { ...gp.result.viz_metadata, class_names: ["a", "b", "c"] } }, source_data: { ...gp.source_data, y: gp.source_data.y.map((_, index) => index % 3) } }), WorkspaceError);
  const randomForest = makeUploadedRun("random-forest", { n_estimators: 100 });
  assert.throws(() => batch({ ...randomForest, config: { ...randomForest.config, resolution: 61 } }), WorkspaceError);
});

test("sync accepts multiclass GaussianNB snapshots using encoded class grid values", () => {
  const run = makeUploadedRun();
  const classes = ["blue", "green", "red"];
  const labels = Array.from({ length: 10 }, (_, index) => index % classes.length);
  assert.equal(batch({
    ...run,
    config: { ...run.config, algorithm: "gaussian-nb", hyperparameters: { var_smoothing: 1e-9 }, class_names: classes },
    source_data: { ...run.source_data, y: labels },
    result: {
      ...run.result,
      algorithm: "gaussian-nb",
      grid: Array.from({ length: 20 }, (_, row) => Array.from({ length: 20 }, (_, column) => (row + column) % classes.length)),
      points: { ...run.result.points, y: labels },
      viz_metadata: { ...run.result.viz_metadata, class_names: classes },
    },
  }).runs[0].run.config.algorithm, "gaussian-nb");
});

test("sync validates multi-feature CSV source rows against PCA projection metadata", () => {
  const pcaRun = makePcaUploadedRun();
  assert.equal(batch(pcaRun).runs[0].run.config.dataset_name, "uploaded-csv");
  assert.throws(() => batch({ ...pcaRun, source_data: { ...pcaRun.source_data, X: pcaRun.source_data.X.map((row) => row.slice(0, 2)) } }), WorkspaceError);
  assert.throws(() => batch({ ...pcaRun, result: { ...pcaRun.result, viz_metadata: { ...pcaRun.result.viz_metadata, pca_applied: false } } }), WorkspaceError);
  assert.throws(() => batch({ ...pcaRun, result: { ...pcaRun.result, viz_metadata: { ...pcaRun.result.viz_metadata, feature_names: ["wrong", "feature B", "feature C", "feature D"] } } }), WorkspaceError);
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

test("same-content run retries conflict when project or parent lineage changes", async () => {
  const { env } = memoryEnv();
  await syncBatch(env, "user-a", batch(makeRun(parentId, "Parent one")));
  await syncBatch(env, "user-a", batch(makeRun(secondParentId, "Parent two")));
  const child = makeRun(runId, "Child run");
  await syncBatch(env, "user-a", batch(child, parentId));

  await assert.rejects(
    syncBatch(env, "user-a", batch(child, null, {
      id: secondProjectId, name: "Other project",
    })),
    (error: unknown) => error instanceof WorkspaceError && error.code === "RUN_ID_CONFLICT",
  );
  await assert.rejects(
    syncBatch(env, "user-a", batch(child, secondParentId)),
    (error: unknown) => error instanceof WorkspaceError && error.code === "RUN_ID_CONFLICT",
  );
  assert.equal((await getRun(env, "user-a", runId)).title, "Child run");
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

test("metadata-only account deletion cascades D1 data when no live runs exist", async () => {
  const { env, DB } = memoryEnv();
  await createProject(env, "user-a", { id: secondProjectId, name: "Research A" });
  await createProject(env, "user-b", { id: secondProjectId, name: "Research B" });
  await upsertExperiment(env, "user-a", runId, experimentInput());
  await upsertExperiment(env, "user-b", runId, experimentInput());
  DB.runs.set("a8ff90a6-398a-431b-8891-238fef0a0306", {
    ownerId: "user-a", id: "a8ff90a6-398a-431b-8891-238fef0a0306", status: "deleted", objectKey: "private/user-a/deleted.json",
  });

  const metadataOnlyEnv = { DB } as AuthEnvironment & { DB: MemoryD1 };
  assert.deepEqual(await deletePrivateAccount(metadataOnlyEnv, "user-a"), {
    accountDeleted: true, cleanupPending: 0, syncsInFlight: 0,
  });
  assert.equal(DB.deletedAccounts.has("user-a"), true);
  assert.equal([...DB.projects.values()].some((project) => project.ownerId === "user-a"), false);
  assert.equal([...DB.experiments.values()].some((experiment) => experiment.ownerId === "user-a"), false);
  assert.equal([...DB.runs.values()].some((run) => run.ownerId === "user-a"), false);
  assert.equal(DB.accountStates.has("user-a"), false);
  assert.equal([...DB.experiments.values()].some((experiment) => experiment.ownerId === "user-b"), true);
  assert.equal([...DB.projects.values()].some((project) => project.ownerId === "user-b"), true);
});

test("metadata-only account deletion refuses live runs without marking the account deleting", async () => {
  const { env, DB } = memoryEnv();
  await syncBatch(env, "user-a", batch(makeRun()));
  const metadataOnlyEnv = { DB } as AuthEnvironment & { DB: MemoryD1 };

  await assert.rejects(deletePrivateAccount(metadataOnlyEnv, "user-a"),
    (error: unknown) => error instanceof WorkspaceError && error.code === "RUN_STORAGE_NOT_CONFIGURED");
  assert.equal(DB.accountDeleted, false);
  assert.equal(DB.deletedAccounts.has("user-a"), false);
  assert.equal(DB.accountStates.get("user-a"), "active");
  assert.equal(DB.runs.get(runId)?.status, "ready");
});

test("account deletion pending blocks private run and project listings", async () => {
  const { env, DB } = memoryEnv();
  DB.accountStates.set("user-a", "deleting");
  const isConflict = (error: unknown) => error instanceof WorkspaceError && error.code === "ACCOUNT_DELETION_IN_PROGRESS";
  await assert.rejects(listRuns(env, "user-a", new URL("https://confluence.test/v1/runs")), isConflict);
  await assert.rejects(listProjects(env, "user-a"), isConflict);
});

test("account deletion pending blocks private artifact downloads", async () => {
  const { env, DB } = memoryEnv();
  DB.accountStates.set("user-a", "deleting");
  await assert.rejects(getRun(env, "user-a", runId),
    (error: unknown) => error instanceof WorkspaceError && error.code === "ACCOUNT_DELETION_IN_PROGRESS");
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

test("private project create retries are idempotent and IDs stay owner-scoped", async () => {
  const { env } = memoryEnv();
  const input = { id: secondProjectId, name: "Research" };
  const created = await createProject(env, "user-a", input);
  const retried = await createProject(env, "user-a", input);
  assert.equal(created.created, true);
  assert.equal(created.project.revision, 1);
  assert.equal(retried.created, false);
  assert.deepEqual(retried.project, created.project);
  await assert.rejects(createProject(env, "user-a", { ...input, name: "Other" }),
    (error: unknown) => error instanceof WorkspaceError && error.code === "PROJECT_ID_CONFLICT");
  assert.equal((await createProject(env, "user-b", input)).created, true);
});

test("the built-in project can be explicitly registered for D1-only experiment metadata", async () => {
  const { DB } = memoryEnv();
  const metadataOnlyEnv = { DB } as AuthEnvironment & { DB: MemoryD1 };
  assert.equal(WorkspaceProjectCreateSchema.safeParse({ id: "default", name: "My experiments" }).success, true);
  assert.equal(WorkspaceProjectCreateSchema.safeParse({ id: "default", name: "Different name" }).success, false);
  assert.equal(WorkspaceExperimentUpsertSchema.safeParse(experimentInput({ project_id: "default" })).success, true);
  assert.equal(WorkspaceProjectListSchema.safeParse({ projects: [
    { id: "default", name: "Legacy run-created name", revision: 1, createdAt: "2026-12-10T12:00:00.000Z", runCount: 0 },
  ] }).success, true);
  assert.equal(parseSyncBatch({ project: { id: "default", name: "Legacy run-created name" }, runs: [{ run: makeRun(), parentRunId: null }] }).project.name,
    "Legacy run-created name");

  await assert.rejects(upsertExperiment(metadataOnlyEnv, "user-a", runId, experimentInput({ project_id: "default" })),
    (error: unknown) => error instanceof WorkspaceError && error.code === "PROJECT_NOT_FOUND");
  assert.equal(DB.projects.size, 0, "experiment sync must not implicitly create a cloud project");
  const project = await createProject(metadataOnlyEnv, "user-a", { id: "default", name: "My experiments" });
  const saved = await upsertExperiment(metadataOnlyEnv, "user-a", runId, experimentInput({ project_id: "default" }));
  assert.equal(project.project.id, "default");
  assert.equal(saved.result.experiment.project_id, "default");
  assert.equal(DB.experiments.get(`user-a:${runId}`)?.projectId, "default");
  assert.equal(DB.runs.size, 0);
});

test("project rename uses optimistic revisions and protects the default project", async () => {
  const { env } = memoryEnv();
  await createProject(env, "user-a", { id: secondProjectId, name: "Research" });
  const renamed = await renameProject(env, "user-a", secondProjectId, { name: "Paper experiments", expectedRevision: 1 });
  assert.equal(renamed.project.name, "Paper experiments");
  assert.equal(renamed.project.revision, 2);
  await assert.rejects(renameProject(env, "user-a", secondProjectId, { name: "Stale edit", expectedRevision: 1 }),
    (error: unknown) => error instanceof WorkspaceError && error.code === "PROJECT_REVISION_CONFLICT");
  await assert.rejects(renameProject(env, "user-a", "default", { name: "Renamed default", expectedRevision: 1 }),
    (error: unknown) => error instanceof WorkspaceError && error.code === "DEFAULT_PROJECT_IMMUTABLE");
  await assert.rejects(renameProject(env, "user-b", secondProjectId, { name: "Private", expectedRevision: 2 }),
    (error: unknown) => error instanceof WorkspaceError && error.status === 404);
});

test("project deletion requires the current revision and an empty non-default project", async () => {
  const { env } = memoryEnv();
  await createProject(env, "user-a", { id: secondProjectId, name: "Research" });
  await assert.rejects(deleteProject(env, "user-a", secondProjectId, { expectedRevision: 2 }),
    (error: unknown) => error instanceof WorkspaceError && error.code === "PROJECT_REVISION_CONFLICT");
  await syncBatch(env, "user-a", batch(makeRun(), null, { id: secondProjectId, name: "Research" }));
  await assert.rejects(deleteProject(env, "user-a", secondProjectId, { expectedRevision: 1 }),
    (error: unknown) => error instanceof WorkspaceError && error.code === "PROJECT_NOT_EMPTY");
  await assert.rejects(deleteProject(env, "user-a", "default", { expectedRevision: 1 }),
    (error: unknown) => error instanceof WorkspaceError && error.code === "DEFAULT_PROJECT_IMMUTABLE");
  const empty = "6c8c6f25-1ab1-4b99-afc6-1fba811e17ce";
  await createProject(env, "user-a", { id: empty, name: "Empty" });
  assert.deepEqual(await deleteProject(env, "user-a", empty, { expectedRevision: 1 }), { deleted: true, revision: 2 });
  await assert.rejects(renameProject(env, "user-a", empty, { name: "Revived", expectedRevision: 1 }),
    (error: unknown) => error instanceof WorkspaceError && error.status === 404);
});

test("explicit sync revives a matching empty project tombstone and increments its revision", async () => {
  const { env, DB } = memoryEnv();
  await createProject(env, "user-a", { id: secondProjectId, name: "Research" });
  assert.deepEqual(await deleteProject(env, "user-a", secondProjectId, { expectedRevision: 1 }), { deleted: true, revision: 2 });
  await assert.rejects(createProject(env, "user-a", { id: secondProjectId, name: "Research" }),
    (error: unknown) => error instanceof WorkspaceError && error.code === "PROJECT_ID_CONFLICT");
  await syncBatch(env, "user-a", batch(makeRun(), null, { id: secondProjectId, name: "Research" }));
  const project = DB.projects.get(`user-a:${secondProjectId}`)!;
  assert.equal(project.deletedAt, null);
  assert.equal(project.revision, 3);
});

test("sync does not revive a tombstone with a different name or live runs", async () => {
  const { env, DB } = memoryEnv();
  await createProject(env, "user-a", { id: secondProjectId, name: "Research" });
  await deleteProject(env, "user-a", secondProjectId, { expectedRevision: 1 });
  await assert.rejects(syncBatch(env, "user-a", batch(makeRun(), null, { id: secondProjectId, name: "Renamed elsewhere" })),
    (error: unknown) => error instanceof WorkspaceError && error.code === "PROJECT_CONFLICT");
  assert.notEqual(DB.projects.get(`user-a:${secondProjectId}`)?.deletedAt, null);

  const occupiedProjectId = "6c8c6f25-1ab1-4b99-afc6-1fba811e17ce";
  await createProject(env, "user-a", { id: occupiedProjectId, name: "Occupied" });
  await syncBatch(env, "user-a", batch(makeRun(runId, "Existing run"), null, { id: occupiedProjectId, name: "Occupied" }));
  const occupied = DB.projects.get(`user-a:${occupiedProjectId}`)!;
  occupied.deletedAt = Date.now(); // Simulate a stale legacy tombstone with a live run.
  await assert.rejects(syncBatch(env, "user-a", batch(makeRun("a12f3b43-f765-44e0-a251-796e287a2f61", "New run"), null, { id: occupiedProjectId, name: "Occupied" })),
    (error: unknown) => error instanceof WorkspaceError && error.code === "PROJECT_CONFLICT");
  assert.notEqual(occupied.deletedAt, null);
});

test("concurrent explicit sync retries converge on one revived project", async () => {
  const { env, DB } = memoryEnv();
  await createProject(env, "user-a", { id: secondProjectId, name: "Research" });
  await deleteProject(env, "user-a", secondProjectId, { expectedRevision: 1 });
  const firstId = "a12f3b43-f765-44e0-a251-796e287a2f61";
  const secondId = "f5bdf4d4-11b3-4f2d-b1a2-5315b5d27dd5";
  const [first, second] = await Promise.all([
    syncBatch(env, "user-a", batch(makeRun(firstId), null, { id: secondProjectId, name: "Research" })),
    syncBatch(env, "user-a", batch(makeRun(secondId), null, { id: secondProjectId, name: "Research" })),
  ]);
  assert.equal(first.results[0].id, firstId);
  assert.equal(second.results[0].id, secondId);
  const project = DB.projects.get(`user-a:${secondProjectId}`)!;
  assert.equal(project.deletedAt, null);
  assert.equal(project.revision, 3);
});

test("sync tombstone revival respects the active project quota", async () => {
  const { env, DB } = memoryEnv();
  await createProject(env, "user-a", { id: secondProjectId, name: "Research" });
  await deleteProject(env, "user-a", secondProjectId, { expectedRevision: 1 });
  for (let index = 0; index < 11; index++) {
    const id = `00000000-0000-4000-8000-${String(index + 1).padStart(12, "0")}`;
    await createProject(env, "user-a", { id, name: `Active ${index + 1}` });
  }
  await assert.rejects(syncBatch(env, "user-a", batch(makeRun(), null, { id: secondProjectId, name: "Research" })),
    (error: unknown) => error instanceof WorkspaceError && error.code === "PROJECT_LIMIT_REACHED");
  const project = DB.projects.get(`user-a:${secondProjectId}`)!;
  assert.notEqual(project.deletedAt, null);
  assert.equal(project.revision, 2);
});

test("project mutations are rejected while account deletion is active", async () => {
  const { env, DB } = memoryEnv();
  const project = await createProject(env, "user-a", { id: secondProjectId, name: "Research" });
  DB.accountStates.set("user-a", "deleting");
  await assert.rejects(createProject(env, "user-a", { id: "d495e36e-0939-4b18-a708-e0b145522be5", name: "New" }),
    (error: unknown) => error instanceof WorkspaceError && error.code === "ACCOUNT_DELETION_IN_PROGRESS");
  await assert.rejects(renameProject(env, "user-a", secondProjectId, { name: "Updated", expectedRevision: project.project.revision }),
    (error: unknown) => error instanceof WorkspaceError && error.code === "ACCOUNT_DELETION_IN_PROGRESS");
  await assert.rejects(deleteProject(env, "user-a", secondProjectId, { expectedRevision: project.project.revision }),
    (error: unknown) => error instanceof WorkspaceError && error.code === "ACCOUNT_DELETION_IN_PROGRESS");
});

test("project metadata management needs D1 but does not require the R2 run bucket", async () => {
  const { DB } = memoryEnv();
  const env = { DB } as AuthEnvironment & { DB: MemoryD1 };
  const created = await createProject(env, "user-a", { id: secondProjectId, name: "Metadata only" });
  assert.equal(created.created, true);
  assert.equal(DB.projects.get(`user-a:${secondProjectId}`)?.name, "Metadata only");
});

test("experiment metadata create and exact retries are idempotent; revision updates reject stale writers", async () => {
  const { env, DB } = memoryEnv();
  await createProject(env, "user-a", { id: secondProjectId, name: "Research" });
  const input = experimentInput();
  const created = await upsertExperiment(env, "user-a", runId, input);
  assert.equal(created.created, true);
  assert.equal(created.result.experiment.revision, 1);

  const retried = await upsertExperiment(env, "user-a", runId, input);
  assert.equal(retried.created, false);
  assert.equal(retried.result.experiment.revision, 1);

  const update = experimentInput({ title: "Candidate", notes: "Changed notes", updated_at: "2026-12-10T12:02:00.000Z", expected_revision: 1 });
  const updated = await upsertExperiment(env, "user-a", runId, update);
  assert.equal(updated.result.experiment.title, "Candidate");
  assert.equal(updated.result.experiment.revision, 2);

  await assert.rejects(upsertExperiment(env, "user-a", runId,
    experimentInput({ title: "Stale", updated_at: "2026-12-10T12:03:00.000Z", expected_revision: 1 })),
  (error: unknown) => error instanceof WorkspaceError && error.code === "EXPERIMENT_REVISION_CONFLICT");
  assert.equal(DB.experiments.get(`user-a:${runId}`)?.title, "Candidate");
});

test("experiment tombstones are revisioned and exact delete retries converge", async () => {
  const { env, DB } = memoryEnv();
  await createProject(env, "user-a", { id: secondProjectId, name: "Research" });
  await upsertExperiment(env, "user-a", runId, experimentInput());
  const deleted = await deleteExperiment(env, "user-a", runId, { expectedRevision: 1 });
  assert.equal(deleted.deleted, true);
  assert.equal(deleted.revision, 2);
  assert.ok(deleted.deleted_at);

  const retried = await deleteExperiment(env, "user-a", runId, { expectedRevision: 1 });
  assert.equal(retried.revision, 2);
  assert.equal(retried.deleted_at, deleted.deleted_at);
  assert.notEqual(DB.experiments.get(`user-a:${runId}`)?.deletedAt, null);
});

test("experiment IDs are owner-scoped and foreign baseline or parent references are rejected", async () => {
  const { env, DB } = memoryEnv();
  await createProject(env, "user-a", { id: secondProjectId, name: "Research A" });
  await createProject(env, "user-b", { id: secondProjectId, name: "Research B" });

  const ownerA = await upsertExperiment(env, "user-a", runId, experimentInput());
  const ownerB = await upsertExperiment(env, "user-b", runId, experimentInput());
  await upsertExperiment(env, "user-b", parentId, experimentInput({ title: "Owner B parent" }));
  assert.equal(ownerA.result.experiment.title, "Baseline");
  assert.equal(ownerB.result.experiment.title, "Baseline");
  assert.equal(DB.experiments.size, 3);

  DB.runs.set(parentId, { ownerId: "user-b", id: parentId, projectId: secondProjectId, status: "ready" });
  await assert.rejects(upsertExperiment(env, "user-a", "a12f3b43-f765-44e0-a251-796e287a2f61",
    experimentInput({ baseline_run_id: parentId })),
  (error: unknown) => error instanceof WorkspaceError && error.code === "BASELINE_RUN_NOT_SYNCED");
  await assert.rejects(upsertExperiment(env, "user-a", "a12f3b43-f765-44e0-a251-796e287a2f61",
    experimentInput({ parent_experiment_id: parentId })),
  (error: unknown) => error instanceof WorkspaceError && error.code === "PARENT_EXPERIMENT_NOT_SYNCED");
});
