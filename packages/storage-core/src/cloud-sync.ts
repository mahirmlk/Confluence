import type { components, operations } from "../../../frontend/src/lib/api/cloud-types";
import type { GuestExperiment, GuestProject, GuestRunSnapshot } from "./guest-runs";

export type CloudSession =
  | { status: "not-configured" | "signed-out"; session: null }
  | { status: "signed-in"; session: { user: { id: string; name: string; email: string; emailVerified: boolean; image: string | null }; expiresAt: string } };

export interface CloudRunManifest {
  id: string;
  projectId: string;
  parentRunId: string | null;
  title: string;
  schemaVersion: 1;
  payloadSha256: string;
  payloadBytes: number;
  createdAt: string;
  syncedAt: string;
  status: "pending" | "ready" | "deleting";
}

/** Account-scoped experiment metadata; scientific runs and artifact payloads are synced separately. */
export interface CloudExperimentManifest extends Pick<GuestExperiment,
  "id" | "project_id" | "title" | "notes" | "tags" | "baseline_run_id" | "parent_experiment_id" | "created_at" | "updated_at"> {
  schema_version: 1;
  module_id: "classical-ml-workspace";
  revision: number;
  deleted_at: string | null;
}

export type CloudProjectManifest = components["schemas"]["WorkspaceProjects"]["projects"][number];

type CloudProjectListResponse = operations["listPrivateProjects"]["responses"][200]["content"]["application/json"];
type CloudProjectCreateResponse = operations["createPrivateProject"]["responses"][201]["content"]["application/json"];
type CloudProjectRenameResponse = operations["renamePrivateProject"]["responses"][200]["content"]["application/json"];
type CloudProjectDeleteResponse = operations["deletePrivateProject"]["responses"][200]["content"]["application/json"];

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null && !Array.isArray(value);
}

function hasOnlyKeys(value: Record<string, unknown>, expected: readonly string[]): boolean {
  return Object.keys(value).length === expected.length && expected.every((key) => Object.hasOwn(value, key));
}

function isProjectManifest(value: unknown, includeRunCount: boolean): boolean {
  if (!isRecord(value)) return false;
  const keys = includeRunCount ? ["id", "name", "revision", "createdAt", "runCount"] : ["id", "name", "revision", "createdAt"];
  const validId = typeof value.id === "string" && (value.id === "default"
    || /^[0-9a-f]{8}-[0-9a-f]{4}-[1-8][0-9a-f]{3}-[89ab][0-9a-f]{3}-[0-9a-f]{12}$/i.test(value.id));
  return hasOnlyKeys(value, keys)
    && validId
    && typeof value.name === "string" && value.name.length >= 1 && value.name.length <= 60
    && typeof value.revision === "number" && Number.isSafeInteger(value.revision) && value.revision > 0
    && typeof value.createdAt === "string" && Number.isFinite(Date.parse(value.createdAt))
    && new Date(value.createdAt).toISOString() === value.createdAt
    && (!includeRunCount || (typeof value.runCount === "number" && Number.isSafeInteger(value.runCount) && value.runCount >= 0));
}

function parseCloudProjectList(value: unknown): CloudProjectListResponse {
  if (!isRecord(value) || !hasOnlyKeys(value, ["projects"]) || !Array.isArray(value.projects) || value.projects.length > 11
    || !value.projects.every((project) => isProjectManifest(project, true))) {
    throw new Error("The cloud service returned an invalid private-project list.");
  }
  return value as CloudProjectListResponse;
}

function parseCloudProjectCreate(value: unknown): CloudProjectCreateResponse {
  if (!isRecord(value) || !hasOnlyKeys(value, ["project", "created"]) || !isProjectManifest(value.project, false) || typeof value.created !== "boolean") {
    throw new Error("The cloud service returned an invalid project-create response.");
  }
  if (isRecord(value.project) && value.project.id === "default" && value.project.name !== "My experiments") {
    throw new Error("The cloud service returned a noncanonical built-in project-create response.");
  }
  return value as CloudProjectCreateResponse;
}

function parseCloudProjectRename(value: unknown): CloudProjectRenameResponse {
  if (!isRecord(value) || !hasOnlyKeys(value, ["project"]) || !isProjectManifest(value.project, false)) {
    throw new Error("The cloud service returned an invalid project-rename response.");
  }
  return value as CloudProjectRenameResponse;
}

function parseCloudProjectDelete(value: unknown): CloudProjectDeleteResponse {
  if (!isRecord(value) || !hasOnlyKeys(value, ["deleted", "revision"]) || value.deleted !== true
    || typeof value.revision !== "number" || !Number.isSafeInteger(value.revision) || value.revision < 1) {
    throw new Error("The cloud service returned an invalid project-delete response.");
  }
  return value as CloudProjectDeleteResponse;
}

const CLOUD_EXPERIMENT_KEYS = ["schema_version", "id", "project_id", "module_id", "title", "notes", "tags", "baseline_run_id", "parent_experiment_id", "created_at", "updated_at", "revision", "deleted_at"] as const;
const UUID_PATTERN = /^[0-9a-f]{8}-[0-9a-f]{4}-[1-8][0-9a-f]{3}-[89ab][0-9a-f]{3}-[0-9a-f]{12}$/i;

function isCanonicalDate(value: unknown): value is string {
  return typeof value === "string" && Number.isFinite(Date.parse(value)) && new Date(value).toISOString() === value;
}

function isCloudExperimentManifest(value: unknown): value is CloudExperimentManifest {
  if (!isRecord(value) || !hasOnlyKeys(value, CLOUD_EXPERIMENT_KEYS)) return false;
  const tags = value.tags;
  return value.schema_version === 1
    && typeof value.id === "string" && UUID_PATTERN.test(value.id)
    && typeof value.project_id === "string" && (value.project_id === "default" || UUID_PATTERN.test(value.project_id))
    && value.module_id === "classical-ml-workspace"
    && typeof value.title === "string" && value.title.length >= 1 && value.title.length <= 80 && value.title.trim() === value.title
    && typeof value.notes === "string" && value.notes.length <= 2000 && !/[\u0000-\u0008\u000B\u000C\u000E-\u001F\u007F]/.test(value.notes)
    && Array.isArray(tags) && tags.length <= 10 && tags.every((tag) => typeof tag === "string" && tag.length >= 1 && tag.length <= 30
      && tag.trim() === tag && !/[\u0000-\u001F\u007F,]/.test(tag))
    && new Set(tags.map((tag) => tag.toLocaleLowerCase())).size === tags.length
    && (value.baseline_run_id === null || typeof value.baseline_run_id === "string" && UUID_PATTERN.test(value.baseline_run_id))
    && (value.parent_experiment_id === null || typeof value.parent_experiment_id === "string" && UUID_PATTERN.test(value.parent_experiment_id))
    && isCanonicalDate(value.created_at) && isCanonicalDate(value.updated_at)
    && typeof value.revision === "number" && Number.isSafeInteger(value.revision) && value.revision > 0
    && (value.deleted_at === null || isCanonicalDate(value.deleted_at));
}

function parseCloudExperimentList(value: unknown): { experiments: CloudExperimentManifest[]; nextCursor: string | null } {
  if (!isRecord(value) || !hasOnlyKeys(value, ["experiments", "nextCursor"]) || !Array.isArray(value.experiments)
    || value.experiments.length > 50 || !(value.nextCursor === null || typeof value.nextCursor === "string" && value.nextCursor.length >= 1 && value.nextCursor.length <= 128)
    || !value.experiments.every(isCloudExperimentManifest)) {
    throw new Error("The cloud service returned an invalid private-experiment page.");
  }
  return value as { experiments: CloudExperimentManifest[]; nextCursor: string | null };
}

function parseCloudExperiment(value: unknown): CloudExperimentManifest {
  if (!isRecord(value) || !hasOnlyKeys(value, ["experiment"]) || !isCloudExperimentManifest(value.experiment)) {
    throw new Error("The cloud service returned an invalid experiment-metadata response.");
  }
  return value.experiment;
}

function parseCloudExperimentDelete(value: unknown): { deleted: true; revision: number; deleted_at: string } {
  if (!isRecord(value) || !hasOnlyKeys(value, ["deleted", "revision", "deleted_at"]) || value.deleted !== true
    || typeof value.revision !== "number" || !Number.isSafeInteger(value.revision) || value.revision < 1 || !isCanonicalDate(value.deleted_at)) {
    throw new Error("The cloud service returned an invalid experiment-delete response.");
  }
  return value as { deleted: true; revision: number; deleted_at: string };
}

export interface CloudCapabilities {
  identity: "configured" | "not-configured";
  persistence: "configured-private-runs" | "not-configured";
  experimentMetadata: "configured-private-metadata" | "not-configured";
  signInProviders: Array<"github">;
}

export class CloudRequestError extends Error {
  readonly status: number;
  readonly code: string | null;

  constructor(status: number, code: string | null, message: string) {
    super(message);
    this.name = "CloudRequestError";
    this.status = status;
    this.code = code;
  }
}

function parseCloudAccountDeletion(value: unknown, status: number): { accountDeleted: boolean; cleanupPending: number; syncsInFlight: number } {
  if (!isRecord(value) || !hasOnlyKeys(value, ["accountDeleted", "cleanupPending", "syncsInFlight"])
    || typeof value.accountDeleted !== "boolean"
    || typeof value.cleanupPending !== "number" || !Number.isSafeInteger(value.cleanupPending) || value.cleanupPending < 0
    || typeof value.syncsInFlight !== "number" || !Number.isSafeInteger(value.syncsInFlight) || value.syncsInFlight < 0
    || value.accountDeleted && (value.cleanupPending !== 0 || value.syncsInFlight !== 0)
    || !value.accountDeleted && value.cleanupPending === 0 && value.syncsInFlight === 0
    || status !== (value.accountDeleted ? 200 : 202)) {
    throw new Error("The cloud service returned an invalid account-deletion response.");
  }
  return value as { accountDeleted: boolean; cleanupPending: number; syncsInFlight: number };
}

function baseUrl(): string | null {
  const configured = process.env.NEXT_PUBLIC_CLOUD_API_URL?.trim();
  if (!configured) return null;
  try {
    const parsed = new URL(configured);
    if (parsed.pathname !== "/" || parsed.search || parsed.hash || parsed.username || parsed.password
      || !(parsed.protocol === "https:" || parsed.hostname === "localhost" || parsed.hostname === "127.0.0.1")) return null;
    return parsed.origin;
  } catch { return null; }
}

export function isCloudSyncAvailable(): boolean { return baseUrl() !== null; }

async function cloudRequest<T>(path: string, init: RequestInit = {}, parseResponse?: (body: unknown, status: number) => T): Promise<T> {
  const base = baseUrl();
  if (!base) throw new Error("Private cloud sync is not configured for this site. Your local workspace remains available.");
  const response = await fetch(`${base}/v1${path}`, {
    ...init,
    credentials: "include",
    cache: "no-store",
    headers: { accept: "application/json", ...(init.body ? { "content-type": "application/json" } : {}), ...init.headers },
  });
  if (!response.ok) {
    let message = `Cloud request failed (${response.status}).`;
    let code: string | null = null;
    try {
      const body = await response.json() as { error?: { code?: string; message?: string } };
      if (body.error?.message) message = body.error.message;
      if (body.error?.code) code = body.error.code;
    } catch { /* Keep the safe status message. */ }
    throw new CloudRequestError(response.status, code, message);
  }
  if (response.status === 204 && !parseResponse) return undefined as T;
  const body: unknown = response.status === 204 ? undefined : await response.json();
  return parseResponse ? parseResponse(body, response.status) : body as T;
}

export async function getCloudSession(): Promise<CloudSession> {
  if (!baseUrl()) return { status: "not-configured", session: null };
  return cloudRequest<CloudSession>("/session");
}

export async function getCloudCapabilities(): Promise<CloudCapabilities> {
  return cloudRequest<CloudCapabilities>("/capabilities");
}

export async function beginGitHubSignIn(callbackURL: string): Promise<never> {
  const result = await cloudRequest<{ url?: string; redirect?: boolean }>("/auth/sign-in/social", {
    method: "POST",
    body: JSON.stringify({ provider: "github", callbackURL }),
  });
  if (!result.url) throw new Error("The identity service did not return a sign-in address.");
  window.location.assign(result.url);
  return new Promise<never>(() => undefined);
}

export async function signOutCloud(): Promise<void> {
  await cloudRequest("/auth/sign-out", { method: "POST", body: "{}" });
}

export async function listCloudRuns(projectId: string): Promise<CloudRunManifest[]> {
  const query = new URLSearchParams({ projectId, limit: "25" });
  const result = await cloudRequest<{ runs: CloudRunManifest[]; nextCursor: string | null }>(`/workspace/runs?${query}`);
  return result.runs;
}

export async function listCloudProjects(): Promise<CloudProjectManifest[]> {
  const result = parseCloudProjectList(await cloudRequest<unknown>("/workspace/projects"));
  return result.projects;
}

export async function createCloudProjectMetadata(project: Pick<GuestProject, "id" | "name">): Promise<CloudProjectManifest> {
  const payload: operations["createPrivateProject"]["requestBody"]["content"]["application/json"] = project;
  const result = parseCloudProjectCreate(await cloudRequest<unknown>("/workspace/projects", {
    method: "POST",
    body: JSON.stringify(payload),
  }));
  return { ...result.project, runCount: 0 };
}

export async function renameCloudProjectMetadata(projectId: string, expectedRevision: number, name: string): Promise<void> {
  const payload: operations["renamePrivateProject"]["requestBody"]["content"]["application/json"] = { expectedRevision, name };
  parseCloudProjectRename(await cloudRequest<unknown>(`/workspace/projects/${encodeURIComponent(projectId)}`, {
    method: "PATCH",
    body: JSON.stringify(payload),
  }));
}

export async function deleteCloudProjectMetadata(projectId: string, expectedRevision: number): Promise<void> {
  const query = new URLSearchParams({ expectedRevision: String(expectedRevision) });
  parseCloudProjectDelete(await cloudRequest<unknown>(`/workspace/projects/${encodeURIComponent(projectId)}?${query}`, { method: "DELETE" }));
}

const MAX_CLOUD_EXPERIMENT_PAGES = 100;
const MAX_CLOUD_EXPERIMENTS = 5000;

export async function listCloudExperiments(projectId: string): Promise<CloudExperimentManifest[]> {
  if (projectId !== "default" && !UUID_PATTERN.test(projectId)) throw new Error("Select a valid cloud project before loading experiments.");
  const experiments: CloudExperimentManifest[] = [];
  const ids = new Set<string>();
  const cursors = new Set<string>();
  let cursor: string | null = null;
  for (let pageNumber = 0; pageNumber < MAX_CLOUD_EXPERIMENT_PAGES; pageNumber += 1) {
    const query = new URLSearchParams({ projectId, limit: "50" });
    if (cursor) query.set("cursor", cursor);
    const page = parseCloudExperimentList(await cloudRequest<unknown>(`/workspace/experiments?${query}`));
    for (const experiment of page.experiments) {
      if (experiment.project_id !== projectId || ids.has(experiment.id)) throw new Error("The cloud service returned duplicate or cross-project experiment metadata.");
      ids.add(experiment.id);
      experiments.push(experiment);
      if (experiments.length > MAX_CLOUD_EXPERIMENTS) throw new Error("This project has too much experiment history to load in one sync. Contact support before retrying.");
    }
    if (page.nextCursor === null) return experiments;
    if (cursors.has(page.nextCursor)) throw new Error("The cloud service returned a repeated experiment cursor.");
    cursors.add(page.nextCursor);
    cursor = page.nextCursor;
  }
  throw new Error("The cloud experiment history exceeded its safe pagination limit.");
}

export async function syncCloudExperimentMetadata(
  experiment: GuestExperiment,
  expectedRevision: number | null,
): Promise<CloudExperimentManifest> {
  if (expectedRevision !== null && (!Number.isSafeInteger(expectedRevision) || expectedRevision < 1)) {
    throw new Error("The cloud experiment revision is invalid; reload the account workspace before syncing.");
  }
  const payload = {
    schema_version: experiment.schema_version,
    project_id: experiment.project_id,
    module_id: "classical-ml-workspace",
    title: experiment.title,
    notes: experiment.notes,
    tags: experiment.tags,
    baseline_run_id: experiment.baseline_run_id,
    parent_experiment_id: experiment.parent_experiment_id,
    created_at: experiment.created_at,
    updated_at: experiment.updated_at,
    expected_revision: expectedRevision,
  };
  return parseCloudExperiment(await cloudRequest<unknown>(`/workspace/experiments/${encodeURIComponent(experiment.id)}`, {
    method: "PUT",
    body: JSON.stringify(payload),
  }));
}

export async function deleteCloudExperimentMetadata(experimentId: string, expectedRevision: number): Promise<{ deleted: true; revision: number; deleted_at: string }> {
  if (!UUID_PATTERN.test(experimentId) || !Number.isSafeInteger(expectedRevision) || expectedRevision < 1) {
    throw new Error("Select a valid cloud experiment revision before deleting.");
  }
  const query = new URLSearchParams({ expectedRevision: String(expectedRevision) });
  return parseCloudExperimentDelete(await cloudRequest<unknown>(`/workspace/experiments/${encodeURIComponent(experimentId)}?${query}`, { method: "DELETE" }));
}

export async function syncCloudRuns(project: GuestProject, items: Array<{ run: GuestRunSnapshot; parentRunId: string | null }>): Promise<void> {
  await cloudRequest("/workspace/sync", {
    method: "POST",
    body: JSON.stringify({ project: { id: project.id, name: project.name }, runs: items }),
  });
}

export async function downloadCloudRun(runId: string): Promise<GuestRunSnapshot> {
  return cloudRequest<GuestRunSnapshot>(`/workspace/runs/${encodeURIComponent(runId)}`);
}

export async function deleteCloudRun(runId: string): Promise<{ deleted: boolean; objectDeleted: boolean }> {
  return cloudRequest<{ deleted: boolean; objectDeleted: boolean }>(`/workspace/runs/${encodeURIComponent(runId)}`, { method: "DELETE" });
}

export async function deleteCloudAccount(): Promise<{ accountDeleted: boolean; cleanupPending: number; syncsInFlight: number }> {
  return cloudRequest("/account", { method: "DELETE" }, parseCloudAccountDeletion);
}
