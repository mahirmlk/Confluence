import type { GuestProject, GuestRunSnapshot } from "./guest-runs";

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

export interface CloudProjectManifest {
  id: string;
  name: string;
  revision: number;
  createdAt: string;
  runCount: number;
}

export interface CloudCapabilities {
  identity: "configured" | "not-configured";
  persistence: "configured-private-runs" | "not-configured";
  signInProviders: Array<"github">;
}

export class CloudRequestError extends Error {
  constructor(readonly status: number, readonly code: string | null, message: string) {
    super(message);
    this.name = "CloudRequestError";
  }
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

async function cloudRequest<T>(path: string, init: RequestInit = {}): Promise<T> {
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
  if (response.status === 204) return undefined as T;
  return response.json() as Promise<T>;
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
  const result = await cloudRequest<{ projects: CloudProjectManifest[] }>("/workspace/projects");
  return result.projects;
}

export async function createCloudProjectMetadata(project: Pick<GuestProject, "id" | "name">): Promise<CloudProjectManifest> {
  const result = await cloudRequest<{ project: Omit<CloudProjectManifest, "runCount">; created: boolean }>("/workspace/projects", {
    method: "POST",
    body: JSON.stringify(project),
  });
  return { ...result.project, runCount: 0 };
}

export async function renameCloudProjectMetadata(projectId: string, expectedRevision: number, name: string): Promise<void> {
  await cloudRequest(`/workspace/projects/${encodeURIComponent(projectId)}`, {
    method: "PATCH",
    body: JSON.stringify({ expectedRevision, name }),
  });
}

export async function deleteCloudProjectMetadata(projectId: string, expectedRevision: number): Promise<void> {
  const query = new URLSearchParams({ expectedRevision: String(expectedRevision) });
  await cloudRequest(`/workspace/projects/${encodeURIComponent(projectId)}?${query}`, { method: "DELETE" });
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
  return cloudRequest<{ accountDeleted: boolean; cleanupPending: number; syncsInFlight: number }>("/account", { method: "DELETE" });
}
