import { Hono, type Context } from "hono";
import { HTTPException } from "hono/http-exception";
import { AccountDeletionSchema, ApiErrorSchema, CapabilitiesSchema, HealthSchema, MODULE_CATALOG, OPENAPI_DOCUMENT, RequestIdSchema, SessionSchema } from "./contracts.js";
import { createAuth, isAuthConfigured, type AuthEnvironment } from "./auth.js";
import { createProject, deleteExperiment, deletePrivateAccount, deleteProject, deleteRun, getRun, listExperiments, listProjects, listRuns, MAX_SYNC_BATCH_BYTES, parseSyncBatch, renameProject, syncBatch, upsertExperiment, WorkspaceError } from "./workspace.js";

export type Bindings = AuthEnvironment & {
  /** Comma-separated exact origins. Wildcards are deliberately unsupported. */
  ALLOWED_ORIGINS: string;
  /** Cloudflare's approximate per-location request limiter; absent only in unconfigured tests/dev. */
  RATE_LIMITER?: { limit(input: { key: string }): Promise<{ success: boolean }> };
};
type Variables = { requestId: string };
type AppContext = Context<{ Bindings: Bindings; Variables: Variables }>;

const MAX_URL_LENGTH = 2_048;
const MAX_AUTH_BODY_BYTES = 64 * 1024;
const MAX_WORKSPACE_BODY_BYTES = MAX_SYNC_BATCH_BYTES;
const MAX_PROJECT_BODY_BYTES = 4 * 1024;
const MAX_EXPERIMENT_BODY_BYTES = 16 * 1024;
const UUID_PATTERN = /^[0-9a-f]{8}-[0-9a-f]{4}-[1-8][0-9a-f]{3}-[89ab][0-9a-f]{3}-[0-9a-f]{12}$/i;
const READ_METHODS = "GET, HEAD, OPTIONS";
const AUTH_METHODS = "GET, HEAD, POST, OPTIONS";

async function readBoundedBody(request: Request, maxBytes: number): Promise<ArrayBuffer | null> {
  if (!request.body) return new ArrayBuffer(0);
  const reader = request.body.getReader();
  const chunks: Uint8Array[] = [];
  let total = 0;
  try {
    while (true) {
      const { done, value } = await reader.read();
      if (done) break;
      if (value.byteLength > maxBytes - total) {
        await reader.cancel().catch(() => undefined);
        return null;
      }
      total += value.byteLength;
      chunks.push(value);
    }
  } catch (error) {
    await reader.cancel().catch(() => undefined);
    throw error;
  } finally {
    reader.releaseLock();
  }
  const bounded = new Uint8Array(total);
  let offset = 0;
  for (const chunk of chunks) {
    bounded.set(chunk, offset);
    offset += chunk.byteLength;
  }
  return bounded.buffer as ArrayBuffer;
}
const ALLOWED_HEADERS = "content-type, x-request-id";
const ALLOWED_HEADER_SET = new Set(ALLOWED_HEADERS.split(", "));
const AUTH_PATH = "/v1/auth";
const WORKSPACE_PATH = "/v1/workspace";
const ACCOUNT_PATH = "/v1/account";

function isAuthPath(pathname: string): boolean {
  return pathname === AUTH_PATH || pathname.startsWith(`${AUTH_PATH}/`);
}

function methodsForPath(pathname: string): string {
  if (isAuthPath(pathname)) return AUTH_METHODS;
  if (pathname === ACCOUNT_PATH) return "DELETE, OPTIONS";
  if (pathname === `${WORKSPACE_PATH}/sync`) return "POST, OPTIONS";
  if (pathname === `${WORKSPACE_PATH}/projects`) return "GET, POST, OPTIONS";
  if (/^\/v1\/workspace\/projects\/[0-9a-f-]{36}$/i.test(pathname)) return "PATCH, DELETE, OPTIONS";
  if (pathname === `${WORKSPACE_PATH}/experiments`) return "GET, OPTIONS";
  if (/^\/v1\/workspace\/experiments\/[0-9a-f-]{36}$/i.test(pathname)) return "PUT, DELETE, OPTIONS";
  if (pathname === `${WORKSPACE_PATH}/runs`) return "GET, OPTIONS";
  if (/^\/v1\/workspace\/runs\/[0-9a-f-]{36}$/i.test(pathname)) return "GET, DELETE, OPTIONS";
  return READ_METHODS;
}

function isWorkspacePath(pathname: string): boolean { return pathname === WORKSPACE_PATH || pathname.startsWith(`${WORKSPACE_PATH}/`); }

function parseOrigins(raw: string | undefined): Set<string> {
  return new Set((raw ?? "").split(",").map((value) => value.trim()).filter((value) => {
    if (!value || value.includes("*") || value === "null") return false;
    try {
      const url = new URL(value);
      return (url.protocol === "https:" || url.hostname === "localhost" || url.hostname === "127.0.0.1") &&
        url.origin === value && !url.username && !url.password;
    } catch {
      return false;
    }
  }));
}

function safeRequestId(input: string | null): string {
  if (input && UUID_PATTERN.test(input) && RequestIdSchema.safeParse(input).success) return input;
  return crypto.randomUUID();
}

function applySecurityHeaders(response: Response): Response {
  const headers = new Headers(response.headers);
  headers.set("X-Content-Type-Options", "nosniff");
  headers.set("X-Frame-Options", "DENY");
  headers.set("Referrer-Policy", "no-referrer");
  headers.set("Permissions-Policy", "camera=(), microphone=(), geolocation=()");
  headers.set("Content-Security-Policy", "default-src 'none'; frame-ancestors 'none'; base-uri 'none'");
  headers.set("Cache-Control", "no-store");
  headers.set("Strict-Transport-Security", "max-age=31536000");
  return new Response(response.body, { status: response.status, statusText: response.statusText, headers });
}

function errorResponse(requestId: string, code: string, message: string, status: number, retryable = false, origin?: string): Response {
  const body = ApiErrorSchema.parse({ error: { code, message, requestId, retryable } });
  const headers = new Headers({ "X-Request-ID": requestId, Vary: "Origin" });
  if (origin) {
    headers.set("Access-Control-Allow-Origin", origin);
    headers.set("Access-Control-Allow-Credentials", "true");
  }
  return applySecurityHeaders(Response.json(body, { status, headers }));
}

export const app = new Hono<{ Bindings: Bindings; Variables: Variables }>();

app.use("*", async (c, next) => {
  const requestId = safeRequestId(c.req.header("x-request-id") ?? null);
  c.set("requestId", requestId);
  c.header("X-Request-ID", requestId);
  c.header("Vary", "Origin");
  c.header("X-Content-Type-Options", "nosniff");
  c.header("X-Frame-Options", "DENY");
  c.header("Referrer-Policy", "no-referrer");
  c.header("Permissions-Policy", "camera=(), microphone=(), geolocation=()");
  c.header("Content-Security-Policy", "default-src 'none'; frame-ancestors 'none'; base-uri 'none'");
  c.header("Cache-Control", "no-store");
  c.header("Strict-Transport-Security", "max-age=31536000");

  if (c.req.url.length > MAX_URL_LENGTH) {
    return applySecurityHeaders(errorResponse(requestId, "REQUEST_TOO_LARGE", "Request URL exceeds the allowed length.", 414));
  }

  const origin = c.req.header("origin");
  const origins = parseOrigins(c.env.ALLOWED_ORIGINS);
  if (origin && !origins.has(origin)) {
    return applySecurityHeaders(errorResponse(requestId, "ORIGIN_NOT_ALLOWED", "This origin is not allowed.", 403));
  }

  if (c.req.method === "OPTIONS") {
    if (!origin) return applySecurityHeaders(errorResponse(requestId, "ORIGIN_REQUIRED", "CORS preflight requires an allowed origin.", 400));
    const methods = methodsForPath(new URL(c.req.url).pathname);
    const allowedMethods = new Set(methods.split(", "));
    const requestedMethod = c.req.header("access-control-request-method")?.toUpperCase();
    const requestedHeaders = (c.req.header("access-control-request-headers") ?? "")
      .split(",").map((value) => value.trim().toLowerCase()).filter(Boolean);
    if (!requestedMethod || !allowedMethods.has(requestedMethod) || requestedHeaders.some((header) => !ALLOWED_HEADER_SET.has(header))) {
      return applySecurityHeaders(errorResponse(requestId, "PREFLIGHT_NOT_ALLOWED", "The requested cross-origin operation is not allowed.", 403));
    }
    const headers = new Headers({
      "Access-Control-Allow-Origin": origin,
      "Access-Control-Allow-Methods": methods,
      "Access-Control-Allow-Headers": ALLOWED_HEADERS,
      "Access-Control-Allow-Credentials": "true",
      "Access-Control-Max-Age": "600",
      Vary: "Origin",
      "X-Request-ID": requestId,
    });
    return applySecurityHeaders(new Response(null, { status: 204, headers }));
  }

  if (origin) {
    c.header("Access-Control-Allow-Origin", origin);
    c.header("Access-Control-Allow-Credentials", "true");
  }
  await next();
});

app.use("*", async (c, next) => {
  const limiter = c.env.RATE_LIMITER;
  if (!limiter || c.req.method === "OPTIONS") return next();

  try {
    // Cloudflare overwrites CF-Connecting-IP at its edge. Hash the value before
    // using it as a rate-limit key so the limiter does not retain the raw IP.
    // An absent address gets one shared fallback bucket rather than bypassing
    // the control entirely.
    const suppliedIp = c.req.header("cf-connecting-ip")?.trim() ?? "";
    const address = suppliedIp.length > 0 && suppliedIp.length <= 64 ? suppliedIp : "unknown";
    const digest = await crypto.subtle.digest("SHA-256", new TextEncoder().encode(address));
    const hash = [...new Uint8Array(digest)].map((byte) => byte.toString(16).padStart(2, "0")).join("");
    const { success } = await limiter.limit({ key: `anonymous:${hash}` });
    if (!success) {
      return errorResponse(
        c.get("requestId"),
        "RATE_LIMITED",
        "Request limit exceeded. Try again shortly.",
        429,
        true,
        c.req.header("origin"),
      );
    }
  } catch {
    // Fail closed while the binding is configured: silently bypassing a broken
    // control would turn a configuration/runtime fault into unlimited traffic.
    return errorResponse(
      c.get("requestId"),
      "RATE_LIMIT_UNAVAILABLE",
      "The request could not be processed right now.",
      503,
      true,
      c.req.header("origin"),
    );
  }
  await next();
});

app.use("*", async (c, next) => {
  const pathname = new URL(c.req.url).pathname;
  const authPath = isAuthPath(new URL(c.req.url).pathname);
  const workspacePath = isWorkspacePath(pathname);
  const accountPath = pathname === ACCOUNT_PATH;
  const allowedMethods = new Set(methodsForPath(pathname).split(", "));
  if ((authPath || workspacePath || accountPath) && !allowedMethods.has(c.req.method)) {
    return errorResponse(c.get("requestId"), "METHOD_NOT_ALLOWED", "This authentication or workspace route does not accept this method.", 405, false, c.req.header("origin"));
  }
  if ((authPath || workspacePath || accountPath) && ["POST", "PATCH", "PUT", "DELETE"].includes(c.req.method) && !c.req.header("origin")) {
    return errorResponse(c.get("requestId"), "ORIGIN_REQUIRED", "Authentication and workspace writes require an allowed browser origin.", 403);
  }
  if (!authPath && !workspacePath && !accountPath && c.req.method !== "GET" && c.req.method !== "HEAD" && c.req.method !== "OPTIONS") {
    return errorResponse(c.get("requestId"), "METHOD_NOT_ALLOWED", "This API foundation accepts read-only requests only.", 405, false, c.req.header("origin"));
  }
  const contentLength = c.req.header("content-length");
  const hasBody = c.req.raw.body !== null || (contentLength !== undefined && contentLength !== "0") || c.req.header("transfer-encoding") !== undefined;
  if (hasBody && !authPath && !workspacePath) {
    await c.req.raw.body?.cancel().catch(() => undefined);
    return errorResponse(c.get("requestId"), "BODY_NOT_ALLOWED", "This read-only API does not accept request bodies.", 400, false, c.req.header("origin"));
  }
  if (workspacePath && c.req.method === "DELETE" && hasBody) {
    await c.req.raw.body?.cancel().catch(() => undefined);
    return errorResponse(c.get("requestId"), "BODY_NOT_ALLOWED", "Workspace DELETE requests do not accept a body.", 400, false, c.req.header("origin"));
  }
  if ((authPath && c.req.method === "POST" || workspacePath && ["POST", "PATCH", "PUT"].includes(c.req.method)) && hasBody) {
    const projectPath = pathname === `${WORKSPACE_PATH}/projects` || pathname.startsWith(`${WORKSPACE_PATH}/projects/`);
    const experimentPath = pathname === `${WORKSPACE_PATH}/experiments` || pathname.startsWith(`${WORKSPACE_PATH}/experiments/`);
    const maxBodyBytes = authPath ? MAX_AUTH_BODY_BYTES : projectPath ? MAX_PROJECT_BODY_BYTES : experimentPath ? MAX_EXPERIMENT_BODY_BYTES : MAX_WORKSPACE_BODY_BYTES;
    if (contentLength !== undefined && (!/^\d+$/.test(contentLength) || Number(contentLength) > maxBodyBytes)) {
      await c.req.raw.body?.cancel().catch(() => undefined);
      return errorResponse(c.get("requestId"), "REQUEST_TOO_LARGE", "Request body exceeds the allowed size.", 413, false, c.req.header("origin"));
    }
    let body: ArrayBuffer | null;
    try { body = await readBoundedBody(c.req.raw, maxBodyBytes); }
    catch {
      return errorResponse(c.get("requestId"), "INVALID_BODY", "Request body could not be read.", 400, false, c.req.header("origin"));
    }
    if (body === null) return errorResponse(c.get("requestId"), "REQUEST_TOO_LARGE", "Request body exceeds the allowed size.", 413, false, c.req.header("origin"));
    const original = c.req.raw;
    try { c.req.raw = new Request(original.url, { method: original.method, headers: original.headers, body, signal: original.signal }); }
    catch { return errorResponse(c.get("requestId"), "INVALID_BODY", "Request body could not be reconstructed safely.", 400, false, c.req.header("origin")); }
  }
  const projectDeletePath = c.req.method === "DELETE" && /^\/v1\/workspace\/projects\/[0-9a-f-]{36}$/i.test(pathname);
  const experimentDeletePath = c.req.method === "DELETE" && /^\/v1\/workspace\/experiments\/[0-9a-f-]{36}$/i.test(pathname);
  const queryAllowed = authPath || pathname === `${WORKSPACE_PATH}/runs` || pathname === `${WORKSPACE_PATH}/experiments` || projectDeletePath || experimentDeletePath;
  if (!queryAllowed && [...new URL(c.req.url).searchParams.keys()].length > 0) {
    return errorResponse(c.get("requestId"), "UNSUPPORTED_QUERY", "This endpoint does not accept query parameters.", 400, false, c.req.header("origin"));
  }
  await next();
});

app.get("/v1/health", (c) => c.json(HealthSchema.parse({ status: "ok", requestId: c.get("requestId") })));

app.get("/v1/capabilities", (c) => {
  const identityConfigured = isAuthConfigured(c.env);
  const persistenceConfigured = Boolean(identityConfigured && c.env.DB && c.env.WORKSPACE_RUNS);
  const experimentMetadataConfigured = Boolean(identityConfigured && c.env.DB);
  const capabilities = CapabilitiesSchema.parse({
    apiVersion: "v1",
    mode: "foundation",
    scientificCompute: "browser-only",
    identity: identityConfigured ? "configured" : "not-configured",
    signInProviders: identityConfigured ? ["github"] : [],
    persistence: persistenceConfigured ? "configured-private-runs" : "not-configured",
    experimentMetadata: experimentMetadataConfigured ? "configured-private-metadata" : "not-configured",
    hostedAI: "disabled",
    rateLimiting: c.env.RATE_LIMITER ? "configured-approximate" : "not-configured",
    availableOperations: ["health", "capabilities", "modules", "openapi", "session", ...(identityConfigured ? ["auth"] : []), ...(experimentMetadataConfigured ? ["private-project-management", "private-experiment-metadata", "private-account-delete"] : []), ...(persistenceConfigured ? ["private-run-sync"] : [])],
  });
  return c.json(capabilities);
});

app.get("/v1/modules", (c) => c.json(MODULE_CATALOG));

app.get("/v1/session", async (c) => {
  const auth = createAuth(c.env);
  if (!auth) return c.json(SessionSchema.parse({ session: null, status: "not-configured" }));
  const session = await auth.api.getSession({ headers: c.req.raw.headers });
  if (!session) return c.json(SessionSchema.parse({ session: null, status: "signed-out" }));
  return c.json(SessionSchema.parse({
    status: "signed-in",
    session: {
      user: { id: session.user.id, name: session.user.name, email: session.user.email, emailVerified: session.user.emailVerified, image: session.user.image ?? null },
      expiresAt: session.session.expiresAt.toISOString(),
    },
  }));
});

const authHandler = (c: AppContext) => {
  const auth = createAuth(c.env);
  if (!auth) return errorResponse(c.get("requestId"), "IDENTITY_NOT_CONFIGURED", "Account sign-in is not configured for this environment.", 503, true, c.req.header("origin"));
  return auth.handler(c.req.raw);
};
app.all("/v1/auth", authHandler);
app.all("/v1/auth/*", authHandler);

async function requireUser(c: AppContext, requireVerifiedEmail = true): Promise<string | Response> {
  const auth = createAuth(c.env);
  if (!auth) return errorResponse(c.get("requestId"), "IDENTITY_NOT_CONFIGURED", "Account sign-in is not configured for this environment.", 503, true, c.req.header("origin"));
  const session = await auth.api.getSession({ headers: c.req.raw.headers });
  if (!session) return errorResponse(c.get("requestId"), "AUTHENTICATION_REQUIRED", "Sign in to use private workspace sync.", 401, false, c.req.header("origin"));
  if (requireVerifiedEmail && !session.user.emailVerified) return errorResponse(c.get("requestId"), "VERIFIED_EMAIL_REQUIRED", "A verified identity is required for private workspace sync.", 403, false, c.req.header("origin"));
  return session.user.id;
}

app.get("/v1/workspace/runs", async (c) => {
  const userId = await requireUser(c);
  if (userId instanceof Response) return userId;
  try {
    return c.json(await listRuns(c.env, userId, new URL(c.req.url)));
  } catch (error) {
    if (error instanceof WorkspaceError) return errorResponse(c.get("requestId"), error.code, error.message, error.status, error.retryable, c.req.header("origin"));
    throw error;
  }
});

app.get("/v1/workspace/projects", async (c) => {
  const userId = await requireUser(c);
  if (userId instanceof Response) return userId;
  try {
    return c.json(await listProjects(c.env, userId));
  } catch (error) {
    if (error instanceof WorkspaceError) return errorResponse(c.get("requestId"), error.code, error.message, error.status, error.retryable, c.req.header("origin"));
    throw error;
  }
});

app.get("/v1/workspace/experiments", async (c) => {
  const userId = await requireUser(c);
  if (userId instanceof Response) return userId;
  try {
    return c.json(await listExperiments(c.env, userId, new URL(c.req.url)));
  } catch (error) {
    if (error instanceof WorkspaceError) return errorResponse(c.get("requestId"), error.code, error.message, error.status, error.retryable, c.req.header("origin"));
    throw error;
  }
});

app.post("/v1/workspace/projects", async (c) => {
  const userId = await requireUser(c);
  if (userId instanceof Response) return userId;
  if (!/^application\/json(?:\s*;|$)/i.test(c.req.header("content-type") ?? "")) return errorResponse(c.get("requestId"), "UNSUPPORTED_MEDIA_TYPE", "Project creation accepts JSON only.", 415, false, c.req.header("origin"));
  try {
    let body: unknown;
    try { body = await c.req.json(); }
    catch { return errorResponse(c.get("requestId"), "INVALID_JSON", "Project body must be valid JSON.", 400, false, c.req.header("origin")); }
    const result = await createProject(c.env, userId, body);
    return c.json(result, result.created ? 201 : 200);
  } catch (error) {
    if (error instanceof WorkspaceError) return errorResponse(c.get("requestId"), error.code, error.message, error.status, error.retryable, c.req.header("origin"));
    throw error;
  }
});

app.patch("/v1/workspace/projects/:projectId", async (c) => {
  const userId = await requireUser(c);
  if (userId instanceof Response) return userId;
  if (!/^application\/json(?:\s*;|$)/i.test(c.req.header("content-type") ?? "")) return errorResponse(c.get("requestId"), "UNSUPPORTED_MEDIA_TYPE", "Project updates accept JSON only.", 415, false, c.req.header("origin"));
  try {
    let body: unknown;
    try { body = await c.req.json(); }
    catch { return errorResponse(c.get("requestId"), "INVALID_JSON", "Project body must be valid JSON.", 400, false, c.req.header("origin")); }
    return c.json(await renameProject(c.env, userId, c.req.param("projectId"), body));
  } catch (error) {
    if (error instanceof WorkspaceError) return errorResponse(c.get("requestId"), error.code, error.message, error.status, error.retryable, c.req.header("origin"));
    throw error;
  }
});

app.put("/v1/workspace/experiments/:experimentId", async (c) => {
  const userId = await requireUser(c);
  if (userId instanceof Response) return userId;
  if (!/^application\/json(?:\s*;|$)/i.test(c.req.header("content-type") ?? "")) return errorResponse(c.get("requestId"), "UNSUPPORTED_MEDIA_TYPE", "Experiment metadata accepts JSON only.", 415, false, c.req.header("origin"));
  try {
    let body: unknown;
    try { body = await c.req.json(); }
    catch { return errorResponse(c.get("requestId"), "INVALID_JSON", "Experiment body must be valid JSON.", 400, false, c.req.header("origin")); }
    const saved = await upsertExperiment(c.env, userId, c.req.param("experimentId"), body);
    return c.json(saved.result, saved.created ? 201 : 200);
  } catch (error) {
    if (error instanceof WorkspaceError) return errorResponse(c.get("requestId"), error.code, error.message, error.status, error.retryable, c.req.header("origin"));
    throw error;
  }
});

app.delete("/v1/workspace/experiments/:experimentId", async (c) => {
  const userId = await requireUser(c);
  if (userId instanceof Response) return userId;
  try {
    const query = new URL(c.req.url).searchParams;
    const values = query.getAll("expectedRevision");
    if ([...query.keys()].some((key) => key !== "expectedRevision") || values.length !== 1 || !/^\d{1,9}$/.test(values[0])) return errorResponse(c.get("requestId"), "INVALID_EXPERIMENT_REVISION", "Supply one positive expectedRevision query value.", 400, false, c.req.header("origin"));
    return c.json(await deleteExperiment(c.env, userId, c.req.param("experimentId"), { expectedRevision: Number(values[0]) }));
  } catch (error) {
    if (error instanceof WorkspaceError) return errorResponse(c.get("requestId"), error.code, error.message, error.status, error.retryable, c.req.header("origin"));
    throw error;
  }
});

app.delete("/v1/workspace/projects/:projectId", async (c) => {
  const userId = await requireUser(c);
  if (userId instanceof Response) return userId;
  try {
    const query = new URL(c.req.url).searchParams;
    const values = query.getAll("expectedRevision");
    if ([...query.keys()].some((key) => key !== "expectedRevision") || values.length !== 1 || !/^\d{1,9}$/.test(values[0])) return errorResponse(c.get("requestId"), "INVALID_PROJECT_REVISION", "Supply one positive expectedRevision query value.", 400, false, c.req.header("origin"));
    return c.json(await deleteProject(c.env, userId, c.req.param("projectId"), { expectedRevision: Number(values[0]) }));
  } catch (error) {
    if (error instanceof WorkspaceError) return errorResponse(c.get("requestId"), error.code, error.message, error.status, error.retryable, c.req.header("origin"));
    throw error;
  }
});

app.post("/v1/workspace/sync", async (c) => {
  const userId = await requireUser(c);
  if (userId instanceof Response) return userId;
  if (c.req.header("origin") === undefined) return errorResponse(c.get("requestId"), "ORIGIN_REQUIRED", "Workspace writes require an allowed browser origin.", 403);
  if (!/^application\/json(?:\s*;|$)/i.test(c.req.header("content-type") ?? "")) return errorResponse(c.get("requestId"), "UNSUPPORTED_MEDIA_TYPE", "Workspace sync accepts JSON only.", 415, false, c.req.header("origin"));
  try {
    let body: unknown;
    try { body = await c.req.json(); }
    catch { return errorResponse(c.get("requestId"), "INVALID_JSON", "Workspace sync body must be valid JSON.", 400, false, c.req.header("origin")); }
    const batch = parseSyncBatch(body);
    const result = await syncBatch(c.env, userId, batch);
    return c.json(result, result.results.some((item) => item.status === "synced") ? 201 : 200);
  } catch (error) {
    if (error instanceof WorkspaceError) return errorResponse(c.get("requestId"), error.code, error.message, error.status, error.retryable, c.req.header("origin"));
    throw error;
  }
});

app.get("/v1/workspace/runs/:runId", async (c) => {
  const userId = await requireUser(c);
  if (userId instanceof Response) return userId;
  try {
    return c.json(await getRun(c.env, userId, c.req.param("runId")));
  } catch (error) {
    if (error instanceof WorkspaceError) return errorResponse(c.get("requestId"), error.code, error.message, error.status, error.retryable, c.req.header("origin"));
    throw error;
  }
});

app.delete("/v1/workspace/runs/:runId", async (c) => {
  const userId = await requireUser(c);
  if (userId instanceof Response) return userId;
  if (c.req.header("origin") === undefined) return errorResponse(c.get("requestId"), "ORIGIN_REQUIRED", "Workspace writes require an allowed browser origin.", 403);
  try {
    return c.json({ deleted: true, ...await deleteRun(c.env, userId, c.req.param("runId")) });
  } catch (error) {
    if (error instanceof WorkspaceError) return errorResponse(c.get("requestId"), error.code, error.message, error.status, error.retryable, c.req.header("origin"));
    throw error;
  }
});

app.delete(ACCOUNT_PATH, async (c) => {
  const userId = await requireUser(c, false);
  if (userId instanceof Response) return userId;
  if (c.req.header("origin") === undefined) return errorResponse(c.get("requestId"), "ORIGIN_REQUIRED", "Account deletion requires an allowed browser origin.", 403);
  try {
    const result = AccountDeletionSchema.parse(await deletePrivateAccount(c.env, userId));
    return c.json(result, result.accountDeleted ? 200 : 202);
  } catch (error) {
    if (error instanceof WorkspaceError) return errorResponse(c.get("requestId"), error.code, error.message, error.status, error.retryable, c.req.header("origin"));
    throw error;
  }
});

app.get("/v1/openapi.json", (c) => c.json(OPENAPI_DOCUMENT));

app.notFound((c) => errorResponse(c.get("requestId"), "NOT_FOUND", "The requested API route does not exist.", 404, false, c.req.header("origin")));

app.onError((error, c) => {
  const requestId = c.get("requestId") ?? crypto.randomUUID();
  if (error instanceof HTTPException) {
    return errorResponse(requestId, "REQUEST_REJECTED", "The request could not be processed.", error.status, false, c.req.header("origin"));
  }
  return errorResponse(requestId, "INTERNAL_ERROR", "An unexpected error occurred.", 500, true, c.req.header("origin"));
});

export default app;
