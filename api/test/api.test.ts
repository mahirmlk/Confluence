import assert from "node:assert/strict";
import test from "node:test";
import { app } from "../src/index.js";
import { LAB_MODULES, validateLabConfig } from "../../packages/module-registry/index.cjs";

const env = { ALLOWED_ORIGINS: "https://confluence.example,http://localhost:3000" };
type TestRateLimiter = { limit(input: { key: string }): Promise<{ success: boolean }> };
const request = (
  path: string,
  init?: RequestInit,
  rateLimiter?: TestRateLimiter,
) => app.request(`https://api.example${path}`, init, { ...env, RATE_LIMITER: rateLimiter });

test("health returns a request id and hardening headers", async () => {
  const response = await request("/v1/health");
  assert.equal(response.status, 200);
  assert.equal(response.headers.get("x-content-type-options"), "nosniff");
  assert.equal(response.headers.get("x-frame-options"), "DENY");
  assert.equal(response.headers.get("cache-control"), "no-store");
  const body = await response.json() as { requestId: string };
  assert.equal(body.requestId, response.headers.get("x-request-id"));
});

test("capabilities truthfully report disabled cloud operations", async () => {
  const response = await request("/v1/capabilities");
  assert.equal(response.status, 200);
  assert.deepEqual(await response.json(), {
    apiVersion: "v1",
    mode: "foundation",
    scientificCompute: "browser-only",
    identity: "not-configured",
    signInProviders: [],
    persistence: "not-configured",
    experimentMetadata: "not-configured",
    hostedAI: "disabled",
    rateLimiting: "not-configured",
    availableOperations: ["health", "capabilities", "modules", "openapi", "session"],
  });
});

test("public module catalog is sourced from the shared registry and preserves its local contracts", async () => {
  const response = await request("/v1/modules");
  assert.equal(response.status, 200);
  const body = await response.json() as { modules: typeof LAB_MODULES };
  assert.deepEqual(body.modules, LAB_MODULES);
  assert.equal(new Set(body.modules.map(({ id }) => id)).size, body.modules.length);
  assert.ok(body.modules.every(({ capabilities }) => capabilities?.computeEstimate.status === "not-measured"));
  const executableSchemaModules = body.modules.filter(({ capabilities }) => capabilities?.configSchema !== undefined).map(({ id }) => id).sort();
  assert.deepEqual(executableSchemaModules, [
    "agent-evaluation", "agent-guardrails", "agent-workflow", "bayes", "chain-rule", "classical-ml-workspace", "computer-vision", "derivatives", "discrete-probability", "flow-matching", "forecasting", "generative-diffusion",
    "inference-efficiency", "info-theory", "logistic-regression", "matrices", "matrix-svd", "multivariable-calculus", "mutual-information", "neural-network", "optimization", "pipeline-engineering",
    "reinforcement-learning", "retrieval", "sampling-statistics", "span-bases", "text-generation", "tokenizer-position", "transformer-microscope", "vectors",
  ]);
});

test("shared executable config validation rejects sparse vectors before serialization", () => {
  const vectorA = new Array<number>(2);
  vectorA[0] = 3;
  const result = validateLabConfig("vectors", 1, { vectorA, vectorB: [4, 0] });
  assert.equal(result.valid, false);
});

test("reports the approximate rate limiter only when the binding exists", async () => {
  const response = await request("/v1/capabilities", undefined, { limit: async () => ({ success: true }) });
  assert.equal(response.status, 200);
  const body = await response.json() as { rateLimiting: string };
  assert.equal(body.rateLimiting, "configured-approximate");
});

test("OpenAPI paths match all advertised routes and reference Zod schemas", async () => {
  const response = await request("/v1/openapi.json");
  assert.equal(response.status, 200);
  const spec = await response.json() as {
    paths: Record<string, unknown>;
    components: { schemas: Record<string, { type?: string }> };
  };
  assert.deepEqual(Object.keys(spec.paths).sort(), ["/account", "/auth/sign-in/social", "/auth/sign-out", "/capabilities", "/health", "/modules", "/openapi.json", "/session", "/workspace/experiments", "/workspace/experiments/{experimentId}", "/workspace/projects", "/workspace/projects/{projectId}", "/workspace/runs", "/workspace/runs/{runId}", "/workspace/sync"]);
  assert.equal(spec.components.schemas.Capabilities.type, "object");
  assert.equal(spec.components.schemas.Health.type, "object");
  assert.equal(spec.components.schemas.ApiError.type, "object");
  assert.equal(spec.components.schemas.ModuleCatalog.type, "object");
  assert.equal(spec.components.schemas.WorkspaceExperimentList.type, "object");
  assert.equal(spec.components.schemas.WorkspaceExperimentUpsert.type, "object");
});

test("experiment metadata routes require the authenticated workspace and reject unsupported methods", async () => {
  const list = await request("/v1/workspace/experiments?projectId=50c711f8-e3f7-4c6a-a4b0-d0a90f59b419");
  assert.equal(list.status, 503);
  const unsupported = await request("/v1/workspace/experiments", { method: "POST" });
  assert.equal(unsupported.status, 405);
});

test("echoes only a well-formed request UUID", async () => {
  const validId = "d73cb2f2-46bf-4af4-8f21-a26a3c778e01";
  const accepted = await request("/v1/health", { headers: { "x-request-id": validId } });
  assert.equal(accepted.headers.get("x-request-id"), validId);
  const rejected = await request("/v1/health", { headers: { "x-request-id": "not-a-uuid" } });
  assert.match(rejected.headers.get("x-request-id") ?? "", /^[0-9a-f-]{36}$/i);
});

test("permits exact CORS origins and rejects lookalikes", async () => {
  const allowed = await request("/v1/health", { headers: { origin: "https://confluence.example" } });
  assert.equal(allowed.headers.get("access-control-allow-origin"), "https://confluence.example");
  assert.equal(allowed.headers.get("access-control-allow-credentials"), "true");

  const denied = await request("/v1/health", { headers: { origin: "https://confluence.example.attacker.test" } });
  assert.equal(denied.status, 403);
  assert.equal(denied.headers.get("access-control-allow-origin"), null);
  const body = await denied.json() as { error: { code: string; requestId: string } };
  assert.equal(body.error.code, "ORIGIN_NOT_ALLOWED");
  assert.ok(body.error.requestId);
});

test("handles allowed preflight narrowly", async () => {
  const response = await request("/v1/health", {
    method: "OPTIONS",
    headers: { origin: "http://localhost:3000", "access-control-request-method": "GET" },
  });
  assert.equal(response.status, 204);
  assert.equal(response.headers.get("access-control-allow-methods"), "GET, HEAD, OPTIONS");
  assert.equal(response.headers.get("access-control-allow-headers"), "content-type, x-request-id");
  assert.equal(response.headers.get("strict-transport-security"), "max-age=31536000");
});

test("rejects disallowed methods or headers in CORS preflight", async () => {
  const response = await request("/v1/health", {
    method: "OPTIONS",
    headers: {
      origin: "https://confluence.example",
      "access-control-request-method": "POST",
      "access-control-request-headers": "authorization",
    },
  });
  assert.equal(response.status, 403);
  const body = await response.json() as { error: { code: string } };
  assert.equal(body.error.code, "PREFLIGHT_NOT_ALLOWED");
});

test("rejects writes, arbitrary query strings and oversized request URLs", async () => {
  const write = await request("/v1/health", { method: "POST" });
  assert.equal(write.status, 405);
  const query = await request("/v1/health?anything=1");
  assert.equal(query.status, 400);
  const huge = await request(`/v1/health?x=${"a".repeat(2_100)}`);
  assert.equal(huge.status, 414);
});

test("keeps OAuth callback query parameters and requires Origin for auth writes", async () => {
  const callback = await request("/v1/auth/callback/github?code=sample&state=sample");
  assert.equal(callback.status, 503);
  assert.equal(((await callback.json()) as { error: { code: string } }).error.code, "IDENTITY_NOT_CONFIGURED");
  const signIn = await request("/v1/auth/sign-in/social", { method: "POST", body: "{}" });
  assert.equal(signIn.status, 403);
  assert.equal(((await signIn.json()) as { error: { code: string } }).error.code, "ORIGIN_REQUIRED");
  const accountDelete = await request("/v1/account", { method: "DELETE" });
  assert.equal(accountDelete.status, 403);
  assert.equal(((await accountDelete.json()) as { error: { code: string } }).error.code, "ORIGIN_REQUIRED");
  const session = await request("/v1/session");
  assert.deepEqual(await session.json(), { status: "not-configured", session: null });
});

test("allows only the account DELETE browser preflight", async () => {
  const allowed = await request("/v1/account", {
    method: "OPTIONS",
    headers: { origin: "https://confluence.example", "access-control-request-method": "DELETE" },
  });
  assert.equal(allowed.status, 204);
  assert.equal(allowed.headers.get("access-control-allow-methods"), "DELETE, OPTIONS");
  const denied = await request("/v1/account", {
    method: "OPTIONS",
    headers: { origin: "https://confluence.example", "access-control-request-method": "POST" },
  });
  assert.equal(denied.status, 403);
});

test("project-delete revision query passes the narrow request query allowlist", async () => {
  const response = await request("/v1/workspace/projects/6c8c6f25-1ab1-4b99-afc6-1fba811e17ce?expectedRevision=2", {
    method: "DELETE",
    headers: { origin: "https://confluence.example" },
  });
  assert.equal(response.status, 503);
  assert.equal(((await response.json()) as { error: { code: string } }).error.code, "IDENTITY_NOT_CONFIGURED");
});

test("project CRUD preflights expose only route-specific write methods", async () => {
  const projectPath = "/v1/workspace/projects/6c8c6f25-1ab1-4b99-afc6-1fba811e17ce";
  const cases = [
    ["/v1/workspace/projects", "POST", "GET, POST, OPTIONS"],
    [projectPath, "PATCH", "PATCH, DELETE, OPTIONS"],
    [projectPath, "DELETE", "PATCH, DELETE, OPTIONS"],
  ] as const;
  for (const [path, method, expectedMethods] of cases) {
    const response = await request(path, {
      method: "OPTIONS",
      headers: { origin: "https://confluence.example", "access-control-request-method": method, "access-control-request-headers": "content-type" },
    });
    assert.equal(response.status, 204, `${method} preflight for ${path}`);
    assert.equal(response.headers.get("access-control-allow-methods"), expectedMethods);
  }
  const missingOrigin = await request(projectPath, { method: "PATCH" });
  assert.equal(missingOrigin.status, 403);
  assert.equal(((await missingOrigin.json()) as { error: { code: string } }).error.code, "ORIGIN_REQUIRED");
});

test("rejects declared or streamed request bodies before route handling", async () => {
  const declared = await request("/v1/health", { headers: { "content-length": "1" } });
  assert.equal(declared.status, 400);
  const transferEncoded = await request("/v1/health", { headers: { "transfer-encoding": "chunked" } });
  assert.equal(transferEncoded.status, 400);
});

test("bounds streamed project JSON before route parsing", async () => {
  const body = new ReadableStream<Uint8Array>({
    start(controller) { controller.enqueue(new Uint8Array(4_097)); controller.close(); },
  });
  const response = await request("/v1/workspace/projects", {
    method: "POST",
    headers: { origin: "https://confluence.example", "content-type": "application/json" },
    body,
    duplex: "half",
  } as RequestInit);
  assert.equal(response.status, 413);
  assert.equal(((await response.json()) as { error: { code: string } }).error.code, "REQUEST_TOO_LARGE");
});

test("uses a safe error envelope for unknown routes", async () => {
  const response = await request("/v1/private");
  assert.equal(response.status, 404);
  const body = await response.json() as { error: { code: string; message: string; requestId: string; retryable: boolean } };
  assert.deepEqual(body.error, {
    code: "NOT_FOUND",
    message: "The requested API route does not exist.",
    requestId: body.error.requestId,
    retryable: false,
  });
  assert.equal(body.error.requestId, response.headers.get("x-request-id"));
});

test("applies the edge limiter using a hashed client address and returns a safe 429", async () => {
  const seenKeys: string[] = [];
  const response = await request(
    "/v1/health",
    { headers: { "cf-connecting-ip": "203.0.113.8", origin: "https://confluence.example" } },
    { limit: async ({ key }) => { seenKeys.push(key); return { success: false }; } },
  );

  assert.equal(response.status, 429);
  assert.equal(response.headers.get("access-control-allow-origin"), "https://confluence.example");
  assert.equal(response.headers.get("cache-control"), "no-store");
  assert.equal(response.headers.get("x-content-type-options"), "nosniff");
  const body = await response.json() as { error: { code: string; retryable: boolean; requestId: string } };
  assert.equal(body.error.code, "RATE_LIMITED");
  assert.equal(body.error.retryable, true);
  assert.equal(body.error.requestId, response.headers.get("x-request-id"));
  assert.equal(seenKeys.length, 1);
  assert.match(seenKeys[0], /^anonymous:[0-9a-f]{64}$/);
  assert.equal(seenKeys[0].includes("203.0.113.8"), false);
});

test("fails closed if the configured limiter is unavailable", async () => {
  const response = await request("/v1/health", undefined, {
    limit: async () => { throw new Error("binding unavailable"); },
  });
  assert.equal(response.status, 503);
  const body = await response.json() as { error: { code: string; retryable: boolean } };
  assert.equal(body.error.code, "RATE_LIMIT_UNAVAILABLE");
  assert.equal(body.error.retryable, true);
});

test("bypasses preflight but rate-limits rejected API writes", async () => {
  let calls = 0;
  const limiter = { limit: async () => { calls += 1; return { success: true }; } };
  const preflight = await request("/v1/health", {
    method: "OPTIONS",
    headers: { origin: "https://confluence.example", "access-control-request-method": "GET" },
  }, limiter);
  const write = await request("/v1/health", { method: "POST" }, limiter);
  assert.equal(preflight.status, 204);
  assert.equal(write.status, 405);
  assert.equal(calls, 1);
});
