import assert from "node:assert/strict";
import test from "node:test";
import { app } from "../src/index.js";

const env = { ALLOWED_ORIGINS: "https://confluence.example,http://localhost:3000" };
const request = (path: string, init?: RequestInit) => app.request(`https://api.example${path}`, init, env);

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
    persistence: "not-configured",
    hostedAI: "disabled",
    availableOperations: ["health", "capabilities", "openapi"],
  });
});

test("OpenAPI paths match all advertised routes and reference Zod schemas", async () => {
  const response = await request("/v1/openapi.json");
  assert.equal(response.status, 200);
  const spec = await response.json() as {
    paths: Record<string, unknown>;
    components: { schemas: Record<string, { type?: string }> };
  };
  assert.deepEqual(Object.keys(spec.paths).sort(), ["/capabilities", "/health", "/openapi.json"]);
  assert.equal(spec.components.schemas.Capabilities.type, "object");
  assert.equal(spec.components.schemas.Health.type, "object");
  assert.equal(spec.components.schemas.ApiError.type, "object");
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
  assert.equal(allowed.headers.get("access-control-allow-credentials"), null);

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

test("rejects declared or streamed request bodies before route handling", async () => {
  const declared = await request("/v1/health", { headers: { "content-length": "1" } });
  assert.equal(declared.status, 400);
  const transferEncoded = await request("/v1/health", { headers: { "transfer-encoding": "chunked" } });
  assert.equal(transferEncoded.status, 400);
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
