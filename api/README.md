# Confluence Hono API foundation

This package is a stateless Cloudflare Workers/Hono starting point for the future cloud API. It deliberately exposes only health, a truthful capability manifest, and an OpenAPI document whose response schemas are generated from the shared Zod contracts. Scientific execution remains browser-side. Identity, D1/R2, sync, artifact storage, and hosted AI report as not configured or disabled. No existing FastAPI route is replaced.

## Run and verify locally

From this directory:

```sh
npm ci
npm test
npm run typecheck
npm run dev
```

Wrangler local mode permits only `http://localhost:3000`. Preview and production use reserved `.example` origins in `wrangler.jsonc`; replace them only after verifying the real Vercel hostnames and environment separation. Do not add wildcards or production secrets to previews. Deployment is intentionally not wired to CI in this slice.

## Contract and security boundary

All responses include a validated request ID, safe errors, no-store caching, and baseline browser security headers. Browser CORS is exact-origin allowlisted and never enables credentials. Only GET/HEAD/OPTIONS are supported; URL size and query parameters are bounded. Wrangler configures [Cloudflare's built-in Rate Limiting binding](https://developers.cloudflare.com/workers/runtime-apis/bindings/rate-limit/) at 120 requests per minute, keyed by a SHA-256 digest of the edge-provided client address. Cloudflare documents these limits as approximate and per-location. This is anonymous abuse/load shedding, not identity, authorization, a strict global quota, or protection against distributed clients. A configured limiter failure rejects requests with a safe 503; capabilities report whether the binding is present. Rate-limit namespace IDs in `wrangler.jsonc` are placeholders: assign unique IDs in the owner's Cloudflare account and verify the actual Vercel origins before any deployment. No rate-limit counters are stored in D1/KV/Durable Objects. There are no write routes, auth cookies, D1/R2 bindings, AI provider calls, or numerical workloads yet.

The initial `/v1` namespace does not collide with existing `/api/...` FastAPI routes documented in `docs/API.md`. It does not proxy or duplicate them. Add persistence only together with tested authentication, ownership, migrations, idempotency, and conflict behavior under UPDATE.md §8.4–8.5.
