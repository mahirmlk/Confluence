# Confluence Cloud API

This package is the Cloudflare Workers/Hono application API. Scientific computation remains in browser workers. FastAPI and Redis remain available during migration until the `UPDATE.md` parity and retirement gates pass.

## Optional private run sync

The guest workspace works without signup, an API URL, or a cloud request. Private sync is a separate opt-in: users sign in with GitHub, choose **Sync saved runs in this project**, and can later select any account project to download snapshots into another browser or delete the cloud copies. The Worker stores project/run metadata in D1 and immutable JSON snapshots in a private R2 bucket. It never recomputes the measurements; stored local results are client-reported and are labeled that way in the UI.

Only saved run snapshots and parent IDs are synchronized. Local notes, tags, drafts, selected baselines, datasets, credentials and transient experiment state are excluded. Sync batches are bounded (25 runs, 12 MiB HTTP body, 2 MiB per run). D1 triggers enforce at most 10 named projects plus the default project, 25 live run records and 10 MiB of live run payload per account. A failed per-run R2 deletion leaves an inaccessible `deleting` record that stays within quota and can be retried. `DELETE /v1/account` locks new sync writes, removes every private R2 object, then deletes the Better Auth user and cascaded metadata; if object cleanup fails, the account remains available only to retry deletion and quota stays occupied until cleanup succeeds. Local browser runs remain untouched. Run IDs are immutable: retries with the same content hash are idempotent; different content under the same ID returns a conflict. All metadata reads and writes use the authenticated user ID in the query. GitHub access/refresh/ID tokens are discarded by Better Auth database hooks because the Worker does not need provider access after sign-in.

## Local setup

1. Install this package with `npm ci`.
2. Apply the local D1 migration with `npx wrangler d1 migrations apply confluence-local --local`.
3. Create ignored `api/.dev.vars` values for `BETTER_AUTH_SECRET` (at least 32 random characters), `GITHUB_CLIENT_ID`, and `GITHUB_CLIENT_SECRET`. Do not commit credentials. Create a GitHub OAuth app whose callback URL is `http://localhost:8787/v1/auth/callback/github`.
4. Set `NEXT_PUBLIC_CLOUD_API_URL=http://localhost:8787` in the ignored frontend `.env.local` file. `ALLOWED_ORIGINS` and `AUTH_BASE_URL` are set in local Wrangler config.
5. Run the Worker with `npm run dev`, then the frontend. Local Wrangler D1/R2 emulation is used; it does not create remote resources.

Preview and production currently use reserved `.example` origins, placeholder D1 IDs, and named bucket bindings. Replace these only after verifying the actual Vercel origins and owner Cloudflare account. Set identity credentials as environment secrets in that account. No D1 database, bucket, secret, production deployment, or paid resource was created by this change. Do not run `npm run deploy` without the owner-approved release and rollback procedure.

## Contracts and security boundary

- Better Auth mounts at `/v1/auth`; GitHub OAuth is the only provider. Sign-in is unavailable unless D1, a 32-character secret, provider credentials, HTTPS/localhost base URL and at least one exact safe origin are configured. Account linking is disabled. Private sync additionally requires the R2 binding and a verified email.
- Cross-origin requests use exact allowlisted origins and credentials. Unsafe auth/workspace methods require an allowed `Origin`; OAuth GET callbacks may carry their validated query parameters. Auth POST bodies are capped at 64 KiB; the API URL is capped at 2,048 characters; workspace JSON is capped at 12 MiB. Workspace snapshots are independently validated by Zod and bounded checks in the Worker.
- Session cookies are secure on HTTPS, scoped to the API host, and use Better Auth defaults for HttpOnly/SameSite. Cloudflare overwrites `CF-Connecting-IP`; only its SHA-256 digest is used by the approximate per-location 120 requests/minute rate limiter. That limiter is not a strict global quota.
- D1 stores indexed, user-scoped metadata and does not hold run payloads. R2 objects are private; no public or signed object URL is returned. Worker fetches verify owner/run/hash metadata and recompute the content hash before returning a run. SQL is parameterized, client ownership fields are ignored, errors use a safe request-ID envelope, and all responses are no-store.
- Account deletion is authorized by the current session and browser Origin; unlike private sync, it remains available to a signed-in user whose provider email is unverified. A D1 account-state lock plus insert triggers blocks racing project/run writes; renewable 30-minute D1 leases bound active sync concurrency to two batches per account, and account cleanup waits for those leases to finish or expire. Cleanup can be retried while the auth row and deletion tombstones remain. User/session/project/run metadata is cascade-deleted only after R2 confirms all object deletes.
- Capabilities report identity and private sync only when their required bindings/configuration are present. This API has no provider calls or cloud scientific jobs. It does not replace or proxy existing FastAPI endpoints.

## Validation and remaining deployment work

P1 verification on 2026-12-06 passed the Worker API suite (42/42), Worker typecheck, and local D1 migration (21 SQL commands). The suite covers request hardening, OAuth Origin requirements, workspace bounds, hash-idempotent sync, ownership, parent relationships, deletion retries, and concurrency leases. Local R2 behavior is covered with test bindings; no Cloudflare account resource was created. Browser OAuth/session cookies, actual cross-device sync, real D1/R2 race behavior, remote origin configuration, and deployment remain unverified. Deleting the Confluence account does not revoke the GitHub OAuth grant; the user must revoke that separately in GitHub settings. Before any release: configure the real origins and account resources; run migration preview, security/ownership tests and browser checks; complete rollback and deletion-retention review; inspect CI; and receive owner release approval.
