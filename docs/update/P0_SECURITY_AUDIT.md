# P0 security audit evidence

**Scope:** Static review of `UPDATE.md` §§9–11 and the current Hono API, legacy FastAPI routes, upload handling, environment example, and CI workflow. This review does not establish deployed configuration or production exposure.

## Change made

The two legacy in-process rate-limit maps retained one key per identity indefinitely when an identity did not return. The normal FastAPI middleware map in `backend/app/main.py` is touched by every request; the separate `backend/app/middleware/rate_limit.py` map is used when Redis is unavailable for the optional assistant path. A stream of distinct source identities could grow either map for the lifetime of a worker process.

Both maps now use a bounded 4,096-entry LRU. Existing timestamps are still pruned against the configured window on access, denied hits do not add timestamps, and least-recently-used identities are evicted before adding a new key at capacity. Focused tests exercise the cap, eviction order, and expiry behavior.

Evidence:

- `backend/app/main.py`: `_RATE_LIMIT_STORE_MAX_KEYS` and `_check_rate_limit`.
- `backend/app/middleware/rate_limit.py`: `_MEMORY_STORE_MAX_USERS` and `_check_memory_rate_limit`.
- `backend/tests/test_rate_limit_bounds.py`: cap/eviction and window-expiry tests.
- Command: `$env:PYTHONPATH='../packages/ml-core/src'; python -m pytest tests/test_rate_limit_bounds.py -q` from `backend/` — **3 passed**.
- Focused regression command: `$env:PYTHONPATH='../packages/ml-core/src'; python -m pytest tests/test_rate_limit_bounds.py tests/test_hardening.py -q` from `backend/` — **10 passed**.
- Full backend suite: `$env:PYTHONPATH='../packages/ml-core/src'; python -m pytest -q` from `backend/` — **102 passed, 1 skipped** on the available Python 3.13 runner; one Windows `joblib/loky` physical-core probe warning.

The limit remains best-effort and process-local. It is not a strict user quota or a replacement for the configured Cloudflare limiter; reaching the cap necessarily evicts an old identity, so it should not be represented as abuse-proof global enforcement.

## Remaining security gates

1. **Legacy dataset ownership:** `backend/app/routers/datasets.py` stores uploaded CSVs and derived datasets in a process-global in-memory map. Endpoints accept random UUID `session_id` / `dataset_id` values without authenticated owner checks. The UUID acts as a bearer capability, not tenant authorization. Before private persistent storage or account features, bind records to an authenticated owner and add cross-owner access tests; until then retain explicit anonymous/ephemeral semantics and avoid treating the ID as an account boundary.
2. **Upload ingress boundary:** the upload route reads at most 10 MiB from the file stream, but this code review did not verify an upstream total multipart request-body limit at the ASGI proxy/server layer. Test oversized multipart overhead and malformed multipart requests through the actual deployment ingress before exposing legacy uploads broadly.
3. **Production configuration:** Hono's `api/wrangler.jsonc` uses reserved `.example` origins and placeholder rate-limit namespace IDs per `api/README.md`. Do not deploy until the owner verifies exact Vercel origins and Cloudflare bindings. The Worker has no identity, persistence, or write routes; no D1/R2 auth boundary can be inferred from its read-only health/capabilities endpoints.
4. **Supply-chain and CI:** `.github/workflows/ci.yml` now uses four verified full action SHAs, grants only `contents: read`, and runs for every branch push (`60afb2b`). The workflow still does not run a dependency advisory scan or a secret scan, and GitHub Actions has not been run for this local-only update. The latest package registry audit was unavailable due DNS failure; refresh advisory evidence and add approved CI scanning before release.
5. **Production evidence:** no deployment, tenant/IDOR test, deployed CORS/CSP check, or ingress-limit test was performed as part of this static review. No conclusion about production exposure or live bindings is made.

## Files inspected

- `backend/app/main.py`
- `backend/app/middleware/rate_limit.py`
- `backend/app/routers/datasets.py`
- `backend/tests/test_datasets_upload.py`
- `api/src/index.ts`, `api/src/contracts.ts`, `api/README.md`
- `.github/workflows/ci.yml`
- `.env.example`
- `UPDATE.md` §§9–11
