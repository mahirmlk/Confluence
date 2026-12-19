# FastAPI retirement inventory (UPDATE.md §8.2 step 8)

Status: **inventoried; execution deferred.** Owner deferred retirement
on 2026-12-18. This document records the exact remaining ties so the
retirement can be executed in one reviewable change when approved.
No production code was removed by this inventory.

## Current ties (verified 2026-12-19 on `codex/fix-neural-hydration`)

### Backend (`backend/`)
- `backend/app/main.py` assembles 12 routers (`classification`,
  `clustering`, `compare`, `datasets`, `dim_reduction`, `evaluation`,
  `explain`, `health`, `presence`, `regression`, `streaming`, `tools`,
  `training`) exposing **44 endpoints**, plus app-level limits and the
  per-IP rate-limit store.
- `backend/app/algorithms/`, `datasets/`, `models/`, `middleware/`
  mirror logic that also lives in `packages/ml-core` (the shared core
  the Pyodide worker actually ships) — the FastAPI copies are the
  legacy server-side implementations.
- `backend/tests/conftest.py` imports `app.main` and provides a
  `TestClient` fixture; ~111 test client call sites depend on it.
  Pure-logic kernel suites (e.g. `test_ml_core_*`) import
  `confluence_ml` from `packages/ml-core` and do **not** need the app.

### Frontend ties (this tree)
- Runtime callers of FastAPI: **none found.** Labs compute locally via
  Pyodide/JS workers; cloud features call the Hono `api/`.
- Remaining references are non-runtime:
  - `frontend/next.config.ts`: `NEXT_PUBLIC_API_URL` (default
    `http://localhost:8000`) feeds only the CSP `connect-src`
    allowance (`apiBase`/`wsBase`). No rewrites exist.
  - `frontend/package.json`: `generate-types` regenerates
    `src/lib/api/types.ts` from the FastAPI OpenAPI document.
  - `frontend/src/lib/api/types.ts` (generated) and `cloud-types.ts`:
    consumed as **types only** by `packages/api-core` — no runtime
    client in `frontend/src` imports them for calls.
  - Docs: `docs/API.md`, `docs/ARCHITECTURE.md`, `docs/deployment.md`,
    `docker-compose.yml` still describe the legacy stack.

## Parity mapping (legacy → current)

| FastAPI capability | Current equivalent |
| --- | --- |
| Classification/clustering/regression training & prediction | Pyodide `ml-core.worker.js` ops (same algorithms via `confluence_ml`) |
| Streaming training progress | Worker progress events (`runCataloguedLocal` / coordinators) |
| Explainability/diagnostics routes | Worker ops (permutation, PDP, SHAP, calibration, fairness, robustness, …) |
| Dataset registry/profiling | `packages/datasets-core` + `/datasets` local profiling |
| Presence/tools misc routes | No frontend caller; Hono `api/` covers auth/capabilities/workspace |
| Health check | Vercel/CI health via page load + journeys harness |

## Execution checklist (when approved)

1. Frontend: drop `apiBase`/`wsBase` from CSP `connect-src`; delete
   `generate-types` script; remove `frontend/src/lib/api/` generated
   types and rewire `packages/api-core` to Hono-generated types.
2. Backend: delete `backend/app/` (keep `backend/tests/` pure-logic
   suites; delete or port HTTP-client tests), `backend/Dockerfile`,
   and the `docker-compose` backend service. Update the CI `backend`
   job to run the remaining pytest suites from `backend/` (they import
   `confluence_ml` via the editable/src path already used locally).
3. Docs: rewrite the legacy sections of `docs/API.md`,
   `docs/ARCHITECTURE.md`, `docs/deployment.md`; keep a short
   "retired 2026" note linking here.
4. Gates: full `test:all`, backend pytest, api tests, CI journeys
   (network-trace review: no `:8000` calls), production deploy check.
5. Rollback: revert the retirement commit (single change); backend is
   not deployed to production today, so rollback is code-only.

## Why not executed in this change

Owner explicitly deferred retirement on 2026-12-18, and §8.2 requires
the parity + browser/offline evidence to be attached to the deleting
change. The journeys CI evidence now exists; the remaining step is the
owner's retirement approval plus the checklist above as its own change.
