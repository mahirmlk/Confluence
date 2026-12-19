# FastAPI retirement inventory (UPDATE.md §8.2 step 8)

Status: **executed.** Owner deferred retirement on 2026-12-18, then
approved execution; the retirement change deletes the FastAPI HTTP
layer in one reviewable commit series on `codex/fix-neural-hydration`.
This document records the ties that existed, the parity mapping, and
what the executing change removed. Rollback is a revert of the
retirement commit (the backend was never deployed to production).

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

## Execution record (executed)

1. Frontend: dropped `apiBase`/`wsBase` from CSP `connect-src`; deleted
   the `generate-types` script and `frontend/src/lib/api/types.ts`;
   `packages/api-core` now defines its contract types locally (the
   former generated shapes, hand-owned). All runtime legacy callers were
   rewired local-only or removed: `/app` workspace run/explain/elbow and
   custom-points/inline/upload server actions, `RecommendPanel` server
   fallback, `AlgorithmRace` / `TreeBuilder` / `TrainingPlayground` /
   `StreamingViz` WebSocket paths, and the `@confluence/app-core/config`
   backend-URL module (deleted with its export).
2. Backend: deleted `backend/app/main.py`, `backend/app/routers/`,
   `backend/app/middleware/`, `backend/app/models/`, and
   `backend/Dockerfile`. Pure modules (`algorithms/`, `datasets.py`,
   `cache.py`, `grid.py`, `pipeline.py`, `presence.py`) remain because
   the retained pytest suites import them. Pure-HTTP test files were
   deleted; mixed files keep only their pure-logic tests; `conftest.py`
   no longer builds a `TestClient`. The CI `backend` job is unchanged
   (it already ran plain `pytest` from `backend/`).
3. Compose/docs: `docker-compose.yml` now runs only the frontend
   service (backend + redis services and `NEXT_PUBLIC_API_URL` removed).
   Retired banners added to `docs/API.md`, `docs/ARCHITECTURE.md`, and
   `docs/deployment.md`; bodies kept as historical record.
4. Gates: frontend typecheck/lint, backend pytest, `api/` typecheck +
   tests, focused frontend contracts, secret scan, CI journeys on the
   pushed branch and on `main`, production deploy check.
5. Rollback: revert the retirement commit; backend was not deployed to
   production, so rollback is code-only.
