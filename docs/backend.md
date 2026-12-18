# Backend — Build & Deployment Reference

> Purpose: describe how the backend is built so deployment options can be
> evaluated against hard requirements. All paths are relative to `backend/`.
> App version: `0.1.0` (`app/main.py:60-65`).

## 1. Stack

| Layer | Technology | Pinned version |
|---|---|---|
| API framework | FastAPI (ASGI) | `0.115.6` |
| Server | uvicorn `[standard]`, **4 workers** | `0.34.0` |
| Validation | Pydantic v2 | `2.10.4` |
| ML | scikit-learn, numpy, scipy, scikit-image, pandas | `1.6.1` / `2.2.1` / `1.15.0` / `0.25.0` / `2.2.3` |
| Cache / shared state | Redis (async client) | `5.2.1` |
| Outbound HTTP (LLM APIs) | httpx (`AsyncClient`, 30s timeout) | `0.28.1` |
| Uploads | `python-multipart` (FastAPI `UploadFile`) | `0.0.20` |
| Config | `python-dotenv` (loads `backend/.env`) | `1.0.1` |
| Runtime | CPython **3.11** slim Docker image | `backend/Dockerfile:1` |

Key point: this is a **native-C-extension workload** (sklearn/scipy/numpy/pandas).
It needs real CPython with compiled wheels — not WASM/Pyodide, not edge isolates.

## 2. Layout

```
backend/
├── app/
│   ├── main.py            # app factory, middleware, lifespan, router wiring
│   ├── cache.py           # Redis grid-result cache (graceful-degrade)
│   ├── presence.py        # visitor heartbeat counters (Redis → memory fallback)
│   ├── pipeline.py        # unified scale → PCA → fit → grid pipeline
│   ├── grid.py            # meshgrid, bounds, contour extraction (scikit-image)
│   ├── routers/           # 12 routers (see §3)
│   ├── algorithms/        # sklearn estimator construction, metrics, explainers
│   ├── datasets/          # registry + loaders + baked-in CSV data (data/*)
│   ├── models/schemas.py  # Pydantic request/response models + input bounds
│   └── middleware/rate_limit.py  # Redis sliding-window limiter (LLM routes)
├── scripts/generate_preview_data.py
├── tests/                 # pytest suite (asyncio_mode=auto)
├── requirements.txt / requirements-dev.txt
├── Dockerfile / .dockerignore
└── .env                   # local only, never commit secrets
```

## 3. API surface (12 routers)

| Router | Prefix | Calls | Notes |
|---|---|---|---|
| `health` | — | `GET /health`, `GET /` | Liveness: `{status, version, uptime}` (`routers/health.py`) |
| `classification` | `/api/classification` | 8× POST/GET: `predict`, `metrics`, `datasets`, `cross-validation`, `coefficients`, `learning-curve`, `sensitivity`, `decision-path` | Core compute |
| `regression` | `/api/regression` | 5×: `predict`, `datasets`, `metrics`, `learning-curve`, `cross-validation` | Core compute |
| `clustering` | `/api/clustering` | 3×: `predict`, `datasets`, `elbow` | Core compute |
| `dim_reduction` | `/api/dim-reduction` | `reduce`, `algorithms` | PCA etc. |
| `datasets` | `/api/datasets` | `upload`, `map-columns`, `custom`, `recommend`, `v2/*` (5 GET/POST) | CSV upload ≤10MB, in-memory sessions (§5) |
| `explain` | `/api/explain` | `prediction`, `metric`, `learning-tip` | |
| `training` | — | `POST /wrong-predictions`, **`WS /ws/training-playground`** | Long-lived socket |
| `streaming` | — | **`WS /ws/stream`, `WS /ws/tree-build`** | ~20 fit→predict frames per session |
| `compare` | `/api/compare` | `hyperparameter-comparison`, `benchmark`, **`WS /race`** | Long-lived socket |
| `tools` | `/api/tools` | `pca-explore`, `generate-code`, `assistant` | `assistant` calls external LLM APIs |
| `presence` | `/api/presence` | `POST /heartbeat`, `GET /live` | Heartbeat counters |

Docs: OpenAPI/Swagger served from the app itself (`/docs`, `/openapi.json`).

## 4. Request lifecycle

1. **CORS** — allow-list from `CORS_ORIGINS` (`main.py:23-34`). Credentials allowed;
   `*` is rejected and falls back to localhost-only.
2. **Global rate limit** — in-process fixed window, 60 req/min per IP, all HTTP
   except `/ws/*` (`main.py:37-84`).
3. **Logging middleware** — method/path/status/duration (`main.py:87-93`).
4. **Handlers offload blocking sklearn to threads** — `asyncio.to_thread(model.fit, …)`
   throughout (e.g. `routers/streaming.py:40`, `routers/tools.py:29`). The event
   loop stays free, but this needs a **real thread pool** (GIL-bound, multi-threaded CPython).
5. **Lifespan startup** — `register_all_datasets()` populates the in-memory
   `DatasetRegistry`; shutdown closes Redis (`main.py:52-57`). **If lifespan
   events never fire, every dataset endpoint breaks** (empty registry).
6. **Error mapping** — `ValueError`/`KeyError` → 422, everything else → 500
   (`main.py:96-111`).

## 5. State & dependencies

| Dependency | Required? | Used for | Without it |
|---|---|---|---|
| Redis (`REDIS_URL`) | **Expected, not fatal** | Grid-result cache 1h TTL (`cache.py:60`); presence counters (`presence.py:49-60`); LLM sliding-window rate limit (`middleware/rate_limit.py:27-64`) | Every layer catches connection errors and falls back: recompute grids, per-process presence/rate-limit. Correct under 1 worker; **drifts with `--workers 4` or multiple instances** |
| Baked-in dataset files (`app/datasets/data/*`: `raw/`, `preprocessed/`, `classification/`, `regression/`, `clustering/`) | Yes | 25 datasets served from disk | Part of the Docker image; any host needs the files deployed with the code |
| Upload sessions | Ephemeral | CSV/TSV/TXT ≤ **10MB**, decoded utf-8→latin-1, held in a process-memory dict with expiry (`routers/datasets.py:143-185`) | **Sticky-session requirement**: a second instance/worker can't see another's upload |
| External LLM APIs (OpenAI/Groq/Anthropic) | Optional | `POST /api/tools/assistant` (30s httpx timeout, `tools.py:319`); rule-based fallback answers when unconfigured | Feature degrades to built-in responses |
| Frontend origin | — | Browser calls; CSP `connect-src` + CORS must list the API origin | — |

Input bounds that size the workload (`models/schemas.py`): `resolution` 1–**200**
(200² = **40,000 grid predictions per run**), `n_samples` 10–**5000**,
`noise` 0–5, CV folds 3–10. Worst case per request ≈ fit on 5k rows + 40k
predictions — seconds of CPU on tree ensembles.

## 6. Configuration (env vars)

| Var | Default | Purpose |
|---|---|---|
| `CORS_ORIGINS` | localhost + `confluence.website` (+ stale `*.vercel.app`, see below) | Browser allow-list |
| `REDIS_URL` | `redis://localhost:6379` | Cache/presence/rate-limit |
| `LOG_LEVEL` | `INFO` | Logging |
| `PORT` | `8000` | Listen port (`Dockerfile:13`) |
| `LLM_PROVIDER` / `LLM_API_KEY` / `LLM_MODEL` | unset / Groq `qwen/qwen3-32b` locally | Assistant backend |
| `RATE_LIMIT_LLM_PER_MINUTE` | `20` | LLM per-user limit |

> Stale values to clean on next deploy: `CORS_ORIGINS` still lists the dead
> `https://confluence-visualization.vercel.app` (`main.py:28`, `.env.example:2`).
> Production backend URL was `https://confluence-backend.fly.dev` (currently dead).

## 7. Current deployment artifacts

- `backend/Dockerfile` — `python:3.11-slim`, pip install, non-root `appuser`,
  `HEALTHCHECK` on `/health`, `uvicorn … --workers 4`.
- `docker-compose.yml` (repo root) — `frontend:3000`, `backend:8000`
  (1GB RAM / 2 CPU limit), `redis:7-alpine` (256MB). Local-dev oriented
  (`NEXT_PUBLIC_API_URL=http://localhost:8000`).
- CI (`.github/workflows/ci.yml`, `backend` job) — pip install + import check only.
- Full deploy guides (Fly.io / Render / Railway / Docker / VPS): `docs/deployment.md`.

## 8. Hard requirements for deployment shopping

Use this as a checklist against any host. All are load-bearing:

1. **Long-lived Python process** — uvicorn with 4 workers; lifespan startup/shutdown
   events must fire (§4.5).
2. **Native CPython 3.11 + compiled wheels** — sklearn/scipy/numpy/pandas/
   scikit-image. No WASM/Pyodide-only, no edge-isolate runtimes.
3. **~1GB RAM / 2 vCPU minimum** (current compose limits); no GPU needed.
4. **Raw WebSockets** — 4 WS endpoints (`/ws/stream`, `/ws/tree-build`,
   `/ws/training-playground`, `/race`) held open for multi-second, multi-frame
   sessions. No HTTP-only or request/response-only platforms.
5. **Long request timeouts** — streaming/training sessions run for many seconds;
   LLM proxy waits up to 30s upstream. Minimum **60s+ idle/request timeout**;
   anything capped at ~10–30s CPU will kill core features.
6. **Threads** — `asyncio.to_thread` for blocking fits; single-threaded runtimes
   serialize all compute.
7. **Redis-compatible store reachable over TCP/TLS** (or accept degraded caching,
   drifting presence counts, per-instance LLM rate limits — §5).
8. **Sticky sessions or shared store for uploads** if running >1 instance (§5).
9. **Outbound HTTPS** to `api.openai.com` / `api.groq.com` / `api.anthropic.com`.
10. **Health endpoint for probes**: `GET /health` → 200 `{"status":"ok",…}`.
11. **`/health` + `/openapi.json` must stay reachable** for probes and the
    frontend's generated API types (`frontend/package.json: generate-types`).

## 9. Fit matrix (based on §8)

| Option | Verdict | Reason |
|---|---|---|
| Docker Compose / VPS | ✅ Native fit | Reference setup; delas with 1–11 by construction |
| Fly.io / Render / Railway | ✅ Native fit | Already documented in `docs/deployment.md`; long timeouts + Redis add-on available |
| Cloudflare Containers | ✅ Fit (paid) | Real OCI container = same image, native sklearn, WS OK; Redis → Upstash; needs `wrangler.jsonc` + forwarding Worker |
| Cloudflare Workers (Python isolates) | ❌ Mismatch | No WS server, no TCP Redis, CPU-time limits vs §8.5, lifespan not delivered, `httpx` unsupported — streaming/cache/presence/compute all degrade |
| Vercel / serverless functions | ❌ Mismatch | Same class of limits as Workers (timeouts, no WS, no lifespan) |

## 10. Verification after any deploy

```bash
curl https://<backend>/health                    # {"status":"ok","version":"0.1.0",...}
curl https://<backend>/openapi.json              # 200, routers from §3 present
# + websocket smoke test on /ws/stream, one POST per family, one CSV upload
```

Test suite: `pytest` in `backend/tests/` (routers, cache, datasets, streaming,
presence, hardening). Production smoke equivalents: `scripts/generate_preview_data.py`.
