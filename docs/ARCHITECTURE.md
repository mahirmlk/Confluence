# Architecture

Deep dive into Confluence's system design, data flow, and component interactions.

## Table of Contents

- [System Overview](#system-overview)
- [Frontend Architecture](#frontend-architecture)
- [Legacy FastAPI Backend](#legacy-fastapi-backend-migration-bridge)
- [Legacy Data Flow](#legacy-fastapi-data-flow-migration-reference)
- [Legacy Type Safety Contract](#legacy-type-safety-contract)
- [Legacy Cache Strategy](#legacy-cache-strategy-redis)
- [Legacy WebSocket Protocol](#legacy-websocket-protocol-migration-reference)
- [Component Hierarchy](#component-hierarchy)
- [State Management](#state-management)

---

## System Overview

Confluence is migrating to the browser-first, local-first target approved in [`UPDATE.md`](../UPDATE.md). The diagram describes the target boundary; it does **not** claim that the target is deployed or that the legacy API has been retired. Current implementation evidence and remaining gates are recorded in [`IMPLEMENTATION_STATUS.md`](update/IMPLEMENTATION_STATUS.md).

```
┌────────────────────────────────────────────────────────────────────┐
│ BROWSER — Next.js / React                                           │
│                                                                      │
│  Interactive labs ── JavaScript / WASM / Web Workers                 │
│                    └─ Pyodide + extracted Python `ml-core`            │
│  Guest workspace ── IndexedDB; versioned runtime assets ── Cache API  │
│  Visualizations ── measured local results; replay stays labeled      │
└───────────────────────────┬──────────────────────────────────────────┘
                            │ Explicit account sync / optional AI only
                            ▼
┌────────────────────────────────────────────────────────────────────┐
│ CLOUDFLARE WORKER — Hono                                             │
│ Auth, bounded metadata/snapshot sync, ownership, budgets and policy  │
│ D1: scoped manifests/metadata         R2: private bounded artifacts  │
│ No native numerical workloads, hosted training, or implicit uploads  │
└────────────────────────────────────────────────────────────────────┘

FastAPI retirement executed (owner-approved): the legacy REST/WebSocket
backend and Redis are deleted; see docs/update/FASTAPI_RETIREMENT_INVENTORY.md
```

### Migration status and service boundaries

| Service | Approved target role | Current state |
|---------|----------------------|---------------|
| Frontend | Browser UI, local scientific computation, visualization and guest workspace | Existing Next.js app is preserved; Pyodide paths and IndexedDB workflows are being migrated and require phase-level browser and numerical evidence. |
| Pyodide worker | Run extracted, bounded Python scientific implementations locally | Worker and versioned `ml-core` assets are in the repository; actual browser parity, offline recovery, and lifecycle gates remain. |
| Hono / Cloudflare Workers | Lightweight auth, explicit workspace sync, metadata, artifact access and optional bounded provider operations | Hono auth and D1/R2 workspace foundation exists in code; migration/emulation, browser auth and production bindings are unverified. |
| FastAPI / Redis | Temporary compatibility and parity reference during migration | **Retired (executed).** HTTP layer deleted after parity mapping; pure `backend/app/algorithms` modules remain as tested reference implementations. See `docs/update/FASTAPI_RETIREMENT_INVENTORY.md`. |
| Hosting / deployment | Browser frontend plus minimal serverless API | No production deployment is claimed by this document. See the status ledger for verified CI and remaining deployment evidence. |

The frontend and Hono API import the public lab catalog from [`packages/module-registry`](../packages/module-registry/index.cjs). Hono exposes it at `/v1/modules`, validates it with the shared API contract and lists it in `/v1/openapi.json`. `experiment-engine.ts` adds catalog-directed `supports`/`estimate`/`execute`/`cancel` dispatch for Pyodide and TensorFlow.js, adopted by Pipeline Engineering, the Logistic Regression lesson and the Neural Network lab. Other labs still use their existing worker adapters and remain migration work.

The `/labs` catalog checks the Pyodide worker canary without loading runtime assets. TensorFlow.js startup remains on demand: selecting **Check startup** starts the same isolated neural training worker, initializes the pinned TensorFlow.js CPU backend, validates a fixed arithmetic canary and terminates that worker. This establishes only worker/runtime initialization, not model training, browser performance or compatibility for other lab features. Opening the catalog alone does not fetch or initialize TensorFlow.js.

## Frontend Architecture

### Technology Choices

| Concern | Technology | Why |
|---------|-----------|-----|
| Routing | Next.js App Router | File-based routing, SSR/CSR split |
| State | Zustand 5 | Minimal boilerplate, no providers |
| Server cache | TanStack Query 5 | Dedup, stale-while-revalidate, retry |
| Styling | Tailwind CSS 4 | Utility-first, no CSS-in-JS overhead |
| Components | Radix UI | Accessible primitives (WAI-ARIA) |
| Animation | Framer Motion | Layout animations, transitions |
| 3D | Three.js + R3F | WebGL scene graph in React |
| HTTP | Axios | Interceptors, cancellation |
| Types | openapi-typescript | Auto-generated from backend OpenAPI |

### Page Structure

```
/ (route)
├── page.tsx                    → Landing page (marketing, features)
├── app/
│   ├── layout.tsx              → Pass-through layout
│   └── page.tsx                → Main visualizer (interactive)
└── algorithms/
    └── page.tsx                → Algorithm encyclopedia (reference)
```

### Rendering Strategy

| Page | Strategy | Reason |
|------|----------|--------|
| Landing (`/`) | Static (SSG) | Marketing content, no dynamic data |
| App (`/app`) | Client (CSR) | Heavy interactivity, Canvas, WebSocket |
| Encyclopedia (`/algorithms`) | Client (CSR) | Filterable, searchable reference |

### Catalog-directed browser compute (P1 migration)

`/labs/ml/classical` is the catalog route for the existing `/app` workspace; `/app` remains a supported compatibility URL. Every local `/app` model preview, held-out evaluation, and diagnostic, including the bounded K-Means Elbow/silhouette analysis, now enters through `PyodideRunCoordinator`, which resolves `classical-ml-workspace` in the shared module catalog, requires explicit `local-only` preference, checks the same-origin worker/WebAssembly startup canary, reports catalog resource bounds without claiming device-specific time or memory, and streams correlated worker events. The worker retains final command-specific request schema, dataset, algorithm, and work-budget validation before loading scientific packages. Elbow local mode is limited to 500 rows and a preflight fit-work budget; its FastAPI endpoint remains for explicit server mode and parity review.

The coordinator maps a browser run handle to an abort signal while `PyodideEngine` maps that signal to the existing worker request ID. This preserves cancellation for the transitional numeric worker callers and supports run-scoped cancellation in the common engine API. `/app` server-backed requests remain on the explicit API path; no local engine fallback sends data to the server. Other labs still migrate from their direct typed or dedicated-worker callers, so this section describes active `/app` coverage rather than a completed universal router.

The two fixed agent routes use `SandboxAgentEngine` through `SandboxRunCoordinator`. Their workers already emit the shared correlated lifecycle event schema, so the adapter preserves those events and the lab-specific result validators while enforcing each module's exact request shape. Cancellation terminates the dedicated worker; the route readiness check requires Worker support, and arbitrary code execution remains unsupported.

The analytic diffusion route uses `JavaScriptEngine` through `JavaScriptRunCoordinator`. Its adapter and worker both enforce the fixed steps, beta schedule, sample count, and seed schema before invoking the existing Gaussian-mixture simulation. It reuses the same event validator and cancels by terminating the dedicated worker; no trained-model or device-performance claim is added.

The vector-similarity lesson now uses the same catalog-selected JavaScript engine and a bounded local worker. The worker calls the existing `vector-core.mjs` implementation, so dot product, cosine, angle, distance, projection, and rejection formulas remain single-sourced. The caller checks returned values against the exact current inputs and hand-derived identities before visualization; zero-vector cosine and projection stay explicitly undefined. Slider updates are briefly debounced and stale worker runs are canceled. The live view identifies its JavaScript worker source, run ID and completion timestamp and reports catalog bounds without presenting device time or memory estimates as measurements. The SVG remains driven by the validated numerical result and the user-entered coordinates.

The forecasting lab routes its seeded fixed-origin baseline and seasonal-residual anomaly commands through the catalog-selected JavaScript worker. The worker reuses the existing baseline/detector core and repeats its configuration, series and work-size checks. The caller validates the returned split, training-only fits, predictions, held-out metrics, injected index, training residual median/MAD, score values and detection counts before display. Positive infinity from a zero-MAD anomaly score crosses the JSON worker boundary as an explicit `positive-infinity` sentinel and is restored only after checking the zero-scale condition; the shared protocol continues to reject non-finite numbers. Forecast and anomaly runs report source, run ID, completion time and the catalog budget, and support cancellation.

### Component Architecture

```
app/page.tsx (Main Visualizer)
├── AlgorithmPanel              → Algorithm selection + hyperparameter sliders
├── UploadPanel                 → CSV upload + column mapping
├── InlineDataEditor            → Paste data directly
├── RecommendPanel              → Algorithm recommendations
├── ErrorBoundary               → Canvas error recovery
│
├── [Classification Mode]
│   └── HeatmapCanvas           → Canvas2D decision boundary
├── [Regression Mode]
│   └── HeatmapCanvas           → Canvas2D prediction surface
├── [Clustering Mode]
│   └── ClusteringCanvas        → Canvas2D cluster labels
├── [Dim-Reduction Mode]
│   └── DimReductionCanvas      → Canvas2D embedding scatter
│
├── MetricsDashboard            → Classification metrics
├── RegressionMetricsDashboard  → Regression metrics
├── ClusteringMetricsDashboard  → Clustering metrics
├── ConfusionMatrix             → Confusion matrix heatmap
├── ROCCurve                    → ROC/AUC plot
├── CrossValidationView         → Per-fold boundaries
├── CoefficientInspector        → Model coefficients
├── LearningCurvePlot           → Train vs. validation
├── DecisionPathView            → Tree decision path
│
├── ComparisonMode              → Side-by-side 2-4 algorithms
├── StreamingViz                → WebSocket training animation
├── TaxonomyExplorer            → Boundary type filter
├── Scene3D                     → Three.js 3D mode
└── UrlState                    → URL state sync, share, export, theme
```

---

## Portable Run Artifact Envelope (P1 migration slice)

`frontend/src/lib/compute/run-artifact-envelope.ts` defines a versioned JSON wrapper for portable experiment outputs. It records the run and module IDs, execution mode, engine ID, validated runtime provenance, canonical creation timestamp, the config field in the payload, and SHA-256 hashes for both the exact config object and full payload. The envelope keeps each lab's existing payload as-is; it does not reinterpret metrics or convert a deterministic simulation into a live model run.

Current adapters: guest classical-ML JSON export/import and the analytic diffusion JSON export. The guest importer accepts both the new envelope and legacy flat run snapshots, verifies checksums and metadata for envelopes, and then applies the existing strict run validator before local persistence. Exports remain local and explicit. A bounded payload budget leaves room under the file import limit.

The neural lab can also export its completed live TensorFlow.js run in this envelope. The JSON includes the exact configuration captured at completion, the selected measured checkpoint, generated XOR sample IDs/coordinates/labels/splits, scalar training trace, runtime provenance and checksums. It omits repeated per-epoch decision grids to keep artifacts bounded. This is a portable export only: the neural artifact is not yet accepted by the guest workspace importer or cloud sync, and export does not claim replay or persistence.

`frontend/src/lib/compute/worker-contract.ts` parses the same correlated run event shape from Pyodide, JavaScript and TensorFlow.js workers. The neural worker reports queued, started, dataset/epoch checkpoints, cancellation acknowledgement, result or error events; its caller validates source, attempt identity, monotone sequence, lifecycle transition, bounded payload and pinned runtime provenance before committing a result. Epoch decision grids use transferred `Float32Array` payloads and remain measured checkpoints. Diffusion and agent workers use the same dedicated-worker binding while retaining their result-specific validation. Neural cancellation remains cooperative at its existing epoch/batch boundary; the shared event stream does not change that compute boundary.

This is a migration foundation, not a universal run store: event adapters for other engines/labs, broader artifact adapters, cloud sync unification, and browser round-trip/accessibility evidence remain open in [`IMPLEMENTATION_STATUS.md`](update/IMPLEMENTATION_STATUS.md).

---

## Legacy FastAPI Backend (Retired)

> **Retired.** The FastAPI HTTP layer described below was deleted in the
> owner-approved retirement change (see
> `docs/update/FASTAPI_RETIREMENT_INVENTORY.md`). This section is retained
> as a historical migration record only. Scientific computation lives in
> browser engines and reusable `packages/ml-core`; bounded cloud operations
> belong in Hono on Cloudflare Workers. Pure algorithm modules under
> `backend/app/algorithms/` remain as tested reference implementations.

This section inventories the retained FastAPI implementation. It is not the approved target for new production responsibilities: scientific computation is moving into browser engines and reusable `packages/ml-core`; bounded cloud operations belong in Hono on Cloudflare Workers. Keep this code available until the parity and retirement gates in `UPDATE.md` are satisfied.

### Technology Choices

| Concern | Technology | Why |
|---------|-----------|-----|
| Framework | FastAPI | Async, auto OpenAPI, Pydantic integration |
| ML | scikit-learn 1.6 | Industry standard, consistent API |
| Numerics | numpy 2.2 | Array operations, meshgrid |
| Contours | scikit-image 0.25 | `find_contours` for boundary extraction |
| Validation | Pydantic 2.10 | Runtime type checking, schema generation |
| Cache | Redis 7 (optional) | Async, TTL-based caching |
| Server | uvicorn | ASGI with WebSocket support |

### Module Structure

```
backend/app/
├── main.py                     → App factory, middleware, exception handlers
├── cache.py                    → Redis connection pool, get/set/stats
├── grid.py                     → Meshgrid generation, contour extraction
│
├── algorithms/
│   ├── classification.py       → 15 algorithm wrappers (dict of lambdas)
│   ├── regression.py           → 13 algorithm wrappers
│   ├── clustering.py           → 5 algorithm wrappers + KNN grid prediction
│   ├── dim_reduction.py        → 5 algorithm wrappers (PCA, t-SNE, UMAP, etc.)
│   ├── datasets.py             → 12 dataset generators
│   └── metrics.py              → Classification, regression, CV, learning curves
│
├── models/
│   └── schemas.py              → 25 Pydantic request/response models
│
└── routers/
    ├── classification.py       → 8 endpoints
    ├── regression.py           → 5 endpoints
    ├── clustering.py           → 3 endpoints
    ├── dim_reduction.py        → 2 endpoints
    ├── datasets.py             → 4 endpoints (upload, map, custom, recommend)
    ├── health.py               → 1 endpoint
    └── streaming.py            → 1 WebSocket endpoint + 4 stream functions
```

### Async Execution Model

All CPU-bound ML operations run in thread pool to avoid blocking the event loop:

```python
# Correct pattern (used throughout)
result = await asyncio.to_thread(fit_and_predict_grid, ...)

# Wrong pattern (blocks event loop)
result = fit_and_predict_grid(...)
```

### Algorithm Registry Pattern

Each algorithm family uses a dictionary mapping names to factory functions:

```python
CLASSIFICATION_ALGORITHMS = {
    "logistic-regression": lambda params: LogisticRegression(
        C=params.get("C", 1.0), max_iter=1000, random_state=42
    ),
    "knn": lambda params: KNeighborsClassifier(
        n_neighbors=int(params.get("n_neighbors", 5))
    ),
    # ... 13 more
}
```

This pattern:
- Keeps algorithm configuration in one place
- Makes it easy to add new algorithms
- Allows hyperparameter injection from the frontend

---

## Legacy FastAPI Data Flow (Migration Reference)

The flows below describe existing compatibility paths. They are not permission to route new local experiments through the server or to remove these paths before parity evidence exists.

### Classification Prediction

```
1. User selects: algorithm="random-forest", dataset="moons", n_estimators=100

2. Frontend (Zustand) → builds PredictionRequest
   → TanStack Query checks cache (dedup)
   → POST /api/classification/predict

3. Backend:
   a. make_cache_key(algorithm, params, dataset, resolution)
   b. get_cached_grid(key) → Redis lookup
   c. If cache miss:
      - generate_dataset("moons", n_samples=300, noise=0.5)
      - compute_grid_bounds(X) → (x_min, x_max, y_min, y_max)
      - generate_meshgrid(bounds, resolution=100) → xx, yy (100×100)
      - fit_and_predict_grid("random-forest", params, X, y, xx, yy)
        → model.fit(X_train, y_train)
        → model.predict_proba(meshgrid) → prob_grid (100×100)
      - set_cached_grid(key, prob_grid, ttl=3600)
   d. extract_contours(prob_grid, threshold=0.5) → contour polylines

4. Response: { grid, contour_lines, points, algorithm, cache_hit, grid_bounds }

5. Frontend:
   - Canvas2D: render grid as ImageData (probability → color mapping)
   - SVG overlay: draw contour polylines
   - Framer Motion: cross-fade from previous grid
```

### WebSocket Training Animation

```
1. User clicks "Stream" on gradient-boosting

2. Frontend opens WS → ws://localhost:8000/ws/stream
   Sends: { algorithm, hyperparameters, dataset_name, resolution }

3. Backend (streaming.py):
   a. Validate + clamp input bounds
   b. Call stream_boosting_frames(ws, algorithm, params, dataset, resolution)
   c. For n_estimators in range(1, 50, step=2):
      - model.set_params(n_estimators=n_trees)
      - asyncio.to_thread(model.fit, X, y)
      - asyncio.to_thread(model.predict_proba, grid_points)
      - ws.send_json({ type: "frame", step, total_steps, grid })
      - asyncio.sleep(0.1)
   d. ws.send_json({ type: "done" })

4. Frontend:
   - Buffer incoming frames
   - Scrubber component controls which frame to render
   - Canvas2D renders the selected frame's grid
```

---

## Legacy Type Safety Contract

The OpenAPI generation below currently documents the retained FastAPI contract. Hono has its own validated schemas and OpenAPI document; a unified generated contract remains migration work.

The frontend and backend share a type contract via OpenAPI:

```
FastAPI (Python)
    │
    │ Auto-generated OpenAPI schema
    ▼
openapi-typescript (CLI)
    │
    │ Generates TypeScript interfaces
    ▼
frontend/src/lib/api/types.ts
    │
    │ Imported by API client
    ▼
frontend/src/lib/api/client.ts
```

**Enforcement:**
- `npm run generate-types` regenerates types from the running backend
- TypeScript compiler catches any drift at build time
- CI runs `npm run typecheck` on every push

**Never hand-edit `types.ts`** — always regenerate from OpenAPI.

---

## Legacy Cache Strategy (Redis)

This Redis cache is part of the retained FastAPI path. The target uses bounded in-memory/session caches for deterministic local results and the browser Cache API only for versioned runtime assets; cloud metadata/artifact storage is separate and opt-in.

### Cache Key

```python
payload = json.dumps({
    "algorithm": algorithm,
    "params": sorted(params.items()),
    "dataset": dataset,
    "resolution": resolution,
}, sort_keys=True)
key = f"grid:{sha256(payload)[:16]}"
```

### Cache Behavior

| Scenario | Behavior |
|----------|----------|
| Cache hit, same resolution | Return cached grid directly |
| Cache hit, different resolution | Cache miss (resolution in key) |
| Cache miss | Compute, cache, return |
| Redis unavailable | Graceful degradation (compute without caching) |
| Redis write failure | Log warning, return computed result |

### TTL

Default: 1 hour. Configurable per call.

### What's Cached

- Prediction grids (classification, regression, clustering)
- NOT cached: metrics, cross-validation, learning curves (variance-dependent)

---

## Shared Local Worker Event Contract

The current shared event parser accepts only fields declared by each event variant and only declared Pyodide, JavaScript, TensorFlow.js, and replay provenance fields. A replay result is emitted only after an exact request cache hit; it retains the originating run ID/runtime provenance and is labeled `ReplayEngine`, so callers can distinguish a cached output from fresh computation. The shared run artifact validator applies closed provenance shapes to imported records. `dedicated-worker-events.ts` binds one dedicated Worker to one run attempt and centrally validates source, run/attempt/request identity, exact sequence, legal transitions, message-clone failure, and terminal cleanup. Pyodide ML uses its serialized shared-worker client; Pipeline Engineering and Logistic Regression route through the Pyodide engine, and Neural Network routes through the TensorFlow.js engine after its CPU startup canary. The deterministic diffusion worker, fixed local agent workflow, and four-case Agent Evaluation worker use the dedicated-worker binding. Agent runs do not claim a seed because their fixed workflows have no random operation; cancellation terminates the dedicated worker without claiming an acknowledgment. This contract is adopted incrementally; it does not yet cover every lab engine, and legacy WebSocket routes remain available until equivalent local behavior is verified.

## Legacy WebSocket Protocol (Migration Reference)

This is the existing FastAPI stream protocol. Browser worker events replace scientific WebSockets only after equivalent local event, cancellation, replay and failure behavior is verified; retain the endpoint during migration.

### Connection Lifecycle

```
Client                          Server
  │                               │
  │──── WS Connect ──────────────→│
  │←─── 101 Switching Protocols ──│
  │                               │
  │──── { algorithm, params } ───→│
  │                               │
  │←─── { type: "frame", ... } ───│  (repeated)
  │←─── { type: "frame", ... } ───│
  │←─── { type: "frame", ... } ───│
  │                               │
  │←─── { type: "done" } ─────────│
  │                               │
  │──── Close ───────────────────→│
```

### Error Handling

- Invalid message format → `{ type: "error", message: "Invalid message format" }`
- Unknown algorithm → `{ type: "error", message: "Streaming not available for ..." }`
- Computation error → `{ type: "error", message: "An error occurred during computation" }`
- Client disconnect → `WebSocketDisconnect` caught, connection cleaned up

### DoS Protection

All user-controlled parameters are clamped:

```python
resolution = min(int(data.get("resolution", 100)), 200)
params["n_estimators"] = min(int(params.get("n_estimators", 50)), 200)
params["max_depth"] = min(int(params.get("max_depth", 10)), 20)
```

---

## Component Hierarchy

### Canvas Rendering Pipeline

```
Canvas Component (HeatmapCanvas / ClusteringCanvas / DimReductionCanvas)
├── useEffect: draw grid as ImageData
│   ├── For each pixel: map probability → RGBA color
│   └── ctx.putImageData(imageData)
├── SVG Overlay: draw contour polylines
│   └── <polyline points="..." />
└── InteractiveCanvas: pan/zoom controls
    ├── Mouse wheel → zoom
    ├── Mouse drag → pan
    └── Touch → pinch-to-zoom
```

### Color Mapping

**Classification (binary):**
```
probability 0.0 → blue (#3b82f6)
probability 0.5 → white (#ffffff)
probability 1.0 → red (#ef4444)
```

**Regression:**
```
prediction min → blue (#3b82f6)
prediction mid → white (#ffffff)
prediction max → red (#ef4444)
```

**Clustering:**
```
cluster 0 → color[0]
cluster 1 → color[1]
...
noise (-1) → gray (#9ca3af)
```

---

## State Management

### Zustand Store

```typescript
interface AppState {
  // Selection
  family: AlgorithmFamily;          // "classification" | "regression" | ...
  algorithm: string;                // "random-forest"
  hyperparameters: Record<string, number>;  // { n_estimators: 100 }
  datasetName: string;              // "moons"

  // Parameters
  resolution: number;               // 1-200, default 100
  noise: number;                    // 0-5, default 0.5
  nSamples: number;                 // 10-5000, default 300

  // Custom data
  uploadedDatasetId: string | null;
  customDatasetId: string | null;

  // Actions
  setFamily, setAlgorithm, setHyperparameters, ...
}
```

### TanStack Query

Used for all API calls with automatic:
- **Deduplication**: identical requests share the in-flight promise
- **Caching**: responses cached with configurable stale time
- **Retry**: automatic retry on failure
- **Refetch**: stale-while-revalidate pattern

### URL State

The `UrlState` component syncs selected state to URL query parameters:
- `?family=classification&algorithm=random-forest&dataset=moons`
- Enables shareable links
- Enables browser back/forward navigation
