# ADR-001: Browser-first scientific computation with a lightweight edge API

- **Status:** Accepted by product owner in `UPDATE.md` §8; migration partially implemented and unverified.
- **Date:** 2026-11-27
- **Requirements:** ARCH-01–05, MIG-01, COMPUTE-01, CORE-01–03, SEC-01, COST-01.

## Context

The current repository computes classical ML in FastAPI using NumPy, SciPy, scikit-learn and scikit-image. Its UI routes call an API over HTTP and WebSockets. Docker Compose includes a Next.js server, FastAPI and Redis. The approved product specification directs ordinary scientific work to the browser, preserves native Python for reuse/reference/offline work, and permits a small Cloudflare Workers/Hono API only for application operations such as explicit sync, authorization, artifact handling and optional provider calls.

The repository has no Pyodide worker, shared typed compute protocol, local immutable run store, Hono app or D1/R2 schema yet. Runtime and package compatibility must be demonstrated before moving any production feature. Current HTTP adapters, contracts, frontend flows and data files are not disposable scaffolding.

## Decision

1. Keep the current Next.js frontend and package manager during incremental migration. Add browser compute behind an adapter/feature gate; do not begin with a wholesale monorepo move.
2. Extract real pure functions from `backend/app` into a standalone Python scientific package first. Keep FastAPI as a temporary compatibility adapter calling that same package while native fixtures and callers remain under test.
3. Validate the extracted wheel against native Python and the selected Pyodide runtime. Introduce a dedicated worker, typed/versioned command and result protocol, explicit input arrays, progress events, cancellation, memory caps and parity tolerances. Do not execute user-supplied Python.
4. Move classical ML feature by feature to local execution while retaining route URLs and export behavior. Do not retire FastAPI, Redis or WebSockets until all specified parity, browser and rollback gates pass; production service retirement/decommissioning requires separate owner approval.
5. Later, add Hono on Cloudflare Workers for bounded application operations only. D1/R2, auth, provider calls and sync are separate opt-in capabilities with server-side validation, authorization, quotas, consent and cost controls. They do no hosted scientific training.
6. Preserve existing useful capabilities and use truthful live-local / deterministic simulation / recorded replay / concept illustration provenance for all future modules.
7. Keep the guest core account-free and local-first. Do not add paid compute, GPU infrastructure, managed vector databases, Redis replacement services, payment, analytics on private content or unapproved hosting costs.
8. Keep private cloud sync opt-in and additive to the guest workspace. Authenticate with verified GitHub identity; store indexed owner-scoped metadata in D1 and immutable, hash-checked snapshots in private R2. Sync only snapshots the user selects, keep a local ID-only outbox for explicit retry, enforce account quotas, reject same-ID/different-content updates, and never claim the Worker recomputed client measurements.

## Consequences

### Positive

- A local-first experience can work without a hosted science server or account and avoids per-run cloud compute costs.
- Reusing the actual scikit-learn implementations lowers semantic drift and keeps native test/notebook value.
- The edge API is limited to work that needs trust, identity, persistence or an explicit external provider.
- Gradual routing allows the existing app and URLs to stay usable while parity is proved.

### Costs and constraints

- Pyodide package availability, wheel size, initialization, worker behavior, cancellation and browser parity remain unverified; optional dependencies such as UMAP/scikit-image require their own compatibility decisions.
- Client hardware, browser storage and tab lifetime vary. Device limits, truthful fallbacks, clear progress, cache scope and reproducibility metadata are required.
- Existing uploaded-data, custom data, comparison, training playback, 3D/PCA and export paths need migration-specific tests before server code can be removed.
- Account, D1/R2 and hosted AI introduce additional privacy, abuse, budget, migration and deletion obligations; they are not prerequisites for guest local experiments.
- A P1 implementation slice now contains Better Auth/GitHub wiring, a D1 migration and R2 owner-scoped sync endpoints. Account deletion locks new writes, tracks bounded in-flight syncs with renewable leases and retains auth metadata until every private R2 object is removed, allowing cleanup retries. The slice remains unverified and undeployed; reserved origins/IDs, OAuth credentials, account-deletion failure recovery and browser cross-device evidence remain release gates.

## Rejected alternatives

- **Rewrite all algorithms in TypeScript:** rejected because it discards working sklearn behavior and creates avoidable numerical divergence.
- **Move FastAPI to another native/GPU host:** rejected by approved architecture and recurring-cost objectives.
- **Train in Workers/Vercel functions:** rejected because those are not native scientific runtimes and should not host long-running training jobs.
- **Remove FastAPI before parity:** rejected because it destroys fallback, existing route compatibility and scientific comparison evidence.
- **Ship only simulated results for legacy ML:** rejected; simulations/replays may supplement but cannot silently replace a working live estimator.

## Validation required before implementation gates

- Inventory function symbols, dependencies, callers and licenses for all 38 algorithms and all 25 registered datasets.
- Freeze deterministic native request/result fixtures with actual arrays, classes, coordinates, metrics and provenance.
- Verify standalone wheel install on pinned Python 3.11 and selected Pyodide, then compare browser and native outputs within documented algorithm-specific tolerances.
- Benchmark bundle/download size, cold/warm initialization, run p50/p95, memory, cancellation and browser support.
- Retain route/API regression and user journeys; only propose retirement after parity and rollback evidence.\n
