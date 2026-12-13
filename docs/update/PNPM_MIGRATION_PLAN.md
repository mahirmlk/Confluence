# pnpm-workspace migration plan (§8.2 completion)

Status: **plan + parity baseline only** (2026-12-13). No package structure changes in this slice.
Execution phases below each need their own PR; Phase 2+ should start only on owner go-ahead.

## 1. Current architecture (evidence, 2026-12-13)

- 29 package directories under `packages/`; 28 JS packages carry a proper
  `package.json` (`@confluence/<name>`, `private: true`, named `exports` maps,
  `engines.node >=20`) — they are already workspace-shaped.
- `ml-core` is the exception: a Python package built into a Pyodide wheel
  (`packages/ml-core/pyproject.toml`); it is not a JS workspace member candidate
  and stays out of the pnpm migration (wheel pins are content-hashed, CI-verified).
- 28 sync scripts (`packages/*/scripts/sync-*.cjs`) copy package `src/` files
  into frontend copies (`frontend/src/lib/<target>/…`), LF-normalizing EOLs.
  Two mechanism variants exist:
  - directory-derived (e.g. math-core: every file in `src/` syncs), and
  - explicit `FILES` lists (e.g. transformer-core, compute-core's 21 files).
- compute-core additionally applies `SPECIFIER_REWRITES` on copy (package-relative
  specifiers ↔ frontend-relative, extensionless↔explicit `.ts`), which parity
  tests normalize in both directions. This is the hardest package to migrate.
- Frontend consumes only the copies via the `@/*` tsconfig alias
  (`frontend/package.json` has **zero** `@confluence/*` dependencies today).
- Syncs run on every entry point: 27 lifecycle hooks
  (`predev`/`prebuild`/`prestart` in `frontend/package.json`) invoke all sync
  scripts plus the module-registry validator sync.
- Generated artifacts that are **not** package sources:
  - `frontend/public/workers/classical-ml-workspace-validator.js` + the
    `VALIDATOR_CACHE_VERSION` hash patched into `runtime-cache-sw.js`
    (module-registry codegen step — stays a build step under pnpm).
  - `frontend/src/lib/api/types.ts` / `cloud-types.ts` (generated OpenAPI types;
    generators write in place — frontend artifacts by design, per §8.2 decisions).
  - `frontend/public/ml-core/v<ver>/…` wheel files + `COMPUTE_WORKER_SHA256` pin
    (Python pipeline; unaffected).
- `next.config.ts` already resolves the repo root (`projectRoot`) for Turbopack
  and output tracing with a comment anticipating workspace packages — migration
  friction there should be low, but `transpilePackages` is not yet set.

### Parity baseline (this slice, reproducible)

Ran the full sync suite (`npm --prefix frontend run prebuild`, which executes
every package sync plus the validator sync), then measured drift:

- `git diff --numstat -- frontend/src/lib frontend/public/workers` → **0 lines**
  (zero content drift; packages and copies are in sync).
- `git status --porcelain` on those paths shows 56 phantom EOL-only entries
  (empty diffs, autocrlf artifacts) — pre-existing working-tree noise, not drift.
  Any future parity gate must diff content (numstat / EOL-normalized compare),
  never porcelain counts.

## 2. Target architecture

- Root `pnpm-workspace.yaml` listing `packages/*` (excluding `ml-core` or
  including it as a leaf with no JS entry — decide in Phase 1; simplest: exclude).
- Root `package.json` pins `packageManager` (pnpm version via Corepack) so CI,
  Vercel, and contributors resolve identical pnpm.
- `frontend/package.json` gains `workspace:*` dependencies on the JS packages it
  consumes; imports migrate `@/lib/<target>/<file>` → `@confluence/<pkg>/<export>`
  per each package's existing `exports` map (already declared — verify completeness
  per package during its migration PR).
- `next.config.ts`: add the `@confluence/*` packages to `transpilePackages`;
  keep the existing repo-root tracing setup.
- `tsconfig.json`: keep `@/*` for app code; package types resolve through
  `node_modules` links (pnpm symlinks), no extra paths needed beyond
  `moduleResolution: bundler` (already the Next default).
- Workers (Pyodide/JS sandbox workers) bundle through webpack/Turbopack like
  the app; relative-to-copy imports inside workers migrate with their packages.

## 3. Phased execution (one PR per package in Phase 2)

### Phase 0 — baseline (this slice, done)
Inventory + parity baseline above. Gate: `git diff --numstat` empty after full sync.

### Phase 1 — workspace scaffold (dual-run, no import changes)
- Add `pnpm-workspace.yaml`, root `package.json` (`packageManager` pin, no deps),
  `.npmrc` (`auto-install-peers=false` if needed — decide from first install).
- `pnpm install` at root; verify `node_modules/@confluence/*` links resolve and
  `pnpm --filter @confluence/math-core test` runs the package's own tests.
- Frontend still imports copies; sync hooks remain authoritative. Nothing can
  break because nothing consumes the links yet.
- Gate: existing `test:all` (156 scripts) + typecheck + build all green.

### Phase 2 — per-package import migration (one PR per package)
Order by coupling, leaf-first:
1. Zero-internal-dependency pure kernels: math-core, retrieval-core,
   forecast-core, rl-core, embeddings-core, research-core, schemas.
2. Mid-tier: transformer-core, vision-core, generative-core, llm-core,
   evaluation-core, datasets-core, education-core, learn-core,
   preferences-core, privacy-core, seo-core, taxonomy-core, tools-core,
   visualization, ui-core, storage-core, app-core, api-core.
3. Last: agent-core (workers), compute-core (specifier rewrites reverse —
   package source becomes canonical, rewrites deleted), module-registry
   (validator codegen retargeted to write the worker artifact + SW hash from
   the package, invoked from the package build/prebuild).

Per-package PR checklist:
- [ ] Add `workspace:*` dep to frontend; migrate that package's import sites
      from `@/lib/<target>/…` to `@confluence/<pkg>/<export>`.
- [ ] Verify the package `exports` map covers every imported subpath
      (add missing subpaths in the same PR).
- [ ] Retarget parity/sync tests: package tests import from package src
      (already do); frontend tests that read copies now read package files —
      keep EOL-normalized compares during transition, drop copy asserts.
- [ ] Keep the sync script running (dual-run) until Phase 3 for that package;
      copies remain byte-identical by construction (same source).
- [ ] Gates: `test:all`, typecheck, lint, build, plus the package's own
      `pnpm --filter` test run.

### Phase 3 — retire sync machinery (after all packages migrated)
- Delete frontend copies under `frontend/src/lib/<target>` per package.
- Remove sync scripts, the 27 prebuild/predev/prestart hook invocations
  (keep the validator codegen as an explicit package build step), and
  sync/parity test files superseded by package tests.
- Add `.gitattributes` (`*.ts/*.tsx/*.mjs/*.cjs text eol=lf` at least for
  former copy paths) to kill phantom EOL entries permanently.
- Gate: full `test:all`, typecheck, lint, build, Vercel preview smoke
  (worker routes included: Pyodide worker, sandbox workers, validator SW hash).

### Phase 4 — installer switch (CI + Vercel)
- CI: `pnpm/action-setup` + `pnpm install --frozen-lockfile` with store cache;
  replace `npm ci`/workspace-Python setup ordering carefully (ml-core wheel
  build stays a Python step, unaffected).
- Vercel: install command `pnpm install --frozen-lockfile` (root-aware),
  build command unchanged (`next build` via the frontend package).
- Delete `frontend/package-lock.json`; commit `pnpm-lock.yaml`.
- Gate: cold CI run + Vercel preview deploy both green before merge.

## 4. Risks and mitigations

| Risk | Mitigation |
|---|---|
| Next standalone output tracing misses workspace files | `projectRoot` already set; verify traced output in Phase 1 preview; add `outputFileTracingIncludes` only if evidence demands |
| Worker bundling of workspace deps (sandbox/Pyodide workers) | Migrate agent-core/compute-core last; worker-contract tests gate each step |
| Phantom EOL diffs mask real drift during dual-run | Content-diff gates only (numstat/EOL-normalized); `.gitattributes` in Phase 3 |
| compute-core specifier rewrites are load-bearing | Canonical-source flip is its own PR with full parity-test retargeting; rollback = keep sync |
| Vercel build-time/install differences | Phase 4 isolated; preview deploy required green before merge |
| Lockfile churn across 29 packages | `workspace:*` only; direct deps stay in frontend package.json |

## 5. Rollback

- Phases 0–2: revert the PR; copies + sync scripts were never removed, so the
  pre-migration state restores exactly.
- Phase 3/4: revert restores copies and hooks from git history; lockfile revert
  restores npm path. No data migrations are involved at any phase.

## 6. Open decisions (owner)

1. pnpm major version to pin (recommend latest 10.x via Corepack `packageManager`).
2. Include `ml-core` in `pnpm-workspace.yaml` as a no-entry leaf or exclude it
   (recommend exclude; it is a Python project).
3. CI store caching strategy (actions/cache on the pnpm store path — Phase 4).
4. Pace: one package per PR (~25 PRs) vs grouped leaf batches (fewer PRs,
   larger blast radius). Recommendation: leaf batches of 3–5 with the same
   per-package checklist, compute-core/module-registry strictly alone.

## 7. Verification matrix (every phase)

- `test:all` (156 scripts incl. `test:transformer-engine-route`) green
- `npm run typecheck` / `lint` / `build` exit 0 (pnpm equivalents after Phase 4)
- Package-local tests via `pnpm --filter @confluence/<pkg> test` (Phase 2+)
- Parity: `git diff --numstat` empty on copies during dual-run (Phases 1–2)
- Vercel preview builds and serves lab routes incl. workers (each phase)
