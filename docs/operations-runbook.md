# Operations runbook — production

Owner-facing runbook for the deployed product. Production serves from
`main` via Vercel; GitHub Actions CI (`frontend`, `backend`, `api`,
`journeys` jobs) is the pre-merge and post-push gate.

## Deploy

- Production deploys automatically when `main` advances (Vercel GitHub
  integration). Do not deploy from feature branches; preview deployments
  are created for branches/PRs automatically.
- Verify after every push to `main`:
  1. CI run for the new tip is green (all four jobs).
  2. The Vercel **Production** deployment for the tip reports `success`
     (GitHub → Deployments, or the commit's deployment list).
  3. Fetch the deployment URL and confirm HTTP 200.
- The browser-journeys evidence (report + screenshots) is attached to
  each CI run as the `browser-journeys-evidence` artifact.

## Rollback

- Fastest: Vercel dashboard → Deployments → previous production
  deployment → "Promote to Production" (instant, no rebuild).
- Code-level: `git revert <bad-sha>` on `main` and push; CI + Vercel
  redeploy. Never force-push `main`.

## CI failure triage

| Job | Runs | First checks |
| --- | --- | --- |
| `frontend` | lint, typecheck, build, `npm run test:all` | Read the failing `test:*` script name; contract tests usually pin strings/hashes — check for stale pins after intentional changes (wheel SHA, cache revision, validator hash). |
| `backend` | `pytest` in `backend/` | Pure-logic suites run everywhere; HTTP suites need loopback (CI only). |
| `api` | `npm ci`, typecheck, `npm test` in `api/` | `api` is a standalone npm package — root pnpm install does **not** cover it. |
| `journeys` | build + headless Chrome rendered journeys | Download the evidence artifact first; the report JSON names the failing journey. Chrome is installed by the job; `--no-sandbox` is CI-only via `CONFLUENCE_BROWSER_NO_SANDBOX=1`. |

## Local development notes

- The authoring sandbox cannot listen on loopback (`EACCES`), so
  rendered journeys and HTTP backend suites only run in CI or on a
  developer machine. Pure-logic suites run anywhere.
- After editing `packages/module-registry/classical-ml-workspace-validator.cjs`,
  run the sync script so the frontend artifact and the service-worker
  validator hash stay consistent:
  `node packages/module-registry/scripts/sync-classical-ml-workspace-validator.cjs`
- After changing the ml-core wheel version, rebuild the wheel and
  update every pin (worker URL/SHA, service worker, result-cache
  revision, harness/test pins) — contract tests fail loudly otherwise.

## Secrets and access

- No secrets in the repo: CI runs `scripts/scan-secrets.mjs` on every
  push. Rotation starts with the provider dashboard, never a commit.
- Production currently needs no server secrets: compute is local-first
  in the browser; the Hono `api/` protects D1/R2 with exact-origin
  checks and session ownership.

## Costs

- Static hosting + CI minutes only today. There is no hosted-AI
  provider path (deliberately disabled by absence); adding one requires
  the budget/kill-switch design in UPDATE.md COST-01 first.

## Known deferred items (not incidents)

- FastAPI backend retirement: deferred by owner decision; inventory in
  `docs/update/FASTAPI_RETIREMENT_INVENTORY.md`.
- Dataset sample rows: not bundled until per-dataset license
  verification is recorded (`docs/update/DATASET_LICENSE_EVIDENCE_P0.md`).
- Diverged branch `codex/p1-hono-workspace-sync`: archived remotely;
  port only by fresh owner decision.
