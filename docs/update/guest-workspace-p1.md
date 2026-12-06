# Guest workspace P1 slice

The original slice added versioned browser-only snapshots for supported Pyodide previews. Follow-up slices added local projects, lineage, annotations, drafts and exports. The current P1 Hono branch incrementally upgrades IndexedDB to v8 with an ID-only explicit sync outbox and opt-in private cloud copy support; local IndexedDB remains primary and no cloud request occurs for ordinary runs.

## Limits and privacy

- Up to 25 snapshots and 10 MiB of tracked run, annotation, lineage, draft, and experiment payload are stored per browser origin; an individual snapshot is capped at 2 MiB. Project metadata, workspace preferences, and the separately capped 32 KiB sync outbox are not included in that payload estimate. The app refuses an over-budget save and never silently drops an older run; browser storage quota remains the final bound for all IndexedDB data.
- The user can export each snapshot as JSON, clear runs and associated history while retaining projects, or reset all local guest data (including projects, saved guest workspace preferences, and pending sync intents). Existing private cloud copies are not affected by either local action. Browser data clearing also removes local snapshots; users should export any run they need to keep.
- Only results carrying the local Pyodide provenance object are saveable. Server-backed or unsupported results are not mislabeled as guest-local runs.
- Replay displays the saved arrays and restores the configuration without recomputing metrics. The UI states that metrics were not recomputed. The ordinary Run action remains available to perform a fresh run.
- Optional cloud sync sends only selected immutable run snapshots and parent IDs after GitHub sign-in. Private local notes, tags, drafts and dataset content stay out of the request. The Hono Worker does not recompute client-reported scientific results.
- API sync is available only when exact origins, Better Auth secrets/provider credentials, D1, and private R2 bindings are configured. No remote credentials/resources or deployment are part of the local feature branch.
- The signed-in cloud controls include account deletion. D1 locks new writes and tracks active syncs with renewable leases; account cleanup waits before deleting private R2 run copies, then removes the account. A failed object deletion keeps the account in a retryable cleanup state. Local guest runs remain in the browser while ID-only pending sync intents are cleared; the user's GitHub OAuth grant is not revoked by Confluence.
- Compare requires compatible algorithm, dataset, grid resolution and plot bounds so cell indices refer to the same coordinate domain. It shows changed parameters and mean absolute probability-grid change, explicitly labeled as surface difference rather than model quality.

## Validation

Historical tests listed above predate the v8 outbox/import changes and are not evidence for this branch. New outbox contract, browser DB migration/quota/import/reset, account-cleanup retry and Worker sync/auth tests are part of the deferred P1 test gate. The project TypeScript check, Cloudflare local D1/R2 migration, OAuth and browser/cross-device flows have not been run or observed; do not mark cloud sync as verified until they pass.
