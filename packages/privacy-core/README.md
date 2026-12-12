# @confluence/privacy-core

Analytics-consent persistence semantics: consent is stored under
the versioned key `confluence.analytics-consent.v1` as exactly
`granted` or `denied` — anything else (missing, malformed, other
values) reads as **not granted**, so the default fails closed.
Writes dispatch the `confluence:analytics-consent-change` event so
listeners can react immediately. Both operations tolerate absent
`window` and throwing storage (private mode, disabled storage) by
reporting the fail-closed result instead of throwing.

## Boundary

- **Owns**: `src/analytics-consent.ts` — pure functions over the
  ambient window, no imports.
- **Does not own**: consent UI (banner/dialog text and layout,
  frontend-side), analytics providers themselves, or any
  server-side consent records.

## Consumption (transition mechanism)

Same gradual pattern as the other extracted packages: this package
is the source of truth; `scripts/sync-privacy-core.cjs` copies
sources into `frontend/src/lib/privacy/` (wired into the frontend
`predev`/`prebuild`/`prestart` hooks). Parity is enforced by tests
in this package and in the frontend suite. When the pnpm workspace
migration lands, imports switch to package specifiers and the sync
copies are deleted.
