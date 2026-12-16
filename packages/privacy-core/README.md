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

## Consumption

This package is the source of truth and the only copy: the frontend
imports it via `@confluence/privacy-core` workspace specifiers (pnpm
Phase 3 retired the transitional sync-copy machinery — copies,
sync scripts, and parity tests — for this package).
