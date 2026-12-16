# @confluence/preferences-core

Versioned user-preference persistence: the theme preference is
stored as a schema-v1 record (`{schema_version, theme}`) under
`confluence-theme.v1`, with copy-forward migration from the legacy
raw-value key (the legacy copy is kept, never deleted, so a failed
upgrade cannot lose a stored choice). Reads tolerate throwing or
absent storage; writes report persistence honestly, including the
fallback path that removes a stale versioned record when only the
legacy key could be written.

## Boundary

- **Owns**: `src/theme-preference.mjs` (+ types) — pure functions
  over injected storage objects, no imports.
- **Does not own**: theme application (CSS/painting, frontend-side),
  other preference domains, or server-side profile storage.

## Consumption

This package is the source of truth and the only copy: the frontend
imports it via `@confluence/preferences-core` workspace specifiers (pnpm
Phase 3 retired the transitional sync-copy machinery — copies,
sync scripts, and parity tests — for this package).
