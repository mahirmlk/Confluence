# @confluence/seo-core

Site SEO configuration: `siteConfig` (name, canonical URL from
`NEXT_PUBLIC_SITE_URL` with the production default, description,
keywords, author links), `constructMetadata` (per-page title/
description/canonical/OpenGraph/Twitter/robots construction with
honest noIndex handling), and the shared `viewport` export
(light/dark theme colors matching the white theme).

## Boundary

- **Owns**: `src/config.ts` — pure data + metadata factory; the
  `next` type import is type-only and erased at runtime.
- **Does not own**: `json-ld.tsx` structured-data React component
  (frontend render layer), page/layout metadata wiring, or
  analytics.

## Consumption

This package is the source of truth and the only copy: the frontend
imports it via `@confluence/seo-core` workspace specifiers (pnpm
Phase 3 retired the transitional sync-copy machinery — copies,
sync scripts, and parity tests — for this package).
