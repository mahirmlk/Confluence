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

## Consumption (transition mechanism)

Same gradual pattern as the other extracted packages: this package
is the source of truth; `scripts/sync-seo-core.cjs` copies the
source into `frontend/src/lib/seo/` (wired into the frontend
`predev`/`prebuild`/`prestart` hooks). Parity is enforced by tests
in this package and in the frontend suite. When the pnpm workspace
migration lands, imports switch to package specifiers and the sync
copies are deleted.
