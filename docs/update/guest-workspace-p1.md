# Guest workspace P1 slice

This slice adds versioned browser-only snapshots for the currently supported Pyodide preview (binary logistic regression over generated `blobs`). The snapshot includes the validated configuration, plotted probability grid/contours/points, runtime/package provenance, timestamp and encoded byte estimate. IndexedDB version 1 uses immutable `add()` writes; there is no account, cloud sync or server upload.

## Limits and privacy

- Up to 25 snapshots and 10 MiB total are stored per browser origin; an individual snapshot is capped at 2 MiB. The app refuses an over-budget save and never silently drops an older run.
- The user can export each snapshot as JSON or clear the complete guest run store. Browser data clearing also removes local snapshots; users should export any run they need to keep.
- Only results carrying the local Pyodide provenance object are saveable. Server-backed or unsupported results are not mislabeled as guest-local runs.
- Replay displays the saved arrays and restores the configuration without recomputing metrics. The UI states that metrics were not recomputed. The ordinary Run action remains available to perform a fresh run.
- Compare requires compatible algorithm, dataset, grid resolution and plot bounds so cell indices refer to the same coordinate domain. It shows changed parameters and mean absolute probability-grid change, explicitly labeled as surface difference rather than model quality.

## Validation

`node --test scripts/test-guest-runs.cjs` (with `NODE_PATH` pointing to the already-installed frontend dependencies) passes 4/4. A full project TypeScript check also passed with a temporary worktree-only config mapping modules to the main checkout's installed dependency declarations. `npm ci --offline --ignore-scripts` could not install into this isolated worktree because the npm cache lacked the locked Zustand tarball. The ordinary production build and browser IndexedDB integration still need to run in an environment with frontend dependencies available and the preview URL reachable.
