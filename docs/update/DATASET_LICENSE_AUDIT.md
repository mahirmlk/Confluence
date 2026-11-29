# Dataset source and license audit

**Date:** 2026-11-29
**Scope:** Static inventory of the 25 currently registered bundled datasets. This records repository metadata only; it is not a legal determination or proof of redistribution rights.

The source-level review of all 25 registry IDs and local raw/derived asset fingerprints is recorded in [`DATASET_LICENSE_EVIDENCE_P0.md`](DATASET_LICENSE_EVIDENCE_P0.md). That review did not clear any bundled dataset for redistribution because no upstream version/hash match or complete rights chain was available.

## Findings

`backend/app/datasets/metadata.py` now has nullable fields for provenance status, source/license URLs, publisher, version, retrieval date, attribution, source/derived checksums, and preprocessing. The V2 catalog/detail API exposes those fields. A registry check confirms all 25 entries still have `provenance_status="unverified"`, and all currently lack source and license URLs; the new fields create an evidence contract but do not establish provenance or redistribution rights. The CSV assets remain bundled under `backend/app/datasets/data/`; the loader reads preprocessed assets without validating their origin or license at runtime.

The runtime registry currently reports:

| Registry entries | Count | Repository-declared source/license | Evidence status |
|---|---:|---|---|
| scikit-learn datasets | 12 | `source="sklearn"`, `license="Public Domain"` | Source project and individual dataset provenance are not linked from the catalog. The repository declaration is unverified. |
| Kaggle datasets other than Titanic | 12 | `source="kaggle"`, `license="CC0"` | Kaggle slug, uploader, upstream license page, and redistribution terms are absent. The repository declaration is unverified. |
| Titanic | 1 | `source="kaggle"`, `license="DbCL-1.0"` | Dataset version, source page, the license text, and whether preprocessing altered redistribution scope are absent. The repository declaration is unverified. |
| **Total** | **25** |  |  |

The Kaggle entries are `titanic`, `penguins`, `heart-disease`, `adult-income`, `mushroom`, `wine-quality`, `california-housing-kaggle`, `diabetes-kaggle`, `insurance`, `concrete`, `mall-customers`, `wholesale-customers`, and `seeds`.

The current metadata source strings should therefore be treated as labels, not auditable provenance. No files were removed or altered as part of this inventory.

## Required evidence before redistribution

For each bundled non-synthetic dataset, record a stable upstream URL and exact version/revision, author or publisher, upstream license artifact and relevant terms, attribution requirements, retrieval date, preprocessing steps, and SHA-256 for the source and derived file. Confirm that the source license covers redistribution of the bundled copy and transformed data. For any entry where that evidence cannot be substantiated, block public bundling until the owner approves replacement with a verified or generated dataset.

The scikit-learn `load_*` dataset distribution path must be checked against the dataset-specific source/citation and the scikit-learn bundled-data terms; the string `Public Domain` alone is insufficient evidence. The Kaggle labels require the exact dataset page and uploader's license record; a “CC0” string in local metadata is insufficient evidence.

## Audit commands and evidence

- `register_all_datasets()` followed by inspection of `DatasetRegistry`: 25 entries returned; 12 scikit-learn declarations, 12 Kaggle CC0 declarations, and one Kaggle DbCL-1.0 declaration.
- `rg -n "license=|source=" backend/app/datasets`: dataset metadata is distributed across classification, regression and clustering registries.
- `backend/app/datasets/metadata.py`: `DatasetEntry` defines nullable source URL, version, attribution, license-file URL, and checksum fields. The current registry entries leave provenance unverified and do not populate source/license URLs; field availability is not evidence that any asset's provenance or rights have been established.
- No remote license page was treated as evidence in this static inventory.

## Status

**In progress / release blocker for bundled Kaggle data.** This inventory closes the “unknown shape” part of P0 discovery but does not complete the license audit or authorize redistribution. Add structured provenance and verify each source before dataset migration to the browser or static asset hosting.
