"""The bundled frontend catalog seed must stay in sync with the registry.

The seed (packages/datasets-core/src/catalog-seed.json) carries metadata
only — no sample rows — so the /datasets studio can render offline.
Regenerate with: python scripts/export_dataset_catalog.py
"""

import json
from pathlib import Path

from app.datasets.loaders import register_all_datasets
from app.datasets.registry import DatasetRegistry

SEED_PATH = (
    Path(__file__).resolve().parents[2]
    / "packages"
    / "datasets-core"
    / "src"
    / "catalog-seed.json"
)

EXPECTED_FIELDS = {
    "name",
    "display_name",
    "description",
    "story",
    "source",
    "family",
    "category",
    "target_column",
    "n_rows",
    "n_features",
    "n_classes",
    "feature_names",
    "feature_types",
    "missing_values",
    "difficulty",
    "recommended_algorithms",
    "tags",
    "license",
    "provenance_status",
    "source_url",
    "publisher",
    "source_version",
    "retrieved_at",
    "license_url",
    "attribution",
    "source_sha256",
    "derived_sha256",
    "preprocessing_notes",
}


def test_catalog_seed_matches_registry_metadata():
    register_all_datasets()
    seed = json.loads(SEED_PATH.read_text(encoding="utf-8"))
    seeded = {entry["name"]: entry for entry in seed["datasets"]}
    registered = {entry.name: entry for entry in DatasetRegistry.list_all()}

    assert set(seeded) == set(registered), (
        "catalog seed is stale; regenerate with scripts/export_dataset_catalog.py"
    )
    for name, entry in seeded.items():
        assert set(entry) == EXPECTED_FIELDS, name
        source = registered[name]
        assert entry["display_name"] == source.display_name
        assert entry["n_rows"] == source.n_rows
        assert entry["feature_names"] == source.feature_names
        assert entry["license"] == source.license
        assert entry["provenance_status"] == source.provenance_status
