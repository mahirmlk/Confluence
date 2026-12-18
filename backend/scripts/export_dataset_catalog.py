"""Export the registered dataset catalog metadata as a bundled frontend seed.

Metadata only: no sample rows are included, so no dataset payloads are
redistributed. The `/datasets` studio uses this seed to render the catalog
offline and on first visit; live API responses and per-browser cached
details still refresh it when available.

Output: packages/datasets-core/src/catalog-seed.json
Fields mirror the v2 list response in app/routers/datasets.py exactly.
"""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.datasets.loaders import register_all_datasets
from app.datasets.registry import DatasetRegistry

OUTPUT = (
    Path(__file__).resolve().parents[2]
    / "packages"
    / "datasets-core"
    / "src"
    / "catalog-seed.json"
)

FIELDS = (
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
)


def main() -> None:
    register_all_datasets()
    datasets = [
        {field: getattr(entry, field) for field in FIELDS}
        for entry in DatasetRegistry.list_all()
    ]
    payload = {
        "generated_from": "backend dataset registry metadata (no sample rows)",
        "datasets": datasets,
    }
    OUTPUT.write_text(
        json.dumps(payload, indent=1, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    print(f"Wrote {len(datasets)} catalog entries to {OUTPUT}")


if __name__ == "__main__":
    main()
